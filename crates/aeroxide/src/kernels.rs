//! CPU kernels that read weights straight from the memory-mapped layer file.
//!
//! Decoding is memory bound: each generated token reads every weight once. Converting a bf16
//! matrix to f32 before multiplying reads 2 bytes, writes 4 and reads 4 again per weight; these
//! kernels read the 2 bytes and widen them in registers. bf16 -> f32 is exact (a 16-bit shift),
//! so the result is the float32 product transformers computes, up to summation order.

use rayon::prelude::*;

/// The element type of a raw weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawDtype {
    BF16,
    F16,
    F32,
}

impl RawDtype {
    pub fn size(self) -> usize {
        match self {
            Self::BF16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

/// Widen one row of `k` elements into `out`.
#[inline]
pub fn decode_row(dtype: RawDtype, bytes: &[u8], out: &mut [f32]) {
    match dtype {
        RawDtype::BF16 => {
            for (o, b) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *o = f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16);
            }
        }
        RawDtype::F16 => {
            for (o, b) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *o = half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32();
            }
        }
        RawDtype::F32 => {
            for (o, b) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
    }
}

/// Dot product with eight independent accumulators, so the compiler vectorizes it.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let chunks = a.len() / 8;
    for c in 0..chunks {
        let (x, y) = (&a[c * 8..c * 8 + 8], &b[c * 8..c * 8 + 8]);
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    let mut s = 0f32;
    for i in chunks * 8..a.len() {
        s += a[i] * b[i];
    }
    (acc[0] + acc[4]) + (acc[1] + acc[5]) + (acc[2] + acc[6]) + (acc[3] + acc[7]) + s
}

/// Rows of the weight each parallel task takes.
const ROWS_PER_TASK: usize = 16;

/// `y = x @ W^T`: `x` is `t x k` float32, `W` is `n x k` raw, `y` is `t x n` float32.
pub fn matmul_wt(x: &[f32], t: usize, k: usize, w: &[u8], dtype: RawDtype, n: usize) -> Vec<f32> {
    assert_eq!(x.len(), t * k, "matmul_wt: x is not t x k");
    assert_eq!(
        w.len(),
        n * k * dtype.size(),
        "matmul_wt: weight is not n x k"
    );
    let row_bytes = k * dtype.size();
    // Each task fills a block of ROWS_PER_TASK outputs for every token: `yt` is `n x t`.
    let mut yt = vec![0f32; n * t];
    yt.par_chunks_mut(ROWS_PER_TASK * t)
        .enumerate()
        .for_each(|(task, block)| {
            let mut row = vec![0f32; k];
            let first = task * ROWS_PER_TASK;
            for (r, out) in block.chunks_mut(t).enumerate() {
                let i = first + r;
                decode_row(dtype, &w[i * row_bytes..(i + 1) * row_bytes], &mut row);
                for (tok, o) in out.iter_mut().enumerate() {
                    *o = dot(&x[tok * k..(tok + 1) * k], &row);
                }
            }
        });
    if t == 1 {
        return yt;
    }
    let mut y = vec![0f32; t * n];
    for r in 0..n {
        for tok in 0..t {
            y[tok * n + r] = yt[r * t + tok];
        }
    }
    y
}

/// The whole `n x k` raw matrix, widened to float32 on all cores.
pub fn decode_matrix(w: &[u8], dtype: RawDtype, n: usize, k: usize) -> Vec<f32> {
    let row_bytes = k * dtype.size();
    let mut out = vec![0f32; n * k];
    out.par_chunks_mut(k * ROWS_PER_TASK)
        .zip(w.par_chunks(row_bytes * ROWS_PER_TASK))
        .for_each(|(o, b)| {
            for (orow, brow) in o.chunks_mut(k).zip(b.chunks(row_bytes)) {
                decode_row(dtype, brow, orow);
            }
        });
    out
}

/// Rows `ids` of an `n x k` raw table, widened: the embedding lookup.
pub fn gather_rows(w: &[u8], dtype: RawDtype, k: usize, ids: &[u32]) -> Vec<f32> {
    let row_bytes = k * dtype.size();
    let mut out = vec![0f32; ids.len() * k];
    for (o, &id) in out.chunks_mut(k).zip(ids) {
        let i = id as usize;
        decode_row(dtype, &w[i * row_bytes..(i + 1) * row_bytes], o);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|x| half::bf16::from_f32(*x).to_bits().to_le_bytes())
            .collect()
    }

    #[test]
    fn matmul_matches_naive() {
        let (t, k, n) = (3, 19, 37);
        let x: Vec<f32> = (0..t * k).map(|i| (i as f32 * 0.37).sin()).collect();
        let wf: Vec<f32> = (0..n * k).map(|i| (i as f32 * 0.11).cos()).collect();
        let w = bf16_bytes(&wf);
        let wq: Vec<f32> = wf
            .iter()
            .map(|v| half::bf16::from_f32(*v).to_f32())
            .collect();
        let y = matmul_wt(&x, t, k, &w, RawDtype::BF16, n);
        for tok in 0..t {
            for r in 0..n {
                let e: f32 = (0..k).map(|j| x[tok * k + j] * wq[r * k + j]).sum();
                assert!((y[tok * n + r] - e).abs() < 1e-4, "{tok} {r}");
            }
        }
    }

    #[test]
    fn gather_widens_rows() {
        let w = bf16_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(
            gather_rows(&w, RawDtype::BF16, 2, &[2, 0]),
            [5.0, 6.0, 1.0, 2.0]
        );
        let f: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(gather_rows(&f, RawDtype::F32, 1, &[1]), [-2.0]);
    }
}
