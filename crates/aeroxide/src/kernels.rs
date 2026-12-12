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
    /// `float8_e4m3fn`, always with block scales (`weight_scale_inv`).
    F8E4M3,
}

/// `float8_e4m3fn` -> f32 for every byte: 1 sign, 4 exponent (bias 7), 3 mantissa bits; no
/// infinities, and `S.1111.111` is NaN.
fn f8e4m3_table() -> &'static [f32; 256] {
    static TABLE: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0f32; 256];
        for (b, v) in t.iter_mut().enumerate() {
            let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
            let e = ((b >> 3) & 0xF) as i32;
            let m = (b & 7) as f32;
            *v = if e == 0xF && b & 7 == 7 {
                f32::NAN
            } else if e == 0 {
                sign * (m / 8.0) * 2f32.powi(-6)
            } else {
                sign * (1.0 + m / 8.0) * 2f32.powi(e - 7)
            };
        }
        t
    })
}

/// Per-block scales of a quantized matrix: `scale[i / block[0]][j / block[1]]` multiplies
/// element `(i, j)`, as transformers' fine-grained FP8 dequantization does (in float32).
#[derive(Clone, Copy, Debug)]
pub struct BlockScales<'a> {
    pub data: &'a [u8],
    pub block: [usize; 2],
    pub cols: usize,
}

/// AirLLM 4/8-bit codes: element `e` of the flattened matrix is `code[q_e] * absmax[e / blocksize]`,
/// rounded to `round`. `nibbles` packs two codes per byte, the first in the high nibble.
#[derive(Clone, Copy, Debug)]
pub struct Quantized<'a> {
    pub code: &'a [f32],
    pub nibbles: bool,
    pub absmax: &'a [u8],
    pub blocksize: usize,
    pub round: crate::quant::Round,
}

/// Per-thread state of quantized decoding: the value table of the last block.
#[derive(Clone)]
pub struct Scratch {
    block: Option<usize>,
    table: [f32; 256],
}

impl Default for Scratch {
    fn default() -> Self {
        Self {
            block: None,
            table: [0.0; 256],
        }
    }
}

/// A weight matrix as it lies in the file: `n` rows of `k` elements.
#[derive(Clone, Copy, Debug)]
pub struct Matrix<'a> {
    pub bytes: &'a [u8],
    pub dtype: RawDtype,
    pub n: usize,
    pub k: usize,
    pub scales: Option<BlockScales<'a>>,
    /// When set, `bytes` holds codes and `dtype` is ignored.
    pub quant: Option<Quantized<'a>>,
}

impl Matrix<'_> {
    fn row_bytes(&self) -> usize {
        self.k * self.dtype.size()
    }

    /// Row `i`, widened to f32 and scaled.
    #[inline]
    pub fn decode(&self, i: usize, out: &mut [f32]) {
        self.decode_with(i, out, &mut Scratch::default());
    }

    /// `decode`, reusing the value table of the last block across rows that share it.
    #[inline]
    pub fn decode_with(&self, i: usize, out: &mut [f32], scratch: &mut Scratch) {
        if let Some(q) = self.quant {
            // Each block has only `code.len()` distinct values: build them once per block (already
            // rounded), then each element is a table lookup.
            let codes = q.code.len();
            let start = i * self.k;
            let end = start + self.k;
            let mut e = start;
            while e < end {
                let block = e / q.blocksize;
                let block_end = ((block + 1) * q.blocksize).min(end);
                if scratch.block != Some(block) {
                    let at = block * 4;
                    let am = f32::from_le_bytes([
                        q.absmax[at],
                        q.absmax[at + 1],
                        q.absmax[at + 2],
                        q.absmax[at + 3],
                    ]);
                    for (t, c) in scratch.table[..codes].iter_mut().zip(q.code) {
                        *t = q.round.apply(c * am);
                    }
                    scratch.block = Some(block);
                }
                let table = &scratch.table;
                let o = &mut out[e - start..block_end - start];
                if q.nibbles {
                    let mut j = 0;
                    let mut x = e;
                    if x % 2 == 1 {
                        o[0] = table[(self.bytes[x / 2] & 0xF) as usize];
                        j = 1;
                        x += 1;
                    }
                    while j + 1 < o.len() {
                        let byte = self.bytes[x / 2];
                        o[j] = table[(byte >> 4) as usize];
                        o[j + 1] = table[(byte & 0xF) as usize];
                        j += 2;
                        x += 2;
                    }
                    if j < o.len() {
                        o[j] = table[(self.bytes[x / 2] >> 4) as usize];
                    }
                } else {
                    for (v, &c) in o.iter_mut().zip(&self.bytes[e..block_end]) {
                        *v = table[c as usize];
                    }
                }
                e = block_end;
            }
            return;
        }
        let rb = self.row_bytes();
        decode_row(self.dtype, &self.bytes[i * rb..(i + 1) * rb], out);
        if let Some(s) = self.scales {
            let base = (i / s.block[0]) * s.cols;
            for (j, o) in out.iter_mut().enumerate() {
                let at = (base + j / s.block[1]) * 4;
                let sc = f32::from_le_bytes([
                    s.data[at],
                    s.data[at + 1],
                    s.data[at + 2],
                    s.data[at + 3],
                ]);
                *o *= sc;
            }
        }
    }
}

impl RawDtype {
    pub fn size(self) -> usize {
        match self {
            Self::F8E4M3 => 1,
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
        RawDtype::F8E4M3 => {
            let t = f8e4m3_table();
            for (o, &b) in out.iter_mut().zip(bytes) {
                *o = t[b as usize];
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

/// `y = x @ W^T`: `x` is `t x k` float32, `W` is `n x k`, `y` is `t x n` float32.
pub fn matmul_wt(x: &[f32], t: usize, w: &Matrix<'_>) -> Vec<f32> {
    let (n, k) = (w.n, w.k);
    assert_eq!(x.len(), t * k, "matmul_wt: x is not t x k");
    if w.quant.is_none() {
        assert_eq!(
            w.bytes.len(),
            n * w.row_bytes(),
            "matmul_wt: weight is not n x k"
        );
    }
    // Each task fills a block of ROWS_PER_TASK outputs for every token: `yt` is `n x t`.
    let mut yt = vec![0f32; n * t];
    yt.par_chunks_mut(ROWS_PER_TASK * t)
        .enumerate()
        .for_each(|(task, block)| {
            let mut row = vec![0f32; k];
            let mut scratch = Scratch::default();
            let first = task * ROWS_PER_TASK;
            for (r, out) in block.chunks_mut(t).enumerate() {
                w.decode_with(first + r, &mut row, &mut scratch);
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

/// The whole matrix, widened to float32 on all cores.
pub fn decode_matrix(w: &Matrix<'_>) -> Vec<f32> {
    let k = w.k;
    let mut out = vec![0f32; w.n * k];
    out.par_chunks_mut(k * ROWS_PER_TASK)
        .enumerate()
        .for_each(|(task, o)| {
            let mut scratch = Scratch::default();
            for (r, orow) in o.chunks_mut(k).enumerate() {
                w.decode_with(task * ROWS_PER_TASK + r, orow, &mut scratch);
            }
        });
    out
}

/// Rows `ids` of the matrix, widened: the embedding lookup.
pub fn gather_rows(w: &Matrix<'_>, ids: &[u32]) -> Vec<f32> {
    let k = w.k;
    let mut out = vec![0f32; ids.len() * k];
    for (o, &id) in out.chunks_mut(k).zip(ids) {
        w.decode(id as usize, o);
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
        let m = Matrix {
            bytes: &w,
            dtype: RawDtype::BF16,
            n,
            k,
            scales: None,
            quant: None,
        };
        let y = matmul_wt(&x, t, &m);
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
        let m = Matrix {
            bytes: &w,
            dtype: RawDtype::BF16,
            n: 3,
            k: 2,
            scales: None,
            quant: None,
        };
        assert_eq!(gather_rows(&m, &[2, 0]), [5.0, 6.0, 1.0, 2.0]);
        let f: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let m = Matrix {
            bytes: &f,
            dtype: RawDtype::F32,
            n: 2,
            k: 1,
            scales: None,
            quant: None,
        };
        assert_eq!(gather_rows(&m, &[1]), [-2.0]);
    }

    #[test]
    fn f8e4m3_decodes_and_scales_by_fixed_blocks() {
        let t = f8e4m3_table();
        assert_eq!(t[0x38], 1.0);
        assert_eq!(t[0x7E], 448.0);
        assert_eq!(t[0x01], 2f32.powi(-9));
        assert_eq!(t[0xC0], -2.0);
        assert!(t[0x7F].is_nan());
        // 2 x 3 matrix of 1.0 with 1 x 2 blocks: the last block of each row is partial.
        let scales: Vec<u8> = [2f32, 3.0, 4.0, 5.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bytes = [0x38u8; 6];
        let m = Matrix {
            bytes: &bytes,
            dtype: RawDtype::F8E4M3,
            n: 2,
            k: 3,
            scales: Some(BlockScales {
                data: &scales,
                block: [1, 2],
                cols: 2,
            }),
            quant: None,
        };
        assert_eq!(decode_matrix(&m), [2.0, 2.0, 3.0, 4.0, 4.0, 5.0]);
    }
}
