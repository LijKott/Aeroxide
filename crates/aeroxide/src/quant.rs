//! AirLLM's 4-bit and 8-bit layer compression, bit for bit.
//!
//! AirLLM quantizes every weight with at least two dimensions through bitsandbytes when it splits
//! a checkpoint with `compression="4bit"` (NF4, blocks of 64 elements) or `"8bit"` (bitsandbytes'
//! dynamic 8-bit code, blocks of 2048), and writes the codes, the per-block absmax and the quant
//! state next to each weight. This module writes the same tensors and decodes them the way
//! bitsandbytes' reference kernels do: `code[q] * absmax` in float32, rounded to the weight's
//! original dtype for NF4 and to float16 for 8-bit (the dtype AirLLM dequantizes 8-bit to).
//! Blocks run over the flattened weight, so they can span rows.

/// The NF4 code (`bitsandbytes.functional.get_4bit_type("nf4")`), as f32 bit patterns.
const NF4_BITS: [u32; 16] = [
    0xbf800000, 0xbf3239b1, 0xbf066b30, 0xbeca32a0, 0xbe91a24d, 0xbe3d353f, 0xbdba7871, 0x00000000,
    0x3da2faff, 0x3e24cae3, 0x3e7c04dd, 0x3ead033a, 0x3ee1a4b8, 0x3f1007ab, 0x3f3913b3, 0x3f800000,
];

/// `bitsandbytes.functional.create_dynamic_map(signed=True)`, as f32 bit patterns. Generated once
/// from bitsandbytes 0.51 rather than recomputed: its float steps decide every bucket bound.
const DYNAMIC_8BIT_BITS: [u32; 256] = [
    0xbf7e3333, 0xbf7a999a, 0xbf770000, 0xbf736666, 0xbf6fcccd, 0xbf6c3333, 0xbf68999a, 0xbf650000,
    0xbf616666, 0xbf5dcccd, 0xbf5a3333, 0xbf56999a, 0xbf530000, 0xbf4f6666, 0xbf4bcccd, 0xbf483333,
    0xbf44999a, 0xbf410000, 0xbf3d6666, 0xbf39cccd, 0xbf363334, 0xbf32999a, 0xbf2f0000, 0xbf2b6666,
    0xbf27cccd, 0xbf243334, 0xbf20999a, 0xbf1d0000, 0xbf196666, 0xbf15cccd, 0xbf123334, 0xbf0e999a,
    0xbf0b0000, 0xbf076666, 0xbf03cccc, 0xbf003333, 0xbef93332, 0xbef20000, 0xbeeacccc, 0xbee3999a,
    0xbedc6666, 0xbed53333, 0xbece0000, 0xbec6cccc, 0xbebf999a, 0xbeb86666, 0xbeb13333, 0xbeaa0000,
    0xbea2cccc, 0xbe9b999a, 0xbe946666, 0xbe8d3334, 0xbe860000, 0xbe7d9999, 0xbe6f3333, 0xbe60cccd,
    0xbe526666, 0xbe440000, 0xbe35999a, 0xbe273333, 0xbe18cccd, 0xbe0a6666, 0xbdf80000, 0xbddb3334,
    0xbdc9eb85, 0xbdc428f7, 0xbdbe6667, 0xbdb8a3d7, 0xbdb2e148, 0xbdad1eb8, 0xbda75c2a, 0xbda1999a,
    0xbd9bd70a, 0xbd96147b, 0xbd9051eb, 0xbd8a8f5d, 0xbd84cccd, 0xbd7e147b, 0xbd728f5d, 0xbd670a3d,
    0xbd5b851f, 0xbd500000, 0xbd447ae1, 0xbd38f5c3, 0xbd2d70a3, 0xbd21eb85, 0xbd166667, 0xbd0ae148,
    0xbcfeb852, 0xbce7ae15, 0xbcd0a3d7, 0xbcb9999a, 0xbca28f5d, 0xbc8b851f, 0xbc68f5c3, 0xbc3ae148,
    0xbc1f3b64, 0xbc160418, 0xbc0ccccd, 0xbc039581, 0xbbf4bc6a, 0xbbe24dd3, 0xbbcfdf3b, 0xbbbd70a4,
    0xbbab020d, 0xbb989374, 0xbb8624dd, 0xbb676c8a, 0xbb428f5c, 0xbb1db22d, 0xbaf1a9fc, 0xbaa7ef9d,
    0xba7765ff, 0xba59e83e, 0xba3c6a80, 0xba1eecc1, 0xba016f01, 0xb9c7e283, 0xb98ce705, 0xb923d70b,
    0xb8ba1f4b, 0xb88aefb3, 0xb8378034, 0xb7b24206, 0xb70205ff, 0xb65a1a94, 0xb513a3b7, 0x00000000,
    0x3513a3b7, 0x365a1a94, 0x370205ff, 0x37b24206, 0x38378034, 0x388aefb3, 0x38ba1f4b, 0x3923d70b,
    0x398ce705, 0x39c7e283, 0x3a016f01, 0x3a1eecc1, 0x3a3c6a80, 0x3a59e83e, 0x3a7765ff, 0x3aa7ef9d,
    0x3af1a9fc, 0x3b1db22d, 0x3b428f5c, 0x3b676c8a, 0x3b8624dd, 0x3b989374, 0x3bab020d, 0x3bbd70a4,
    0x3bcfdf3b, 0x3be24dd3, 0x3bf4bc6a, 0x3c039581, 0x3c0ccccd, 0x3c160418, 0x3c1f3b64, 0x3c3ae148,
    0x3c68f5c3, 0x3c8b851f, 0x3ca28f5d, 0x3cb9999a, 0x3cd0a3d7, 0x3ce7ae15, 0x3cfeb852, 0x3d0ae148,
    0x3d166667, 0x3d21eb85, 0x3d2d70a3, 0x3d38f5c3, 0x3d447ae1, 0x3d500000, 0x3d5b851f, 0x3d670a3d,
    0x3d728f5d, 0x3d7e147b, 0x3d84cccd, 0x3d8a8f5d, 0x3d9051eb, 0x3d96147b, 0x3d9bd70a, 0x3da1999a,
    0x3da75c2a, 0x3dad1eb8, 0x3db2e148, 0x3db8a3d7, 0x3dbe6667, 0x3dc428f7, 0x3dc9eb85, 0x3ddb3334,
    0x3df80000, 0x3e0a6666, 0x3e18cccd, 0x3e273333, 0x3e35999a, 0x3e440000, 0x3e526666, 0x3e60cccd,
    0x3e6f3333, 0x3e7d9999, 0x3e860000, 0x3e8d3334, 0x3e946666, 0x3e9b999a, 0x3ea2cccc, 0x3eaa0000,
    0x3eb13333, 0x3eb86666, 0x3ebf999a, 0x3ec6cccc, 0x3ece0000, 0x3ed53333, 0x3edc6666, 0x3ee3999a,
    0x3eeacccc, 0x3ef20000, 0x3ef93332, 0x3f003333, 0x3f03cccc, 0x3f076666, 0x3f0b0000, 0x3f0e999a,
    0x3f123334, 0x3f15cccd, 0x3f196666, 0x3f1d0000, 0x3f20999a, 0x3f243334, 0x3f27cccd, 0x3f2b6666,
    0x3f2f0000, 0x3f32999a, 0x3f363334, 0x3f39cccd, 0x3f3d6666, 0x3f410000, 0x3f44999a, 0x3f483333,
    0x3f4bcccd, 0x3f4f6666, 0x3f530000, 0x3f56999a, 0x3f5a3333, 0x3f5dcccd, 0x3f616666, 0x3f650000,
    0x3f68999a, 0x3f6c3333, 0x3f6fcccd, 0x3f736666, 0x3f770000, 0x3f7a999a, 0x3f7e3333, 0x3f800000,
];

fn table<const N: usize>(bits: &[u32; N]) -> [f32; N] {
    let mut t = [0f32; N];
    for (o, b) in t.iter_mut().zip(bits) {
        *o = f32::from_bits(*b);
    }
    t
}

pub fn nf4_code() -> &'static [f32; 16] {
    static T: std::sync::OnceLock<[f32; 16]> = std::sync::OnceLock::new();
    T.get_or_init(|| table(&NF4_BITS))
}

pub fn dynamic_8bit_code() -> &'static [f32; 256] {
    static T: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| table(&DYNAMIC_8BIT_BITS))
}

/// `compression=` of AirLLM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    /// NF4, blocks of 64.
    Bits4,
    /// Dynamic 8-bit, blocks of 2048.
    Bits8,
}

impl Compression {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "4bit" => Some(Self::Bits4),
            "8bit" => Some(Self::Bits8),
            _ => None,
        }
    }

    /// The suffix AirLLM gives the split directory and the tensor names.
    pub fn tag(self) -> &'static str {
        match self {
            Self::Bits4 => "4bit",
            Self::Bits8 => "8bit",
        }
    }

    pub fn blocksize(self) -> usize {
        match self {
            Self::Bits4 => 64,
            Self::Bits8 => 2048,
        }
    }
}

/// How a dequantized value is rounded before use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Round {
    F32,
    BF16,
    F16,
}

impl Round {
    #[inline]
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Self::F32 => x,
            Self::BF16 => half::bf16::from_f32(x).to_f32(),
            Self::F16 => half::f16::from_f32(x).to_f32(),
        }
    }

    /// From the `dtype` string of a bitsandbytes quant state (`str(dtype).strip("torch.")`).
    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "float32" => Some(Self::F32),
            "bfloat16" => Some(Self::BF16),
            "float16" => Some(Self::F16),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "float32",
            Self::BF16 => "bfloat16",
            Self::F16 => "float16",
        }
    }
}

/// Number of `bounds` strictly below `x`: `torch.bucketize(x, bounds)` (right=False).
#[inline]
fn bucketize(x: f32, bounds: &[f32]) -> usize {
    bounds.partition_point(|b| *b < x)
}

/// Per-block absmax and scaled values of `values`, as bitsandbytes' reference kernel computes
/// them: full blocks multiply by `1 / absmax`, the last partial block divides by its absmax.
fn scale_blocks(values: &[f32], blocksize: usize) -> (Vec<f32>, Vec<f32>) {
    let n = values.len();
    let full = n - n % blocksize;
    let mut absmax = Vec::with_capacity(n.div_ceil(blocksize));
    let mut scaled = Vec::with_capacity(n);
    for block in values[..full].chunks(blocksize) {
        let am = block.iter().fold(0f32, |m, v| m.max(v.abs()));
        let inv = 1.0 / am.max(1e-38);
        scaled.extend(block.iter().map(|v| (v * inv).clamp(-1.0, 1.0)));
        absmax.push(am);
    }
    if full < n {
        let rest = &values[full..];
        let am = rest.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-38);
        scaled.extend(rest.iter().map(|v| (v / am).clamp(-1.0, 1.0)));
        absmax.push(am);
    }
    (absmax, scaled)
}

fn bounds(code: &[f32]) -> Vec<f32> {
    code.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect()
}

/// `quantize_nf4(values, blocksize=64)`: packed codes (first element in the high nibble) and absmax.
pub fn quantize_nf4(values: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let (absmax, mut scaled) = scale_blocks(values, Compression::Bits4.blocksize());
    if scaled.len() % 2 == 1 {
        scaled.push(0.0);
    }
    let b = bounds(nf4_code());
    let packed = scaled
        .chunks(2)
        .map(|p| ((bucketize(p[0], &b) as u8) << 4) | bucketize(p[1], &b) as u8)
        .collect();
    (packed, absmax)
}

/// bitsandbytes' CPU 8-bit lookup table (`build_quantize_lut` in csrc/cpu_ops.cpp, 0.51.0): the
/// code of each of 65536 evenly spaced points of [-1, 1].
fn lut_8bit() -> &'static [u8] {
    static T: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        const SIZE: usize = 65536;
        let code = dynamic_8bit_code();
        let mid: Vec<f32> = code.windows(2).map(|w| 0.5f32 * (w[0] + w[1])).collect();
        let mut lut = vec![0u8; SIZE];
        let mut idx = 0usize;
        for (i, slot) in lut.iter_mut().enumerate() {
            let val = -1.0f32 + (2.0f32 * i as f32) / (SIZE - 1) as f32;
            while idx < mid.len() && mid[idx] < val {
                idx += 1;
            }
            *slot = idx as u8;
        }
        lut
    })
}

/// `norm_to_lut_index` of the same file: round the scaled value to one of the 65536 points.
#[inline]
fn lut_index(val: f32) -> usize {
    let v = val.clamp(-1.0, 1.0);
    ((v + 1.0f32) * 0.5f32 * 65535.0f32 + 0.5f32) as u16 as usize
}

/// `quantize_blockwise(values, blocksize=2048)` as bitsandbytes runs it on the CPU: per block,
/// `x * (1 / absmax)` looked up in the 65536-entry table (codes 0 when the block is all zeros).
/// This is not always the nearest code: a value next to a bucket bound can take the next one.
pub fn quantize_8bit(values: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let lut = lut_8bit();
    let bs = Compression::Bits8.blocksize();
    let mut codes = Vec::with_capacity(values.len());
    let mut absmax = Vec::with_capacity(values.len().div_ceil(bs));
    for block in values.chunks(bs) {
        let am = block.iter().fold(0f32, |m, v| m.max(v.abs()));
        absmax.push(am);
        if am == 0.0 {
            codes.extend(std::iter::repeat_n(0u8, block.len()));
            continue;
        }
        let inv = 1.0f32 / am;
        codes.extend(block.iter().map(|v| lut[lut_index(v * inv)]));
    }
    (codes, absmax)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_are_sorted_and_end_at_one() {
        assert!(nf4_code().windows(2).all(|w| w[0] < w[1]));
        assert!(dynamic_8bit_code().windows(2).all(|w| w[0] < w[1]));
        assert_eq!(nf4_code()[0], -1.0);
        assert_eq!(dynamic_8bit_code()[255], 1.0);
    }

    #[test]
    fn nf4_round_trips_within_a_code_step() {
        let v: Vec<f32> = (0..131).map(|i| ((i as f32) * 0.37).sin() * 3.0).collect();
        let (packed, absmax) = quantize_nf4(&v);
        assert_eq!(packed.len(), 66);
        assert_eq!(absmax.len(), 3);
        for (i, x) in v.iter().enumerate() {
            let byte = packed[i / 2];
            let q = if i % 2 == 0 { byte >> 4 } else { byte & 0xF };
            let back = nf4_code()[q as usize] * absmax[i / 64];
            assert!(
                (back - x).abs() <= absmax[i / 64] * 0.16,
                "{i}: {x} -> {back}"
            );
        }
    }
}
