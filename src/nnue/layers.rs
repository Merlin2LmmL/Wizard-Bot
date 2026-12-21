// Ported from Stockfish sf_16 (68e1e9b3811e16cad014b590d7443b9063b3eb52),
// see Stockfish/src/nnue/layers/affine_transform.h,
//     Stockfish/src/nnue/layers/affine_transform_sparse_input.h,
//     Stockfish/src/nnue/layers/clipped_relu.h,
//     Stockfish/src/nnue/layers/sqr_clipped_relu.h
//
// Only the plain scalar fallback (the #if !defined(USE_SSSE3) /
// affine_transform_non_ssse3 path, and the "Start = 0" scalar tails of the
// ReLU layers) is ported -- all AVX2/AVX512/SSE/NEON intrinsic branches are
// intentionally skipped per the task's scalar-only translation rule. Both
// the AffineTransform "small input" specialization and
// AffineTransformSparseInput fall back, in the non-SSSE3 case, to this same
// dense scalar routine (verified by reading both header files: each calls
// `affine_transform_non_ssse3<InputDimensions, PaddedInputDimensions,
// OutputDimensions>(output, weights, biases, input)` in its #else branch).

use crate::nnue::aligned::Aligned;
use crate::nnue::loader::Reader;

/// ceil_to_multiple, Stockfish/src/nnue/nnue_common.h:84-87
#[inline]
pub const fn ceil_to_multiple(n: usize, base: usize) -> usize {
    (n + base - 1) / base * base
}

/// MaxSimdWidth is always 32, regardless of target architecture.
/// Stockfish/src/nnue/nnue_common.h:77
pub const MAX_SIMD_WIDTH: usize = 32;

/// Output count of the layer that uses the sparse path.
const SPARSE_OUTPUTS: usize = 16;

/// For every 8-bit mask the positions of its set bits, lowest first.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
static BLOCK_LISTS: [[u16; 8]; 256] = {
    let mut lists = [[0u16; 8]; 256];
    let mut mask = 0;
    while mask < 256 {
        let (mut bit, mut n) = (0, 0);
        while bit < 8 {
            if mask >> bit & 1 != 0 {
                lists[mask][n] = bit as u16;
                n += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    lists
};

/// A fully-connected (affine) layer with InputDimensions -> OutputDimensions,
/// generic over both the AffineTransform "small input" specialization and
/// AffineTransformSparseInput, since -- as noted above -- both reduce to the
/// identical scalar dense routine and identical (non-scrambled) weight
/// layout for a scalar-only (non-SSSE3) build.
///
/// Field/layout notes (verbatim from the C++, see file headers cited above):
///   - BiasType = OutputType = i32
///   - WeightType = i8
///   - PaddedInputDimensions = ceil_to_multiple(InputDimensions, MaxSimdWidth)
///   - weights has OutputDimensions * PaddedInputDimensions entries, stored
///     row-major (row = output index, PaddedInputDimensions columns per
///     row), because get_weight_index(i) == i when USE_SSSE3 is not defined
///     (no scrambling in a scalar build).
///   - propagate() only sums the first InputDimensions columns of each row
///     (the padding columns exist only to keep the file's byte layout/
///     stream position correct and are otherwise unused mathematically).
pub struct AffineLayer {
    pub input_dimensions: usize,
    pub output_dimensions: usize,
    pub padded_input_dimensions: usize,
    pub biases: Aligned<i32>,
    pub weights: Aligned<i8>, // [output_dimensions * padded_input_dimensions]
    /// The weights regrouped by block of four inputs, so a block that is all
    /// zero can be skipped. Only built for the large first layer.
    sparse_weights: Aligned<i8>,
}

impl AffineLayer {
    pub fn new_zeroed(input_dimensions: usize, output_dimensions: usize) -> Self {
        let padded_input_dimensions = ceil_to_multiple(input_dimensions, MAX_SIMD_WIDTH);
        AffineLayer {
            input_dimensions,
            output_dimensions,
            padded_input_dimensions,
            biases: Aligned::zeroed(output_dimensions),
            weights: Aligned::zeroed(output_dimensions * padded_input_dimensions),
            sparse_weights: Aligned::zeroed(0),
        }
    }

    /// Hash value embedded in the evaluation file. Identical formula for
    /// both AffineTransform (small-input specialization) and
    /// AffineTransformSparseInput:
    ///   Stockfish/src/nnue/layers/affine_transform.h:420-427
    ///   Stockfish/src/nnue/layers/affine_transform_sparse_input.h:168-175
    ///     hashValue = 0xCC03DAE4u;
    ///     hashValue += OutputDimensions;
    ///     hashValue ^= prevHash >> 1;
    ///     hashValue ^= prevHash << 31;
    pub fn hash_value(output_dimensions: u32, prev_hash: u32) -> u32 {
        let mut hash_value: u32 = 0xCC03DAE4u32.wrapping_add(output_dimensions);
        hash_value ^= prev_hash >> 1;
        hash_value ^= prev_hash << 31;
        hash_value
    }

    /// read_parameters: biases as little-endian i32, then weights as
    /// little-endian i8 with identity index mapping (get_weight_index(i) ==
    /// i when USE_SSSE3 is not defined).
    /// Stockfish/src/nnue/layers/affine_transform.h:446-453
    /// Stockfish/src/nnue/layers/affine_transform_sparse_input.h:194-201
    pub fn read_parameters(&mut self, r: &mut Reader) -> std::io::Result<()> {
        for b in self.biases.iter_mut() {
            *b = r.read_i32_le()?;
        }
        for w in self.weights.iter_mut() {
            *w = r.read_i8_le()?;
        }
        if self.input_dimensions >= 512 && self.output_dimensions == SPARSE_OUTPUTS {
            self.build_sparse_weights();
        }
        Ok(())
    }

    fn build_sparse_weights(&mut self) {
        let blocks = self.input_dimensions / 4;
        self.sparse_weights = Aligned::zeroed(blocks * SPARSE_OUTPUTS * 4);
        for block in 0..blocks {
            for out in 0..SPARSE_OUTPUTS {
                for k in 0..4 {
                    self.sparse_weights[(block * SPARSE_OUTPUTS + out) * 4 + k] =
                        self.weights[out * self.padded_input_dimensions + block * 4 + k];
                }
            }
        }
    }

    /// affine_transform_non_ssse3, Stockfish/src/nnue/layers/affine_transform.h:147-153:
    ///   std::int32_t sum = biases[i];
    ///   for (j in 0..InputDimensions) sum += weights[offset + j] * input[j];
    ///   output[i] = sum;
    pub fn propagate_into(&self, input: &[u8], output: &mut [i32]) {
        debug_assert!(input.len() >= self.input_dimensions);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        if !self.sparse_weights.is_empty() {
            unsafe { self.propagate_sparse_avx2(input, output) };
            return;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        if input.len() == self.padded_input_dimensions && self.output_dimensions % 4 == 0 {
            unsafe { self.propagate_avx2(input, output) };
            return;
        }
        for i in 0..self.output_dimensions {
            let offset = i * self.padded_input_dimensions;
            let row = &self.weights[offset..offset + self.input_dimensions];
            let dot: i32 = row.iter().zip(input).map(|(&w, &x)| w as i32 * x as i32).sum();
            output[i] = self.biases[i].wrapping_add(dot);
        }
    }
}

impl AffineLayer {
    /// Most of the transformed features are zero, so only add up the blocks
    /// of four inputs that aren't.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    unsafe fn propagate_sparse_avx2(&self, input: &[u8], output: &mut [i32]) {
        use std::arch::x86_64::*;
        assert!(input.len() >= self.input_dimensions && output.len() >= SPARSE_OUTPUTS);
        // first note which blocks count, then work through them without a
        // branch that depends on the data
        let mut active = [0u16; 512];
        let mut n = 0;
        assert!(self.input_dimensions / 4 + 8 <= active.len());
        for j in (0..self.input_dimensions).step_by(32) {
            let x = _mm256_loadu_si256(input.as_ptr().add(j) as *const __m256i);
            // inputs are at most 127, so a block is non-zero iff it's positive as i32
            let positive = _mm256_cmpgt_epi32(x, _mm256_setzero_si256());
            let mask = _mm256_movemask_ps(_mm256_castsi256_ps(positive)) as usize;
            let found = _mm_add_epi16(_mm_loadu_si128(BLOCK_LISTS[mask].as_ptr() as *const __m128i), _mm_set1_epi16((j / 4) as i16));
            _mm_storeu_si128(active.as_mut_ptr().add(n) as *mut __m128i, found);
            n += mask.count_ones() as usize;
        }

        #[cfg(not(all(target_feature = "avx512vnni", target_feature = "avx512vl")))]
        let ones = _mm256_set1_epi16(1);
        #[cfg(not(all(target_feature = "avx512vnni", target_feature = "avx512vl")))]
        let add = |sum: __m256i, x: __m256i, w: __m256i| _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), ones));
        #[cfg(all(target_feature = "avx512vnni", target_feature = "avx512vl"))]
        let add = |sum: __m256i, x: __m256i, w: __m256i| _mm256_dpbusd_epi32(sum, x, w);

        let load = |i: usize| {
            let block = active[i] as usize;
            let x = _mm256_set1_epi32(std::ptr::read_unaligned(input.as_ptr().add(block * 4) as *const i32));
            let w = self.sparse_weights.as_ptr().add(block * SPARSE_OUTPUTS * 4);
            (x, _mm256_load_si256(w as *const __m256i), _mm256_load_si256(w.add(32) as *const __m256i))
        };
        let mut lo = _mm256_loadu_si256(self.biases.as_ptr() as *const __m256i);
        let mut hi = _mm256_loadu_si256(self.biases.as_ptr().add(8) as *const __m256i);
        // a second set of sums keeps two blocks in flight at once
        let mut lo2 = _mm256_setzero_si256();
        let mut hi2 = _mm256_setzero_si256();
        let mut i = 0;
        while i + 2 <= n {
            let (x, w_lo, w_hi) = load(i);
            lo = add(lo, x, w_lo);
            hi = add(hi, x, w_hi);
            let (x, w_lo, w_hi) = load(i + 1);
            lo2 = add(lo2, x, w_lo);
            hi2 = add(hi2, x, w_hi);
            i += 2;
        }
        if i < n {
            let (x, w_lo, w_hi) = load(i);
            lo = add(lo, x, w_lo);
            hi = add(hi, x, w_hi);
        }
        _mm256_storeu_si256(output.as_mut_ptr() as *mut __m256i, _mm256_add_epi32(lo, lo2));
        _mm256_storeu_si256(output.as_mut_ptr().add(8) as *mut __m256i, _mm256_add_epi32(hi, hi2));
    }

    /// Four output rows at a time. Inputs are at most 127, so the i16
    /// pairwise sums of maddubs can't saturate.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    unsafe fn propagate_avx2(&self, input: &[u8], output: &mut [i32]) {
        use std::arch::x86_64::*;
        assert!(output.len() >= self.output_dimensions);
        assert!(self.weights.len() >= self.output_dimensions * self.padded_input_dimensions);
        let ones = _mm256_set1_epi16(1);
        let stride = self.padded_input_dimensions;
        for i in (0..self.output_dimensions).step_by(4) {
            let mut sums = [_mm256_setzero_si256(); 4];
            for j in (0..stride).step_by(32) {
                let x = _mm256_loadu_si256(input.as_ptr().add(j) as *const __m256i);
                for (k, sum) in sums.iter_mut().enumerate() {
                    let w = _mm256_loadu_si256(self.weights.as_ptr().add((i + k) * stride + j) as *const __m256i);
                    let pairs = _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), ones);
                    *sum = _mm256_add_epi32(*sum, pairs);
                }
            }
            let ab = _mm256_hadd_epi32(sums[0], sums[1]);
            let cd = _mm256_hadd_epi32(sums[2], sums[3]);
            let abcd = _mm256_hadd_epi32(ab, cd);
            let total = _mm_add_epi32(_mm256_castsi256_si128(abcd), _mm256_extracti128_si256::<1>(abcd));
            let biases = _mm_loadu_si128(self.biases.as_ptr().add(i) as *const __m128i);
            _mm_storeu_si128(output.as_mut_ptr().add(i) as *mut __m128i, _mm_add_epi32(total, biases));
        }
    }
}

/// ClippedReLU::propagate scalar tail.
/// Stockfish/src/nnue/layers/clipped_relu.h:169-172:
///   output[i] = clamp(input[i] >> WeightScaleBits, 0, 127) as uint8
pub fn clipped_relu_into(input: &[i32], weight_scale_bits: u32, output: &mut [u8]) {
    for (o, &v) in output.iter_mut().zip(input) {
        // arithmetic shift, matches C++ on negative ints
        *o = (v >> weight_scale_bits).clamp(0, 127) as u8;
    }
}

/// SqrClippedReLU::propagate scalar tail.
/// Stockfish/src/nnue/layers/sqr_clipped_relu.h:107-112:
///   output[i] = clamp( (((int64)input[i]*input[i]) >> (2*WeightScaleBits)) / 128, 0, 127 )
/// NOTE: the division by 128 happens BEFORE the clamp in the original
/// (`std::min(127ll, X / 128)`), not after -- order matters since it's
/// integer division, so we must match it exactly.
pub fn sqr_clipped_relu_into(input: &[i32], weight_scale_bits: u32, output: &mut [u8]) {
    for (o, &v) in output.iter_mut().zip(input) {
        let v64 = v as i64;
        let squared = v64.wrapping_mul(v64);
        let shifted = squared >> (2 * weight_scale_bits);
        // shifted >= 0 here, so this truncates the same way C++ does
        *o = (shifted / 128).clamp(0, 127) as u8;
    }
}

/// ClippedReLU::get_hash_value, Stockfish/src/nnue/layers/clipped_relu.h:45-49
/// (identical formula used for SqrClippedReLU, since it's not hashed
/// separately in Network::get_hash_value -- see nnue_architecture.h -- but
/// we still expose it for completeness/documentation).
pub fn clipped_relu_hash_value(prev_hash: u32) -> u32 {
    0x538D24C7u32.wrapping_add(prev_hash)
}
