//! Vectors of 16 bit numbers (seen as bytes or 32 bit numbers where the name of
//! an operation says so), for whatever the build target offers.

#![allow(clippy::missing_safety_doc)]

pub use target::*;

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
mod target {
    use std::arch::x86_64::*;

    pub type Vector = __m512i;
    pub const SHORTS: usize = 32;
    /// Vectors to work on at once so that the registers suffice.
    pub const BLOCK: usize = 16;

    #[inline(always)]
    pub unsafe fn load<T>(from: *const T) -> Vector {
        _mm512_load_si512(from as *const _)
    }
    #[inline(always)]
    pub unsafe fn store<T>(to: *mut T, v: Vector) {
        _mm512_store_si512(to as *mut _, v)
    }
    /// Order of the 8 byte groups of a row in memory, for `add_byte_rows`.
    pub const ROW_ORDER: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];
    #[inline(always)]
    pub unsafe fn all_shorts(v: i16) -> Vector {
        _mm512_set1_epi16(v)
    }
    #[inline(always)]
    pub unsafe fn all_ints(v: i32) -> Vector {
        _mm512_set1_epi32(v)
    }
    #[inline(always)]
    pub unsafe fn add_shorts(a: Vector, b: Vector) -> Vector {
        _mm512_add_epi16(a, b)
    }
    #[inline(always)]
    pub unsafe fn sub_shorts(a: Vector, b: Vector) -> Vector {
        _mm512_sub_epi16(a, b)
    }
    #[inline(always)]
    pub unsafe fn min_shorts(a: Vector, b: Vector) -> Vector {
        _mm512_min_epi16(a, b)
    }
    #[inline(always)]
    pub unsafe fn max_shorts(a: Vector, b: Vector) -> Vector {
        _mm512_max_epi16(a, b)
    }
    /// a * b / 512 for a in 0..=255.
    #[inline(always)]
    pub unsafe fn scaled_product(a: Vector, b: Vector) -> Vector {
        _mm512_mulhi_epi16(_mm512_slli_epi16::<7>(a), b)
    }
    /// Both vectors as bytes in order, negative numbers as 0.
    #[inline(always)]
    pub unsafe fn to_bytes(a: Vector, b: Vector) -> Vector {
        let order = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
        _mm512_permutexvar_epi64(order, _mm512_packus_epi16(a, b))
    }
    /// To every int of `sum` the products of four unsigned with four signed bytes.
    #[inline(always)]
    pub unsafe fn add_products(sum: Vector, unsigned: Vector, signed: Vector) -> Vector {
        #[cfg(target_feature = "avx512vnni")]
        return _mm512_dpbusd_epi32(sum, unsigned, signed);
        #[cfg(not(target_feature = "avx512vnni"))]
        {
            let pairs = _mm512_maddubs_epi16(unsigned, signed);
            _mm512_add_epi32(sum, _mm512_madd_epi16(pairs, _mm512_set1_epi16(1)))
        }
    }
    #[inline(always)]
    pub unsafe fn add_ints(a: Vector, b: Vector) -> Vector {
        _mm512_add_epi32(a, b)
    }
    /// Products of unsigned with signed bytes, summed up in twos.
    #[inline(always)]
    pub unsafe fn multiply_bytes(unsigned: Vector, signed: Vector) -> Vector {
        _mm512_maddubs_epi16(unsigned, signed)
    }
    /// To every int of `sum` two neighbouring shorts.
    #[inline(always)]
    pub unsafe fn add_short_pairs(sum: Vector, shorts: Vector) -> Vector {
        _mm512_add_epi32(sum, _mm512_madd_epi16(shorts, _mm512_set1_epi16(1)))
    }
    /// Which of the ints are not zero; they can't be negative.
    #[inline(always)]
    pub unsafe fn nonzero_ints(v: Vector) -> u32 {
        _mm512_test_epi32_mask(v, v) as u32
    }
    /// The bytes at `a` less those at `b` as two vectors of shorts. Both rows
    /// are in `ROW_ORDER` and count from -128.
    #[inline(always)]
    pub unsafe fn subtract_byte_rows(a: *const i8, b: *const i8) -> [Vector; 2] {
        let (a, b, signs) = (load(a), load(b), _mm512_set1_epi16(i16::from_le_bytes([1, 255])));
        [_mm512_maddubs_epi16(_mm512_unpacklo_epi8(a, b), signs), _mm512_maddubs_epi16(_mm512_unpackhi_epi8(a, b), signs)]
    }
    #[inline(always)]
    pub fn differing(a: &[u8; 64], b: &[u8; 64]) -> u64 {
        // SAFETY: unaligned loads of exactly the arrays.
        unsafe { _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(a.as_ptr() as *const _), _mm512_loadu_si512(b.as_ptr() as *const _)) }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(all(target_feature = "avx512f", target_feature = "avx512bw"))))]
mod target {
    use std::arch::x86_64::*;

    pub type Vector = __m256i;
    pub const SHORTS: usize = 16;
    pub const BLOCK: usize = 8;

    #[inline(always)]
    pub unsafe fn load<T>(from: *const T) -> Vector {
        _mm256_load_si256(from as *const _)
    }
    #[inline(always)]
    pub unsafe fn store<T>(to: *mut T, v: Vector) {
        _mm256_store_si256(to as *mut _, v)
    }
    /// Order of the 8 byte groups of a row in memory, for `add_byte_rows`.
    pub const ROW_ORDER: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];
    #[inline(always)]
    pub unsafe fn all_shorts(v: i16) -> Vector {
        _mm256_set1_epi16(v)
    }
    #[inline(always)]
    pub unsafe fn all_ints(v: i32) -> Vector {
        _mm256_set1_epi32(v)
    }
    #[inline(always)]
    pub unsafe fn add_shorts(a: Vector, b: Vector) -> Vector {
        _mm256_add_epi16(a, b)
    }
    #[inline(always)]
    pub unsafe fn sub_shorts(a: Vector, b: Vector) -> Vector {
        _mm256_sub_epi16(a, b)
    }
    #[inline(always)]
    pub unsafe fn min_shorts(a: Vector, b: Vector) -> Vector {
        _mm256_min_epi16(a, b)
    }
    #[inline(always)]
    pub unsafe fn max_shorts(a: Vector, b: Vector) -> Vector {
        _mm256_max_epi16(a, b)
    }
    /// a * b / 512 for a in 0..=255.
    #[inline(always)]
    pub unsafe fn scaled_product(a: Vector, b: Vector) -> Vector {
        _mm256_mulhi_epi16(_mm256_slli_epi16::<7>(a), b)
    }
    /// Both vectors as bytes in order, negative numbers as 0.
    #[inline(always)]
    pub unsafe fn to_bytes(a: Vector, b: Vector) -> Vector {
        _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi16(a, b))
    }
    /// To every int of `sum` the products of four unsigned with four signed bytes.
    #[inline(always)]
    pub unsafe fn add_products(sum: Vector, unsigned: Vector, signed: Vector) -> Vector {
        let pairs = _mm256_maddubs_epi16(unsigned, signed);
        _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)))
    }
    #[inline(always)]
    pub unsafe fn add_ints(a: Vector, b: Vector) -> Vector {
        _mm256_add_epi32(a, b)
    }
    /// Products of unsigned with signed bytes, summed up in twos.
    #[inline(always)]
    pub unsafe fn multiply_bytes(unsigned: Vector, signed: Vector) -> Vector {
        _mm256_maddubs_epi16(unsigned, signed)
    }
    /// To every int of `sum` two neighbouring shorts.
    #[inline(always)]
    pub unsafe fn add_short_pairs(sum: Vector, shorts: Vector) -> Vector {
        _mm256_add_epi32(sum, _mm256_madd_epi16(shorts, _mm256_set1_epi16(1)))
    }
    /// Which of the ints are not zero; they can't be negative.
    #[inline(always)]
    pub unsafe fn nonzero_ints(v: Vector) -> u32 {
        _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(v, _mm256_setzero_si256()))) as u32
    }
    /// The bytes at `a` less those at `b` as two vectors of shorts. Both rows
    /// are in `ROW_ORDER` and count from -128.
    #[inline(always)]
    pub unsafe fn subtract_byte_rows(a: *const i8, b: *const i8) -> [Vector; 2] {
        let (a, b, signs) = (load(a), load(b), _mm256_set1_epi16(i16::from_le_bytes([1, 255])));
        [_mm256_maddubs_epi16(_mm256_unpacklo_epi8(a, b), signs), _mm256_maddubs_epi16(_mm256_unpackhi_epi8(a, b), signs)]
    }
    #[inline(always)]
    pub fn differing(a: &[u8; 64], b: &[u8; 64]) -> u64 {
        // SAFETY: unaligned loads that stay within the arrays.
        unsafe {
            let same = |i: usize| {
                let (a, b) = (a.as_ptr().add(i) as *const _, b.as_ptr().add(i) as *const _);
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256(a), _mm256_loadu_si256(b))) as u32 as u64
            };
            !(same(0) | same(32) << 32)
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", any(target_feature = "avx2", all(target_feature = "avx512f", target_feature = "avx512bw")))))]
mod target {
    use std::array::from_fn;
    use std::mem::transmute;

    #[derive(Clone, Copy)]
    #[repr(C, align(16))]
    pub struct Vector([i16; 8]);
    pub const SHORTS: usize = 8;
    pub const BLOCK: usize = 8;

    #[inline(always)]
    unsafe fn ints(v: Vector) -> [i32; 4] {
        transmute(v)
    }
    #[inline(always)]
    pub unsafe fn load<T>(from: *const T) -> Vector {
        *(from as *const Vector)
    }
    #[inline(always)]
    pub unsafe fn store<T>(to: *mut T, v: Vector) {
        *(to as *mut Vector) = v
    }
    /// Order of the 8 byte groups of a row in memory, for `add_byte_rows`.
    pub const ROW_ORDER: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    #[inline(always)]
    pub unsafe fn all_shorts(v: i16) -> Vector {
        Vector([v; 8])
    }
    #[inline(always)]
    pub unsafe fn all_ints(v: i32) -> Vector {
        transmute([v; 4])
    }
    #[inline(always)]
    pub unsafe fn add_shorts(a: Vector, b: Vector) -> Vector {
        Vector(from_fn(|i| a.0[i].wrapping_add(b.0[i])))
    }
    #[inline(always)]
    pub unsafe fn sub_shorts(a: Vector, b: Vector) -> Vector {
        Vector(from_fn(|i| a.0[i].wrapping_sub(b.0[i])))
    }
    #[inline(always)]
    pub unsafe fn min_shorts(a: Vector, b: Vector) -> Vector {
        Vector(from_fn(|i| a.0[i].min(b.0[i])))
    }
    #[inline(always)]
    pub unsafe fn max_shorts(a: Vector, b: Vector) -> Vector {
        Vector(from_fn(|i| a.0[i].max(b.0[i])))
    }
    /// a * b / 512 for a in 0..=255.
    #[inline(always)]
    pub unsafe fn scaled_product(a: Vector, b: Vector) -> Vector {
        Vector(from_fn(|i| (a.0[i] as i32 * b.0[i] as i32 >> 9) as i16))
    }
    /// Both vectors as bytes in order, negative numbers as 0.
    #[inline(always)]
    pub unsafe fn to_bytes(a: Vector, b: Vector) -> Vector {
        let bytes: [u8; 16] = from_fn(|i| if i < 8 { a.0[i] } else { b.0[i - 8] }.clamp(0, 255) as u8);
        transmute(bytes)
    }
    /// To every int of `sum` the products of four unsigned with four signed bytes.
    #[inline(always)]
    pub unsafe fn add_products(sum: Vector, unsigned: Vector, signed: Vector) -> Vector {
        let (sum, u, s): ([i32; 4], [u8; 16], [i8; 16]) = (ints(sum), transmute(unsigned), transmute(signed));
        transmute::<[i32; 4], Vector>(from_fn(|i| sum[i] + (4 * i..4 * i + 4).map(|j| u[j] as i32 * s[j] as i32).sum::<i32>()))
    }
    #[inline(always)]
    pub unsafe fn add_ints(a: Vector, b: Vector) -> Vector {
        let (a, b) = (ints(a), ints(b));
        transmute::<[i32; 4], Vector>(from_fn(|i| a[i] + b[i]))
    }
    /// Products of unsigned with signed bytes, summed up in twos.
    #[inline(always)]
    pub unsafe fn multiply_bytes(unsigned: Vector, signed: Vector) -> Vector {
        let (u, s): ([u8; 16], [i8; 16]) = (transmute(unsigned), transmute(signed));
        Vector(from_fn(|i| u[2 * i] as i16 * s[2 * i] as i16 + u[2 * i + 1] as i16 * s[2 * i + 1] as i16))
    }
    /// To every int of `sum` two neighbouring shorts.
    #[inline(always)]
    pub unsafe fn add_short_pairs(sum: Vector, shorts: Vector) -> Vector {
        let sum = ints(sum);
        transmute::<[i32; 4], Vector>(from_fn(|i| sum[i] + shorts.0[2 * i] as i32 + shorts.0[2 * i + 1] as i32))
    }
    /// Which of the ints are not zero; they can't be negative.
    #[inline(always)]
    pub unsafe fn nonzero_ints(v: Vector) -> u32 {
        ints(v).iter().enumerate().map(|(i, &n)| ((n != 0) as u32) << i).sum()
    }
    /// The bytes at `a` less those at `b` as two vectors of shorts. Both rows
    /// are in `ROW_ORDER` and count from -128.
    #[inline(always)]
    pub unsafe fn subtract_byte_rows(a: *const i8, b: *const i8) -> [Vector; 2] {
        let difference = |i: usize| *a.add(i) as u8 as i16 - *b.add(i) as u8 as i16;
        [Vector(from_fn(difference)), Vector(from_fn(|i| difference(i + 8)))]
    }
    #[inline(always)]
    pub fn differing(a: &[u8; 64], b: &[u8; 64]) -> u64 {
        (0..64).map(|i| ((a[i] != b[i]) as u64) << i).sum()
    }
}
