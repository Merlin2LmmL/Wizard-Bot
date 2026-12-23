//! The board as the network sees it: what stands where, and in which state.

use crate::bitboard::*;
use crate::nnue::simd::differing;

/// For every square the code of the piece plus 16 times its state, 0 if empty.
/// A state is 2 * attacked + defended; attacked may count 2 for a pawn.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Squares([u8; 64]);

impl Squares {
    pub const EMPTY: Squares = Squares([0; 64]);

    #[inline(always)]
    pub fn get(&self, square: u8) -> u8 {
        self.0[square as usize & 63]
    }

    /// Squares that don't hold the same on both boards.
    #[inline(always)]
    pub fn changed(&self, other: &Squares) -> Bitboard {
        differing(&self.0, &other.0)
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
    #[inline(always)]
    pub fn new(codes: &[u8; 64], defended: Bitboard, attacked: Bitboard, by_pawn: Bitboard) -> Self {
        use std::arch::x86_64::*;
        // SAFETY: the instructions belong to the build target, loads and
        // stores cover exactly the arrays.
        unsafe {
            let mut v = _mm512_loadu_si512(codes.as_ptr() as *const _);
            v = _mm512_mask_add_epi8(v, defended, v, _mm512_set1_epi8(16));
            v = _mm512_mask_add_epi8(v, attacked, v, _mm512_set1_epi8(32));
            v = _mm512_mask_add_epi8(v, by_pawn, v, _mm512_set1_epi8(32));
            let mut squares = Squares::EMPTY;
            _mm512_store_si512(squares.0.as_mut_ptr() as *mut _, v);
            squares
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(all(target_feature = "avx512f", target_feature = "avx512bw"))))]
    #[inline(always)]
    pub fn new(codes: &[u8; 64], defended: Bitboard, attacked: Bitboard, by_pawn: Bitboard) -> Self {
        use std::arch::x86_64::*;
        // SAFETY: the instructions belong to the build target, loads and
        // stores cover exactly the arrays.
        unsafe {
            let spread = _mm256_setr_epi64x(0, 0x0101_0101_0101_0101, 0x0202_0202_0202_0202, 0x0303_0303_0303_0303);
            let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
            let marked = |board: Bitboard, by: i8| {
                let v = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(board as i32), spread), bits);
                _mm256_and_si256(_mm256_cmpeq_epi8(v, bits), _mm256_set1_epi8(by))
            };
            let mut squares = Squares::EMPTY;
            for half in 0..2 {
                let part = |board: Bitboard| board >> (32 * half);
                let mut v = _mm256_loadu_si256(codes.as_ptr().add(32 * half) as *const _);
                v = _mm256_add_epi8(v, marked(part(defended), 16));
                v = _mm256_add_epi8(v, marked(part(attacked), 32));
                v = _mm256_add_epi8(v, marked(part(by_pawn), 32));
                _mm256_store_si256(squares.0.as_mut_ptr().add(32 * half) as *mut _, v);
            }
            squares
        }
    }

    #[cfg(not(all(target_arch = "x86_64", any(target_feature = "avx2", all(target_feature = "avx512f", target_feature = "avx512bw")))))]
    pub fn new(codes: &[u8; 64], defended: Bitboard, attacked: Bitboard, by_pawn: Bitboard) -> Self {
        let on = |board: Bitboard, square: usize| (board >> square & 1) as u8;
        Squares(std::array::from_fn(|s| codes[s] + 16 * on(defended, s) + 32 * (on(attacked, s) + on(by_pawn, s))))
    }
}
