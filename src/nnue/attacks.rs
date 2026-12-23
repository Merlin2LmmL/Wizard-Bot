//! The squares each side attacks, for all its pieces at once.

use crate::bitboard::*;
use crate::position::PieceType;

/// Squares attacked by white and by black. A piece that stands on a square its
/// own side attacks is defended.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Attacks {
    pub all: [Bitboard; 2],
    pub pawns: [Bitboard; 2],
}

const FILE_B: Bitboard = FILE_A << 1;
const FILE_G: Bitboard = FILE_A << 6;
const FILE_H: Bitboard = FILE_A << 7;

fn knights_reach(knights: Bitboard) -> Bitboard {
    let one = knights >> 1 & !FILE_H | knights << 1 & !FILE_A;
    let two = knights >> 2 & !(FILE_G | FILE_H) | knights << 2 & !(FILE_A | FILE_B);
    one << 16 | one >> 16 | two << 8 | two >> 8
}

impl Attacks {
    #[inline]
    pub fn new(pieces: &[[Bitboard; 6]; 2], occupied: Bitboard, kings: [u8; 2]) -> Self {
        let of = |pt: PieceType| [pieces[0][pt as usize], pieces[1][pt as usize]];
        let (pawns, knights) = (of(PieceType::Pawn), of(PieceType::Knight));
        let (bishops, rooks, queens) = (of(PieceType::Bishop), of(PieceType::Rook), of(PieceType::Queen));
        let pawns = [
            (pawns[0] & !FILE_A) << 7 | (pawns[0] & !FILE_H) << 9,
            (pawns[1] & !FILE_A) >> 9 | (pawns[1] & !FILE_H) >> 7,
        ];
        let straight = [rooks[0] | queens[0], rooks[1] | queens[1]];
        let diagonal = [bishops[0] | queens[0], bishops[1] | queens[1]];
        let sliders = sliders_reach(straight, diagonal, occupied);
        let all = [0, 1].map(|side| pawns[side] | knights_reach(knights[side]) | king_attacks(kings[side]) | sliders[side]);
        Attacks { all, pawns }
    }
}

/// Moves all sliders at once, in four directions per vector and doubling the
/// distance each time.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
fn sliders_reach(straight: [Bitboard; 2], diagonal: [Bitboard; 2], occupied: Bitboard) -> [Bitboard; 2] {
    use std::arch::x86_64::*;
    // SAFETY: the instructions belong to the build target.
    unsafe {
        let boards = |b: [Bitboard; 4]| _mm256_setr_epi64x(b[0] as i64, b[1] as i64, b[2] as i64, b[3] as i64);
        let one = _mm256_setr_epi64x(1, 8, 7, 9);
        let (two, four) = (_mm256_slli_epi64::<1>(one), _mm256_slli_epi64::<2>(one));
        let empty = _mm256_set1_epi64x(!occupied as i64);
        // where a step may end without having left the board on the side
        let up = boards([!FILE_A, ALL, !FILE_H, !FILE_A]);
        let down = boards([!FILE_H, ALL, !FILE_A, !FILE_H]);
        macro_rules! slide {
            ($from:expr, $shift:ident, $inside:expr) => {{
                let mut reached = $from;
                let mut open = _mm256_and_si256(empty, $inside);
                reached = _mm256_or_si256(reached, _mm256_and_si256(open, $shift(reached, one)));
                open = _mm256_and_si256(open, $shift(open, one));
                reached = _mm256_or_si256(reached, _mm256_and_si256(open, $shift(reached, two)));
                open = _mm256_and_si256(open, $shift(open, two));
                reached = _mm256_or_si256(reached, _mm256_and_si256(open, $shift(reached, four)));
                _mm256_and_si256($shift(reached, one), $inside)
            }};
        }
        [0, 1].map(|side| {
            let from = boards([straight[side], straight[side], diagonal[side], diagonal[side]]);
            let all = _mm256_or_si256(slide!(from, _mm256_sllv_epi64, up), slide!(from, _mm256_srlv_epi64, down));
            let half = _mm_or_si128(_mm256_castsi256_si128(all), _mm256_extracti128_si256::<1>(all));
            (_mm_cvtsi128_si64(half) | _mm_extract_epi64::<1>(half)) as Bitboard
        })
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
fn sliders_reach(straight: [Bitboard; 2], diagonal: [Bitboard; 2], occupied: Bitboard) -> [Bitboard; 2] {
    [0, 1].map(|side| {
        let (mut straight, mut diagonal) = (straight[side], diagonal[side]);
        let mut all = 0;
        while straight != 0 {
            all |= rook_attacks(pop_lsb(&mut straight), occupied);
        }
        while diagonal != 0 {
            all |= bishop_attacks(pop_lsb(&mut diagonal), occupied);
        }
        all
    })
}
