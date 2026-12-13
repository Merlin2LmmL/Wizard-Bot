use super::thread_state::SearchState;
use super::MAX_MATE_PLY;
use crate::bitboard::*;
use crate::eval::MATE_SCORE;
use crate::position::*;

pub(crate) fn score_to_tt(score: i32, ply: i32) -> i32 {
    if score >= MATE_SCORE - MAX_MATE_PLY {
        score + ply
    } else if score <= -(MATE_SCORE - MAX_MATE_PLY) {
        score - ply
    } else {
        score
    }
}

pub(crate) fn score_from_tt(score: i32, ply: i32) -> i32 {
    if score >= MATE_SCORE - MAX_MATE_PLY {
        score - ply
    } else if score <= -(MATE_SCORE - MAX_MATE_PLY) {
        score + ply
    } else {
        score
    }
}

pub fn is_insufficient_material(pos: &Position) -> bool {
    let heavy = [PieceType::Pawn, PieceType::Rook, PieceType::Queen];
    if heavy.iter().any(|&pt| pos.pieces[0][pt as usize] | pos.pieces[1][pt as usize] != 0) {
        return false;
    }
    let total_pieces: u32 = (0..2)
        .map(|c| (0..6).map(|pt| popcount(pos.pieces[c][pt])).sum::<u32>())
        .sum();
    if total_pieces == 2 {
        return true;
    }
    if total_pieces == 3 {
        for c in 0..2 {
            if popcount(pos.pieces[c][PieceType::Bishop as usize]) == 1
                || popcount(pos.pieces[c][PieceType::Knight as usize]) == 1
            {
                return true;
            }
        }
        return false;
    }
    // all non-king pieces are bishops, same color square
    let mut all_bishops = true;
    let mut bishop_count = 0i32;
    let mut color_sum = 0i32;
    for c in 0..2 {
        for pt in 0..6 {
            let bb = pos.pieces[c][pt];
            if pt == PieceType::King as usize {
                continue;
            }
            if bb != 0 {
                if pt != PieceType::Bishop as usize {
                    all_bishops = false;
                } else {
                    let mut b = bb;
                    while b != 0 {
                        let s = pop_lsb(&mut b);
                        bishop_count += 1;
                        color_sum += ((rank_of(s) + file_of(s)) % 2) as i32;
                    }
                }
            }
        }
    }
    if all_bishops && bishop_count > 0 && (color_sum == 0 || color_sum == bishop_count) {
        return true;
    }
    false
}

/// Draw by insufficient material, fifty-move rule or repetition. Needs no
/// move list, so callers can test it before generating moves.
pub(crate) fn draw_score(pos: &Position, state: &SearchState) -> Option<i32> {
    if is_insufficient_material(pos) {
        return Some(0);
    }
    if pos.halfmove_clock >= 100 || state.is_search_repetition(pos.zobrist_key, pos.halfmove_clock) {
        let contempt = super::CONTEMPT.load(std::sync::atomic::Ordering::Relaxed);
        let mut score = if pos.side_to_move.idx() == state.local.root_stm { -contempt } else { contempt };
        if super::params::DRAW_JITTER.get() != 0 {
            // +-1 by node count: with one fixed draw value the search tends
            // to settle for the first repetition it finds
            score += (state.local.nodes & 2) as i32 - 1;
        }
        return Some(score);
    }
    None
}
