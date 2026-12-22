//! Training data: self-play games written as fixed-size records of the
//! active NNUE features, so the trainer never has to know the board.
//!
//! Record (136 bytes): 32 u16 feature indices for white's view, 32 for
//! black's (unused slots 0xFFFF), side to move (0 white), layer-stack
//! bucket, i16 score (side to move, cp), i8 result (side to move: -1/0/1).

use crate::eval::to_nnue;
use crate::movegen::{generate_legal_moves, is_in_check};
use crate::nnue::features::{append_active_indices, ActiveIndices};
use crate::nnue::position::{BLACK, WHITE};
use crate::position::*;
use crate::search::{iterative_deepening, SearchLimits, SearchState, GO_TOKEN, HARD_DEADLINE_BITS, MAX_DEPTH, NODE_LIMIT};
use std::io::Write;
use std::sync::atomic::Ordering;

pub const RECORD_BYTES: usize = 136;

pub fn record(pos: &Position, score: i32, result: i8) -> [u8; RECORD_BYTES] {
    let nnue_pos = to_nnue(pos);
    let mut out = [0xFFu8; RECORD_BYTES];
    for (side, perspective) in [WHITE, BLACK].into_iter().enumerate() {
        let mut active = ActiveIndices::new();
        append_active_indices(&nnue_pos, perspective, &mut active);
        for (i, &index) in active.as_slice().iter().enumerate() {
            out[(side * 32 + i) * 2..(side * 32 + i) * 2 + 2].copy_from_slice(&(index as u16).to_le_bytes());
        }
    }
    out[128] = pos.side_to_move.idx() as u8;
    out[129] = ((pos.occ_all.count_ones() as i32 - 1) / 4) as u8;
    out[130..132].copy_from_slice(&(score.clamp(-32000, 32000) as i16).to_le_bytes());
    out[132] = result as u8;
    out[133..].fill(0);
    out
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn insufficient_material(pos: &Position) -> bool {
    crate::search::is_insufficient_material(pos)
}

/// Plays `games` games at a fixed depth (from 1000 up: that many nodes per
/// move) and appends every quiet position to `out`.
/// Returns the number of positions written.
pub fn generate<W: Write>(games: usize, depth: i32, seed: u64, out: &mut W) -> usize {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    // no clock: the default deadline of 0 would end every search at once
    HARD_DEADLINE_BITS.store(f64::MAX.to_bits(), Ordering::SeqCst);
    let depth = if depth >= 1000 {
        NODE_LIMIT.store(depth as u64, Ordering::SeqCst);
        MAX_DEPTH
    } else {
        depth
    };
    let mut written = 0;
    let mut state = SearchState::new();
    for _ in 0..games {
        let mut pos = Position::startpos();
        // random opening so the games differ
        let random_plies = 8 + (rng.next() % 3) as usize;
        let mut ok = true;
        for _ in 0..random_plies {
            let mut list = MoveList::new();
            generate_legal_moves(&pos, &mut list);
            if list.count == 0 {
                ok = false;
                break;
            }
            let m = list.as_slice()[(rng.next() % list.count as u64) as usize];
            pos.make_move(m);
        }
        if !ok {
            continue;
        }

        let mut kept: Vec<(Position, i32)> = Vec::new();
        let mut result_white: i8 = 0;
        let mut winning_streak = 0;
        let mut last_sign = 0;
        for _ply in 0..400 {
            let mut list = MoveList::new();
            generate_legal_moves(&pos, &mut list);
            let in_check = is_in_check(&pos, pos.side_to_move);
            if list.count == 0 {
                if in_check {
                    result_white = if pos.side_to_move == Color::White { -1 } else { 1 };
                }
                break;
            }
            let repeats = pos.undo_stack.iter().filter(|u| u.prev_zobrist == pos.zobrist_key).count();
            if pos.halfmove_clock >= 100 || insufficient_material(&pos) || repeats >= 2 {
                break;
            }
            state.local.stopped = false;
            let limits = SearchLimits { max_depth: depth, deadline_ms: f64::MAX };
            let best = iterative_deepening(&mut pos, &mut state, limits, GO_TOKEN.load(Ordering::SeqCst), |_| {});
            let score = state.local.root_score;
            if best.is_null() {
                break;
            }
            // adjudicate clearly decided games
            let sign = if score.abs() >= 1200 { score.signum() } else { 0 };
            winning_streak = if sign != 0 && sign == last_sign { winning_streak + 1 } else if sign != 0 { 1 } else { 0 };
            last_sign = sign;
            if winning_streak >= 4 {
                let stm_wins = score > 0;
                result_white = if (pos.side_to_move == Color::White) == stm_wins { 1 } else { -1 };
                break;
            }
            if !in_check && !best.flag().is_capture() && !best.flag().is_promotion() && score.abs() < 2000 {
                kept.push((pos.clone(), score));
            }
            pos.make_move(best);
        }
        for (p, score) in &kept {
            let result = if p.side_to_move == Color::White { result_white } else { -result_white };
            out.write_all(&record(p, *score, result)).unwrap();
            written += 1;
        }
    }
    written
}
