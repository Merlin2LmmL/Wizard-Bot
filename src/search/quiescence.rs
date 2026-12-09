use super::helpers::{draw_score, score_from_tt, score_to_tt};
use super::ordering::MovePicker;
use super::thread_state::SearchState;
use super::tt::Bound;
use super::{static_eval, MAX_PLY};
use crate::eval::MATE_SCORE;
use crate::movegen::{generate_legal_moves, is_in_check, see_ge};
use crate::position::*;

/// Resolves captures (and check evasions) so the static eval is only taken in
/// quiet positions.
pub(crate) fn quiescence(pos: &mut Position, state: &mut SearchState, mut alpha: i32, beta: i32, ply: usize) -> i32 {
    state.local.nodes += 1;
    state.local.pv_len[ply.min(MAX_PLY - 1)] = 0;
    if state.time_up() {
        return 0;
    }
    if let Some(s) = draw_score(pos, state) {
        return s;
    }
    if ply >= MAX_PLY - 1 {
        return static_eval(pos);
    }

    let is_pv = beta - alpha > 1;
    let tt = state.shared.probe(pos.zobrist_key);
    if let Some(e) = tt {
        let score = score_from_tt(e.score, ply as i32);
        let usable = match e.bound {
            Bound::Exact => true,
            Bound::Lower => score >= beta,
            Bound::Upper => score <= alpha,
        };
        if !is_pv && usable {
            return score;
        }
    }

    let in_check = is_in_check(pos, pos.side_to_move);
    let mut list = MoveList::new();
    generate_legal_moves(pos, &mut list);
    if list.count == 0 {
        return if in_check { -MATE_SCORE + ply as i32 } else { 0 };
    }

    let mut best;
    let raw_eval;
    if in_check {
        raw_eval = 0;
        best = -MATE_SCORE + ply as i32;
    } else {
        raw_eval = tt.map_or_else(|| static_eval(pos), |e| e.eval);
        best = state.local.history.corrected_eval(pos, raw_eval);
        if let Some(e) = tt {
            let score = score_from_tt(e.score, ply as i32);
            let tighter = match e.bound {
                Bound::Exact => true,
                Bound::Lower => score > best,
                Bound::Upper => score < best,
            };
            if tighter && score.abs() < MATE_SCORE - 1000 {
                best = score;
            }
        }
        if best >= beta {
            if tt.is_none() {
                state.shared.store(pos.zobrist_key, 0, score_to_tt(best, ply as i32), raw_eval, Bound::Lower, 0);
            }
            return best;
        }
        alpha = alpha.max(best);
    }

    // Out of check only captures and queen promotions are worth looking at.
    let mut moves = [Move::NULL; MAX_MOVES];
    let mut n = 0;
    for &m in list.as_slice() {
        if in_check || m.flag().is_capture() || m.flag() == MoveFlag::PromoQ {
            moves[n] = m;
            n += 1;
        }
    }
    let tt_move = tt.map_or(0, |e| e.best_move);
    let mut picker = MovePicker::new(pos, &moves[..n], tt_move, [Move::NULL; 2], &state.local.history, [None; 2]);

    let futility_base = best + 150;
    let mut best_move = 0u16;
    let mut searched = 0;
    while let Some(m) = picker.next() {
        if !in_check {
            if !see_ge(pos, m, 0) {
                continue;
            }
            if !m.flag().is_promotion() && futility_base <= alpha && !see_ge(pos, m, 1) {
                best = best.max(futility_base);
                continue;
            }
        } else if searched > 0 && best > -MATE_SCORE + 1000 && !m.flag().is_capture() && !see_ge(pos, m, 0) {
            continue;
        }
        searched += 1;

        state.push_rep(pos.zobrist_key);
        pos.make_move(m);
        state.shared.tt.prefetch(pos.zobrist_key);
        let score = -quiescence(pos, state, -beta, -alpha, ply + 1);
        pos.unmake_move(m);
        state.pop_rep();
        if state.local.stopped {
            return 0;
        }

        if score > best {
            best = score;
            if score > alpha {
                alpha = score;
                best_move = m.0 as u16;
                if score >= beta {
                    break;
                }
            }
        }
    }

    let bound = if best >= beta { Bound::Lower } else { Bound::Upper };
    state.shared.store(pos.zobrist_key, 0, score_to_tt(best, ply as i32), raw_eval, bound, best_move);
    best
}
