use super::helpers::{draw_score, score_from_tt, score_to_tt, upcoming_repetition};
use super::ordering::{cont_key, piece_to, prev_moves, quiet_threats, LastMoves, MovePicker, PREV_PLIES};
use super::params::*;
use super::thread_state::SearchState;
use super::tt::Bound;
use super::{static_eval, MAX_PLY};
use crate::eval::MATE_SCORE;
use crate::movegen::{compute_checking_squares, generate_legal_captures, generate_legal_moves, gives_check, is_in_check, see_ge};
use crate::position::*;

/// Resolves captures (and check evasions) so the static eval is only taken in
/// quiet positions.
pub(crate) fn quiescence(pos: &mut Position, state: &mut SearchState, alpha: i32, beta: i32, ply: usize) -> i32 {
    search(pos, state, alpha, beta, ply, S_QSCHECKS.get() != 0)
}

/// `quiet_checks` also tries checking moves that capture nothing, which only
/// the first ply does.
fn search(pos: &mut Position, state: &mut SearchState, mut alpha: i32, beta: i32, ply: usize, quiet_checks: bool) -> i32 {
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
    if S19_QSCYCLE.get() != 0 && alpha < 0 && upcoming_repetition(pos, state) {
        alpha = 0;
        if alpha >= beta {
            return alpha;
        }
    }

    let is_pv = beta - alpha > 1;
    let tt = state.shared.probe(pos.zobrist_key);
    let tt_pv = is_pv || tt.map_or(false, |e| e.pv);
    if let Some(e) = tt {
        let score = score_from_tt(e.score, ply as i32);
        let usable = match e.bound {
            Bound::Exact => true,
            Bound::Lower => score >= beta,
            Bound::Upper => score <= alpha,
        };
        if !is_pv && usable && e.depth >= 0 {
            return score;
        }
    }

    let in_check = is_in_check(pos, pos.side_to_move);
    let mut list = MoveList::new();
    if in_check {
        generate_legal_moves(pos, &mut list);
        if list.count == 0 {
            return -MATE_SCORE + ply as i32;
        }
    } else {
        generate_legal_captures(pos, &mut list);
    }

    let mut best;
    let raw_eval;
    if in_check {
        raw_eval = 0;
        best = -MATE_SCORE + ply as i32;
    } else {
        raw_eval = tt.map_or_else(|| static_eval(pos), |e| e.eval);
        let last_moves = LastMoves::new(&state.local.stack, ply);
        best = state.local.history.corrected_eval(pos, raw_eval, last_moves) + state.local.optimism(pos);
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
            best = blend_fail_high(best, beta);
            if tt.is_none() {
                state.shared.store(pos.zobrist_key, 0, score_to_tt(best, ply as i32), raw_eval, Bound::Lower, 0, tt_pv);
            }
            return best;
        }
        alpha = alpha.max(best);
    }

    // Out of check only captures and queen promotions are worth looking at.
    let moves = list.as_mut_slice();
    let n = moves.len();
    let tt_move = tt.map_or(0, |e| e.best_move);
    let threats = if in_check { quiet_threats(pos) } else { 0 };
    let prev = if in_check && QS_CONT.get() != 0 { prev_moves(&state.local.stack, ply) } else { [None; PREV_PLIES] };
    let mut picker = MovePicker::new(&mut moves[..n], tt_move, [Move::NULL; 2], prev, threats, ply);

    let futility_base = best + QS_FUT.get();
    let move_limit = QS_LMP.get();
    let capture_futility = QS_CAPFUT.get() != 0;
    let check_ctx = if !in_check && (move_limit != 0 || capture_futility) { Some(compute_checking_squares(pos, pos.side_to_move)) } else { None };
    let recapture_sq = if ply >= 1 { state.local.stack[ply - 1].piece_to.map(|pt| pt % 64) } else { None };
    let mut best_move = 0u16;
    let mut refutation = Move::NULL;
    let mut searched = 0;
    let mut quiet_evasions = 0;
    while let Some(m) = picker.next(pos, &state.local.history) {
        if !in_check {
            // a capture that has often worked may lose a little more
            let slack = if QS_SEE_HIST.get() != 0 { state.local.history.capture(pos, m) * QS_SEE_HIST.get() / 1024 } else { 0 };
            if !see_ge(pos, m, -(QS_SEE.get() + slack)) {
                continue;
            }
            if let Some(ctx) = &check_ctx {
                if !m.flag().is_promotion() && !gives_check(pos, m, ctx) {
                    // after the first few captures only recaptures are left
                    if move_limit != 0 && searched >= move_limit && recapture_sq != Some(m.to_sq() as usize) {
                        continue;
                    }
                    if capture_futility {
                        let victim = if m.flag() == MoveFlag::EpCapture { PieceType::Pawn } else { m.captured() };
                        let value = futility_base + piece_value(victim);
                        if value <= alpha {
                            best = best.max(value);
                            continue;
                        }
                    }
                }
            }
            if QS_SEEALPHA.get() != 0 && !m.flag().is_promotion() && alpha > futility_base && !see_ge(pos, m, alpha - futility_base) {
                best = best.max(futility_base.min(alpha));
                continue;
            }
            if !m.flag().is_promotion() && futility_base <= alpha && !see_ge(pos, m, 1) {
                best = best.max(futility_base);
                continue;
            }
        } else if searched > 0 && best > -MATE_SCORE + 1000 && !m.flag().is_capture() {
            // one or two quiet ways out of check tell enough
            // 2: no quiet ones at all once a move is known that doesn't get mated
            if !see_ge(pos, m, 0) || S_EVASIONS.get() == 1 && quiet_evasions > 1 || S_EVASIONS.get() == 2 {
                continue;
            }
            quiet_evasions += 1;
        }
        searched += 1;
        state.shared.tt.prefetch(pos.key_after(m));

        let moved = piece_to(pos, m);
        state.local.stack[ply].piece_to = Some(moved);
        state.local.stack[ply].cont_key = Some(cont_key(moved, m.flag().is_capture(), in_check));
        state.push_rep(pos.zobrist_key);
        pos.make_move(m);
        let score = -search(pos, state, -beta, -alpha, ply + 1, false);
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
                    refutation = m;
                    break;
                }
            }
        }
    }

    if quiet_checks && !in_check && refutation.is_null() {
        let ctx = compute_checking_squares(pos, pos.side_to_move);
        let mut all = MoveList::new();
        generate_legal_moves(pos, &mut all);
        for &m in all.as_slice() {
            if m.flag().is_capture() || m.flag().is_promotion() || !gives_check(pos, m, &ctx) || !see_ge(pos, m, 0) {
                continue;
            }
            let moved = piece_to(pos, m);
            state.local.stack[ply].piece_to = Some(moved);
            state.local.stack[ply].cont_key = Some(cont_key(moved, false, false));
            state.push_rep(pos.zobrist_key);
            pos.make_move(m);
            let score = -search(pos, state, -beta, -alpha, ply + 1, false);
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
    }

    // a capture that refutes even in quiescence is worth trying early
    if QS_HIST.get() != 0 && !refutation.is_null() && refutation.flag().is_capture() {
        state.local.history.update_capture(pos, refutation, QS_HIST.get());
    }

    let bound = if best >= beta {
        best = blend_fail_high(best, beta);
        Bound::Lower
    } else {
        Bound::Upper
    };
    state.shared.store(pos.zobrist_key, 0, score_to_tt(best, ply as i32), raw_eval, bound, best_move, tt_pv);
    best
}

/// Pulls a fail-high score part of the way back to beta: a capture sequence
/// that beats beta by a lot usually does so by less once searched deeper.
fn blend_fail_high(best: i32, beta: i32) -> i32 {
    let w = QS_BLEND.get();
    if w == 0 || best.abs() >= MATE_SCORE - 1000 || beta.abs() >= MATE_SCORE - 1000 {
        return best;
    }
    best + (beta - best) * w / 16
}
