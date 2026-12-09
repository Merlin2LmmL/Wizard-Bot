use super::helpers::terminal_score;
use super::thread_state::SearchState;
use super::QUIESCENCE_MAX_PLY;
use crate::eval::{evaluate, MATE_SCORE};
use crate::movegen::{compute_checking_squares, generate_legal_moves, gives_check, is_in_check};
use crate::position::*;

pub(crate) fn quiescence(
    pos: &mut Position,
    state: &mut SearchState,
    mut alpha: i32,
    beta: i32,
    qply: i32,
    allow_checks: bool,
    ply: i32,
) -> i32 {
    state.local.nodes += 1;
    if state.time_up() {
        return evaluate(pos, None);
    }

    let mut list = MoveList::new();
    generate_legal_moves(pos, &mut list);
    let in_check = is_in_check(pos, pos.side_to_move);

    if let Some(s) = terminal_score(pos, state, ply, list.count > 0) {
        return s;
    }

    if in_check {
        if qply <= 0 {
            return evaluate(pos, Some(&list));
        }
        let mut best = -MATE_SCORE;
        for &m in list.as_slice() {
            state.push_rep(pos.zobrist_key);
            pos.make_move(m);
            let score = -quiescence(pos, state, -beta, -alpha, qply - 1, allow_checks, ply + 1);
            pos.unmake_move(m);
            state.pop_rep();
            if score > best {
                best = score;
            }
            if best > alpha {
                alpha = best;
            }
            if alpha >= beta {
                break;
            }
        }
        return best;
    }

    let stand_pat = evaluate(pos, Some(&list));
    if stand_pat >= beta {
        return stand_pat;
    }
    if stand_pat > alpha {
        alpha = stand_pat;
    }
    if qply <= 0 {
        return stand_pat;
    }

    let allow_checks_this_ply = allow_checks && qply > (QUIESCENCE_MAX_PLY - 2);

    // Per-node checking-squares table (see movegen.rs::CheckingSquares),
    // computed once here and reused for every quiet candidate considered
    // below instead of each gives_check() call redoing its own attack scan.
    let check_ctx = compute_checking_squares(pos, pos.side_to_move);

    // Candidate moves: captures always; promotions and (optionally) quiet
    // checks in the last 2 plies of the qsearch window. SEE is computed once
    // per capture and used for both ordering and pruning.
    let mut cands = [(Move::NULL, 0i32); MAX_MOVES];
    let mut n = 0;
    for &m in list.as_slice() {
        let is_cap = m.flag().is_capture();
        if is_cap || m.flag().is_promotion() {
            let see_val = if is_cap && !m.flag().is_promotion() { crate::movegen::see(pos, m) } else { crate::movegen::see(pos, m).max(0) };
            cands[n] = (m, see_val);
            n += 1;
        } else if allow_checks_this_ply && gives_check(pos, m, &check_ctx) {
            cands[n] = (m, 0);
            n += 1;
        }
    }

    let mut best = stand_pat;
    for i in 0..n {
        // Selection sort: best exchange first, without sorting the whole list.
        let mut bi = i;
        for j in (i + 1)..n {
            if cands[j].1 > cands[bi].1 {
                bi = j;
            }
        }
        cands.swap(i, bi);
        let (m, see_val) = cands[i];
        if !m.flag().is_promotion() && m.flag().is_capture() && stand_pat + see_val + 100 <= alpha {
            continue;
        }
        let next_allow_checks = allow_checks_this_ply && m.flag().is_capture();
        state.push_rep(pos.zobrist_key);
        pos.make_move(m);
        let score = -quiescence(pos, state, -beta, -alpha, qply - 1, next_allow_checks, ply + 1);
        pos.unmake_move(m);
        state.pop_rep();
        if score > best {
            best = score;
        }
        if best > alpha {
            alpha = best;
        }
        if alpha >= beta {
            break;
        }
    }
    best
}
