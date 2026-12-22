use super::helpers::{draw_score, score_from_tt, score_to_tt, upcoming_repetition};
use super::ordering::{cont_key, piece_to, piece_under_threat, prev_moves, quiet_threats, LastMoves, MovePicker, LOW_PLIES, PREV_PLIES};
use super::quiescence::quiescence;
use super::reduction::{reduction, Features};
use super::thread_state::SearchState;
use super::tt::Bound;
use super::params::*;
use super::{lmr, lmr_fine, material_balance, static_eval, MAX_PLY};
use crate::eval::MATE_SCORE;
use crate::movegen::{compute_checking_squares, generate_legal_captures, generate_legal_moves, gives_check, is_in_check, see_ge};
use crate::position::*;

const MATE_BOUND: i32 = MATE_SCORE - 1000;
/// Static eval of a node in check.
const NO_EVAL: i32 = i32::MIN;

/// Is `m` one more step of a piece that only goes back and forth?
fn shuffling(pos: &Position, state: &SearchState, m: Move, ply: usize) -> bool {
    if m.flag().is_capture() || pos.halfmove_clock < 10 || ply < 20 {
        return false;
    }
    let (two, four) = (state.local.stack[ply - 2], state.local.stack[ply - 4]);
    let to = |f: &super::thread_state::Frame| f.piece_to.map_or(64, |p| (p % 64) as u8);
    m.from_sq() == to(&two) && !two.last_move.is_null() && two.last_move.from_sq() == to(&four)
}

fn history_bonus(depth: i32) -> i32 {
    (HIST_BONUS_MUL.get() * depth - HIST_BONUS_SUB.get()).min(HIST_BONUS_MAX.get())
}

/// Whether the entry behind the TT move points to the same side of beta.
fn tt_move_agrees(pos: &mut Position, state: &mut SearchState, tt_move: u16, fails_high: bool, beta: i32, ply: usize) -> bool {
    let mut list = MoveList::new();
    generate_legal_moves(pos, &mut list);
    let Some(&m) = list.as_slice().iter().find(|m| m.0 as u16 == tt_move) else {
        return true;
    };
    pos.make_move(m);
    let next = state.shared.probe(pos.zobrist_key);
    pos.unmake_move(m);
    next.map_or(true, |n| (-score_from_tt(n.score, ply as i32 + 1) >= beta) == fails_high)
}

/// Fail-soft principal variation search. `excluded` is the move to skip when
/// testing whether the TT move is singular, otherwise `Move::NULL`.
pub(crate) fn negamax(
    pos: &mut Position,
    state: &mut SearchState,
    mut depth: i32,
    mut alpha: i32,
    mut beta: i32,
    ply: usize,
    cut_node: bool,
    excluded: Move,
) -> i32 {
    let root = ply == 0;
    let is_pv = beta - alpha > 1;

    if depth <= 0 {
        return quiescence(pos, state, alpha, beta, ply);
    }

    state.local.nodes += 1;
    state.local.pv_len[ply] = 0;
    if state.time_up() {
        return 0;
    }

    if !root {
        if let Some(s) = draw_score(pos, state) {
            return s;
        }
        if ply >= MAX_PLY - 2 {
            return static_eval(pos);
        }
        if S_CYCLE.get() != 0 && alpha < 0 && upcoming_repetition(pos, state) {
            alpha = 0;
            if alpha >= beta {
                return alpha;
            }
        }
        // Mate distance pruning
        alpha = alpha.max(-MATE_SCORE + ply as i32);
        beta = beta.min(MATE_SCORE - ply as i32 - 1);
        if alpha >= beta {
            return alpha;
        }
    }

    let singular_search = !excluded.is_null();
    let tt = if singular_search { None } else { state.shared.probe(pos.zobrist_key) };
    let tt_move = tt.map_or(0, |e| e.best_move);
    let tt_score = tt.map_or(0, |e| score_from_tt(e.score, ply as i32));
    let tt_capture = tt_move != 0 && Move(tt_move as u32).flag().is_capture();
    if let Some(e) = tt {
        let usable = match e.bound {
            Bound::Exact => true,
            Bound::Lower => tt_score >= beta,
            Bound::Upper => tt_score <= alpha,
        };
        // a lower bound has to come from one ply deeper than an upper bound
        let deep_enough = if TT_CUT_DEPTH.get() != 0 { e.depth > depth - (tt_score < beta) as i32 } else { e.depth >= depth };
        // near the leaves only trust the bound the node type expects
        let node_fits = match TT_CUT_NODE.get() {
            0 => true,
            d => depth > d || match e.bound {
                Bound::Lower => cut_node,
                Bound::Upper => !cut_node,
                Bound::Exact => true,
            },
        };
        let mut cut = !is_pv && deep_enough && node_fits && usable && pos.halfmove_clock < 90;
        // deep down, only believe it if the position after the TT move agrees
        if cut && S19_TTVERIFY.get() != 0 && depth >= 7 && tt_move != 0 && tt_score.abs() < MATE_BOUND {
            cut = tt_move_agrees(pos, state, tt_move, tt_score >= beta, beta, ply);
        }
        // nothing but the wrong kind of bound stood in the way: fade the entry
        if S19_TTPEN.get() != 0 && !is_pv && !usable && depth > 5 && e.depth > depth - (tt_score <= beta) as i32 && e.bound != Bound::Exact {
            state.shared.tt.penalize(pos.zobrist_key);
        }
        if cut {
            // the quiet move before this one can't have been much good if it
            // was tried early and runs into a known refutation
            if S19_TTPRIOR.get() != 0 && tt_score >= beta && ply >= 1 {
                let before = state.local.stack[ply - 1];
                if !before.last_move.is_null() && before.move_count < 5 {
                    let prev = prev_moves(&state.local.stack, ply - 1);
                    if let Some(pt) = before.piece_to {
                        state.local.history.update_continuation(prev, pt, -S19_TTPRIOR.get());
                    }
                }
            }
            // a quiet move that was good enough to cut here earns history
            if TT_HIST.get() != 0 && tt_move != 0 && tt_score >= beta {
                let mv = Move(tt_move as u32);
                if !mv.flag().is_capture() && !mv.flag().is_promotion() {
                    let prev = prev_moves(&state.local.stack, ply);
                    state.local.history.update_quiet(pos, mv, prev, quiet_threats(pos), history_bonus(depth) * TT_HIST.get() / 16);
                }
            }
            if TT_BLEND.get() != 0 && tt_score > beta && tt_score.abs() < MATE_BOUND && beta.abs() < MATE_BOUND {
                return (tt_score * depth + beta) / (depth + 1);
            }
            return tt_score;
        }
    }

    // In a singular search the caller's node data (stack, TT) is reused.
    let singular_info = if singular_search { state.shared.probe(pos.zobrist_key) } else { None };
    // a singular search keeps the flag of the node it was started from
    let mut tt_pv = if singular_search { state.local.stack[ply].tt_pv } else { is_pv || tt.map_or(false, |e| e.pv) };
    let in_check = is_in_check(pos, pos.side_to_move);
    let raw_eval = if in_check {
        0
    } else {
        tt.or(singular_info).map_or_else(|| static_eval(pos), |e| e.eval)
    };
    if S_SAVE_EVAL.get() != 0 && !in_check && tt.is_none() && !singular_search {
        // depth -1: only the eval is worth anything, the bound never cuts
        state.shared.store(pos.zobrist_key, -1, -MATE_SCORE, raw_eval, Bound::Upper, 0, is_pv);
    }
    let last_moves = LastMoves::new(&state.local.stack, ply);
    // `correction` is what the correction history added to the raw eval
    let (eval, correction) = if in_check {
        (NO_EVAL, 0)
    } else {
        let corrected = state.local.history.corrected_eval(pos, raw_eval, last_moves);
        (corrected + state.local.optimism(pos), corrected - raw_eval)
    };
    state.local.stack[ply].static_eval = if in_check && S19_CHECKEVAL.get() != 0 && ply >= 2 {
        state.local.stack[ply - 2].static_eval
    } else {
        eval
    };
    state.local.stack[ply].tt_pv = tt_pv;
    let threats = quiet_threats(pos);
    state.local.stack[ply].threats = threats;
    // Our eval at the last node with the same side to move that wasn't in
    // check: two plies back, or four if that one was.
    let earlier_eval = if in_check {
        None
    } else if ply >= 2 && state.local.stack[ply - 2].static_eval != NO_EVAL {
        Some(state.local.stack[ply - 2].static_eval)
    } else if IMPR_PLY4.get() != 0 && ply >= 4 && state.local.stack[ply - 4].static_eval != NO_EVAL {
        Some(state.local.stack[ply - 4].static_eval)
    } else {
        None
    };
    let improving = earlier_eval.map_or(false, |e| eval > e);
    // the opponent's last move left them worse off by their own eval
    let opp_worsening = !in_check && ply >= 1 && state.local.stack[ply - 1].static_eval != NO_EVAL && eval + state.local.stack[ply - 1].static_eval > 0;
    state.local.stack[ply + 1].killers = [Move::NULL; 2];
    state.local.stack[ply + 2].cutoffs = 0;
    state.local.stack[ply].reduction = 0;
    // How far the eval is from plain material: play that rests on compensation
    // is judged less reliably, so it gets wider pruning margins.
    let unclear = if UNC_W.get() != 0 && !in_check { (raw_eval - material_balance(pos)).abs().min(400) * UNC_W.get() / 64 } else { 0 };
    // Hindsight: judge the parent's reduction by what we see now.
    if X_HIND.get() != 0 && !root && !in_check && !singular_search && state.local.stack[ply - 1].static_eval != NO_EVAL {
        let delta = eval + state.local.stack[ply - 1].static_eval;
        let parent_r = state.local.stack[ply - 1].reduction;
        if parent_r >= HIND_UP.get() && delta < 0 {
            depth += 1;
        } else if depth >= 2 && parent_r >= HIND_MIN.get() && delta > HIND_DOWN.get() {
            depth -= 1;
        }
    }
    // If our eval is far from what the opponent expected after their quiet
    // move, that move was better or worse than it looked.
    if !in_check && !singular_search && ply >= 1 {
        let before = state.local.stack[ply - 1];
        if !before.last_move.is_null() && before.static_eval != NO_EVAL {
            let bonus = (-EVALHIST_MUL.get() * (before.static_eval + eval) / 4).clamp(-EVALHIST_MAX.get(), EVALHIST_MAX.get());
            state.local.history.update_main(pos.side_to_move.opponent().idx(), before.last_move, before.threats, bonus);
        }
    }

    // a quiet move that made the eval swing earns or loses history for it
    if S19_EVALDIFF.get() != 0 && !in_check && !singular_search && ply >= 1 && (EVALDIFF_NEW.get() == 0 || tt.map_or(true, |e| e.depth < 0)) {
        let before = state.local.stack[ply - 1];
        if !before.last_move.is_null() && before.static_eval != NO_EVAL {
            let diff = (-(before.static_eval + eval)).clamp(-91, 93) + 29;
            state.local.history.update_main(pos.side_to_move.opponent().idx(), before.last_move, before.threats, diff * S19_EVALDIFF.get() / 2);
        }
    }

    if !is_pv && !in_check && !singular_search {
        // The TT score is a better estimate than the static eval when its
        // bound points the right way.
        let mut estimate = eval;
        if let Some(e) = tt {
            let tighter = match e.bound {
                Bound::Exact => true,
                Bound::Lower => tt_score > eval,
                Bound::Upper => tt_score < eval,
            };
            if tighter && tt_score.abs() < MATE_BOUND {
                estimate = tt_score;
            }
        }

        // Reverse futility pruning, Stockfish 19's margin
        if S19_RFP.get() != 0
            && depth < 19
            && !tt_pv
            && (tt_move == 0 || tt_capture)
            && beta.abs() < MATE_BOUND
            && estimate >= beta
            && estimate < MATE_BOUND
        {
            let mult = (22 + 2 * depth).min(41) - 10 * tt.is_none() as i32;
            let margin = mult * depth - (2789 * improving as i32 + 335 * opp_worsening as i32) * mult / 1024
                + correction.abs() * CORR_PRUNE.get() / 32;
            if estimate - margin >= beta {
                return (661 * beta + 363 * estimate) / 1024;
            }
        }

        // Reverse futility pruning. How often a lead over beta slips away hardly
        // depends on the depth, so the margin grows only slowly with it.
        if RFP_FLAT.get() != 0
            && depth <= S_RFP_DEPTH.get()
            && beta.abs() < MATE_BOUND
            && estimate < MATE_BOUND
            && !tt_pv
        {
            let margin = RFPF_BASE.get() + RFPF_MUL.get() * depth - RFPF_IMPR.get() * improving as i32
                + RFPF_ALL.get() * !cut_node as i32
                + correction.abs() * CORR_PRUNE.get() / 32;
            let lead = estimate - beta - margin;
            if lead >= 0 && (lead >= RFPF_THREAT.get() || !piece_under_threat(pos, pos.side_to_move)) {
                return (estimate + beta) / 2;
            }
        }

        // Reverse futility pruning
        if S19_RFP.get() == 0
            && RFP_FLAT.get() == 0
            && depth <= S_RFP_DEPTH.get()
            && beta.abs() < MATE_BOUND
            && !(tt_pv && TTPV_RFP.get() != 0)
            && estimate - RFP_MARGIN.get() * (depth - improving as i32) - correction.abs() * CORR_PRUNE.get() / 32 - unclear + RFP_WORSEN.get() * opp_worsening as i32 >= beta
            && (THREAT_RFP.get() == 0
                || estimate - RFP_MARGIN.get() * (depth - improving as i32) - THREAT_RFP.get() >= beta
                || !piece_under_threat(pos, pos.side_to_move))
        {
            return (estimate + beta) / 2;
        }

        // A piece of theirs that hangs is usually worth more than the eval knows
        if THEIR_HANG.get() != 0
            && depth <= S_RFP_DEPTH.get()
            && beta.abs() < MATE_BOUND
            && !tt_pv
            && estimate + THEIR_HANG.get() - RFP_MARGIN.get() * (depth - improving as i32) - correction.abs() * CORR_PRUNE.get() / 32 >= beta
            && estimate >= beta
            && piece_under_threat(pos, pos.side_to_move.opponent())
        {
            return (estimate + beta) / 2;
        }

        // Razoring
        if S19_RAZOR.get() != 0 && estimate < alpha - RAZOR_MARGIN.get() * depth * depth {
            return quiescence(pos, state, alpha, beta, ply);
        }
        if S19_RAZOR.get() == 0 && depth <= 3 && estimate + RAZOR_MARGIN.get() * depth < alpha {
            let score = quiescence(pos, state, alpha, alpha + 1, ply);
            if score <= alpha {
                return score;
            }
        }

        // A TT capture that wins a piece will most likely cut by itself, so a
        // null move search here would only cost nodes.
        let tt_wins_piece = NMP_TT_CAP.get() != 0
            && tt_capture
            && tt.map_or(false, |e| e.bound == Bound::Lower)
            && pos.piece_at(Move(tt_move as u32).to_sq()).map_or(false, |(_, p)| piece_value(p) >= piece_value(PieceType::Knight));

        // Null move pruning
        let sf19 = S19_NMP.get() != 0;
        let wanted = if sf19 {
            cut_node && eval >= beta - 6 * depth - 23 * improving as i32 + 175
        } else {
            depth >= 3
                && (cut_node || NMP_CUT.get() == 0)
                && estimate >= beta
                && eval >= beta - NMP_MARGIN_MUL.get() * depth + NMP_MARGIN_BASE.get()
        };
        if wanted
            && (THREAT_NMP.get() == 0 || eval >= beta + THREAT_NMP.get() || !piece_under_threat(pos, pos.side_to_move))
            && !tt_wins_piece
            && beta > -MATE_BOUND
            && ply > 0
            && ply >= state.local.nmp_min_ply
            && state.local.stack[ply - 1].piece_to.is_some()
            && pos.non_pawn_king_material(pos.side_to_move)
        {
            let r = if sf19 {
                7 + depth / 3 + ((eval - beta) / 123).max(0)
            } else {
                NMP_BASE.get() + depth / NMP_DEPTH_DIV.get() + ((estimate - beta) / NMP_EVAL_DIV.get()).min(3)
            };
            state.local.stack[ply].piece_to = None;
            state.local.stack[ply].cont_key = None;
            state.local.stack[ply + 1].lateral = state.local.stack[ply].lateral;
            state.local.stack[ply + 1].chain = 0;
            state.local.stack[ply].last_move = Move::NULL;
            state.push_rep(pos.zobrist_key);
            let halfmove = pos.halfmove_clock;
            let prev_ep = pos.make_null_move();
            // repetitions can't span a null move
            pos.halfmove_clock = 0;
            let score = -negamax(pos, state, depth - r, -beta, -beta + 1, ply + 1, !cut_node, Move::NULL);
            pos.halfmove_clock = halfmove;
            pos.unmake_null_move(prev_ep);
            state.pop_rep();
            if state.local.stopped {
                return 0;
            }
            if score >= beta {
                if score >= MATE_BOUND {
                    return beta;
                }
                if X_NMPV.get() == 0 || depth < NMPV_DEPTH.get() || state.local.nmp_min_ply != 0 {
                    return score;
                }
                // Deep cutoffs get verified by a search with null moves switched off.
                state.local.nmp_min_ply = ply + 3 * (depth - r).max(0) as usize / 4;
                let verified = negamax(pos, state, depth - r, beta - 1, beta, ply, false, Move::NULL);
                state.local.nmp_min_ply = 0;
                if state.local.stopped {
                    return 0;
                }
                if verified >= beta {
                    return score;
                }
            } else if NMP_FAIL_RED.get() != 0 && score >= beta - NMP_FAIL_RED.get() && depth >= 2 {
                // It only just failed low, so a real move will probably hold
                // beta: search the rest of the node a ply shallower.
                depth -= 1;
            }
        }
    }

    // standing at or above beta counts as improving for what follows
    let improving = improving || (IMPR_BETA.get() != 0 && !in_check && eval >= beta);

    // ProbCut: if a good capture beats beta by a margin even at reduced
    // depth, the full search would almost certainly fail high too.
    let probcut_beta = beta + PROBCUT_MARGIN.get() - PROBCUT_IMPR.get() * improving as i32;
    if PROBCUT_ON.get() != 0
        && !is_pv
        && !in_check
        && !singular_search
        && depth >= S_PROBCUT_DEPTH.get()
        && beta.abs() < MATE_BOUND
        && !tt.map_or(false, |e| e.depth >= if S19_PROBCUT.get() != 0 { 0 } else { depth - 3 } && tt_score < probcut_beta)
    {
        let mut noisy = MoveList::new();
        generate_legal_captures(pos, &mut noisy);
        let mut order = [Move::NULL; 64];
        let mut order_len = 0;
        if PROBCUT_SORT.get() != 0 {
            let mut picker = MovePicker::new(noisy.as_mut_slice(), 0, [Move::NULL; 2], [None; PREV_PLIES], threats, ply);
            while let Some(m) = picker.next(pos, &state.local.history) {
                if order_len < order.len() {
                    order[order_len] = m;
                    order_len += 1;
                }
            }
        } else {
            for &m in noisy.as_slice().iter().take(order.len()) {
                order[order_len] = m;
                order_len += 1;
            }
        }
        let probcut_depth = if S19_PROBCUT.get() != 0 { depth - if improving { 5 } else { 3 } } else { depth - 4 };
        for &m in &order[..order_len] {
            if !see_ge(pos, m, probcut_beta - eval) {
                continue;
            }
            let moved = piece_to(pos, m);
            state.local.stack[ply].piece_to = Some(moved);
            state.local.stack[ply].cont_key = Some(cont_key(moved, true, false));
            state.local.stack[ply + 1].lateral = state.local.stack[ply].lateral;
            state.local.stack[ply + 1].chain = 0;
            state.local.stack[ply].last_move = Move::NULL;
            state.push_rep(pos.zobrist_key);
            pos.make_move(m);
            let mut score = -quiescence(pos, state, -probcut_beta, -probcut_beta + 1, ply + 1);
            if score >= probcut_beta && probcut_depth > 0 {
                score = -negamax(pos, state, probcut_depth, -probcut_beta, -probcut_beta + 1, ply + 1, !cut_node, Move::NULL);
            }
            pos.unmake_move(m);
            state.pop_rep();
            if state.local.stopped {
                return 0;
            }
            if score >= probcut_beta {
                state.shared.store(pos.zobrist_key, probcut_depth + 1, score_to_tt(score, ply as i32), raw_eval, Bound::Lower, m.0 as u16, tt_pv);
                return score - (probcut_beta - beta);
            }
        }
    }

    // Internal iterative reduction
    // Stockfish 19: one ply off PV and cut nodes that have no move to try first
    if S_IIR.get() == 2 && (is_pv || cut_node) && depth >= 6 && tt_move == 0 && !singular_search {
        depth -= 1;
    }
    if S_IIR.get() == 1 {
        if tt_move == 0 && !singular_search {
            if is_pv && !root {
                depth -= 2;
            }
            if cut_node && depth >= 8 {
                depth -= 2;
            }
            if depth <= 0 {
                return quiescence(pos, state, alpha, beta, ply);
            }
        }
    } else if depth >= 4 && tt_move == 0 && !singular_search && (is_pv || cut_node) {
        depth -= 1;
    }

    // A TT lower bound from nearly full depth that clears beta by a wide
    // margin is trusted without searching the moves.
    let small_probcut = SMALL_PROBCUT.get();
    if small_probcut != 0
        && !is_pv
        && beta.abs() < MATE_BOUND
        && tt_score.abs() < MATE_BOUND
        && tt.map_or(false, |e| e.bound == Bound::Lower && e.depth >= depth - 4 && tt_score >= beta + small_probcut)
    {
        return beta + small_probcut;
    }

    let mut list = MoveList::new();
    generate_legal_moves(pos, &mut list);
    if list.count == 0 {
        return if in_check { -MATE_SCORE + ply as i32 } else { 0 };
    }

    let mut prev = prev_moves(&state.local.stack, ply);
    if in_check && CHECK_CONT.get() != 0 {
        prev[2..].fill(None);
    }
    let killers = state.local.stack[ply].killers;
    // with few moves to choose from each one deserves a closer look
    let few_moves = (30 - list.count as i32).max(0) * LMR_FEW.get();
    let mut picker = MovePicker::new(list.as_mut_slice(), tt_move, killers, prev, threats, ply);
    let check_ctx = compute_checking_squares(pos, pos.side_to_move);

    let orig_alpha = alpha;
    let mut best = -MATE_SCORE + ply as i32;
    let mut best_move = Move::NULL;
    let mut move_count: i32 = 0;
    let mut quiets = [Move::NULL; 64];
    let mut n_quiets = 0;
    let mut captures = [Move::NULL; 32];
    let mut n_captures = 0;
    let mut skip_quiets = false;

    while let Some(m) = picker.next(pos, &state.local.history) {
        if m == excluded {
            continue;
        }
        if root && !state.local.root_moves.contains(&m) {
            continue;
        }
        let is_capture = m.flag().is_capture();
        let is_quiet = !is_capture && !m.flag().is_promotion();
        let checks = gives_check(pos, m, &check_ctx);
        if skip_quiets && is_quiet && !checks {
            continue;
        }
        let history = if is_quiet { state.local.history.quiet(pos, m, prev, threats) } else { state.local.history.capture(pos, m) };

        // Shallow pruning, once we have at least one non-losing line
        if !root && best > -MATE_BOUND && pos.non_pawn_king_material(pos.side_to_move) {
            let lmr_depth = (depth - lmr(depth, move_count + 1)).max(0);
            // a quiet move can only lose material if something attacks the square
            // it goes to, or might once it has left its own
            let exposed = threats & (1 << m.from_sq() | 1 << m.to_sq()) != 0 || THREAT_HIST.get() == 0;
            if is_quiet && !checks {
                // Late move pruning
                let mut limit = (LMP_BASE.get() + depth * depth) / (2 - improving as i32);
                if LMP_EVAL.get() != 0 && !in_check {
                    // late moves succeed mostly where the eval is near alpha or above
                    limit = limit * (100 + (eval - alpha).clamp(-1000, 1000) * LMP_EVAL.get() / 100).clamp(50, 250) / 100;
                }
                if LMP_HIST.get() != 0 {
                    limit += (history / LMP_HIST.get()).clamp(-limit / 2, limit);
                }
                if move_count >= limit.max(1) {
                    skip_quiets = true;
                    continue;
                }
                // like the margin for reverse futility, this one hardly needs the depth
                if FUT_FLAT.get() != 0 && !in_check && depth <= 12 && eval + FUTF_BASE.get() + FUTF_MUL.get() * depth <= alpha {
                    skip_quiets = true;
                    continue;
                }
                // Stockfish 19 judges each quiet on its own, with a depth that
                // already knows the move's history
                if S19_FUT.get() != 0 {
                    if history < -HIST_PRUNE.get() * depth {
                        continue;
                    }
                    let d = lmr_depth + history / (LMR_HIST_DIV.get() / 3);
                    let futility = eval + FUT_BASE.get() + FUT_MUL.get() * d + 75 * (eval > alpha) as i32 + correction.abs() * CORR_PRUNE.get() / 32;
                    if !in_check && d < 12 && futility <= alpha {
                        best = best.max(futility.min(MATE_BOUND - 1));
                        continue;
                    }
                    let d = d.max(0);
                    if !see_ge(pos, m, -SEE_QUIET.get() * d * d) {
                        continue;
                    }
                } else {
                    // Futility pruning
                    // an eval the correction history had to move a lot is less trustworthy
                    let mut futility = eval + unclear + FUT_BASE.get() + FUT_MUL.get() * lmr_depth + correction.abs() * CORR_PRUNE.get() / 32;
                    if FUT_HIST.get() != 0 && !in_check {
                        futility += history / FUT_HIST.get();
                    }
                    if !in_check && lmr_depth <= 8 && futility <= alpha {
                        // what the pruned moves could have reached at best
                        if FUT_BEST.get() != 0 && futility > best {
                            best = futility;
                        }
                        skip_quiets = true;
                        continue;
                    }
                    // History pruning
                    if lmr_depth <= 4 && history < -HIST_PRUNE.get() * depth {
                        continue;
                    }
                    if lmr_depth <= 8 && exposed && !see_ge(pos, m, -SEE_QUIET.get() * lmr_depth * lmr_depth) {
                        continue;
                    }
                }
            } else {
                // Futility pruning for captures: even winning the victim for
                // free doesn't reach alpha
                if CAP_FUT.get() != 0 && is_capture && !checks && !in_check && lmr_depth < 8 {
                    let victim = if m.flag() == MoveFlag::EpCapture { PieceType::Pawn } else { m.captured() };
                    if eval + CAP_FUT.get() + CAP_FUT_MUL.get() * lmr_depth + piece_value(victim) + history / 8 <= alpha {
                        continue;
                    }
                }
                let mut see_margin = SEE_CAPTURE.get() * depth;
                if SEE_CAP_HIST.get() != 0 && is_capture {
                    see_margin = (see_margin + history / SEE_CAP_HIST.get()).max(0);
                }
                if (depth <= 8 || S_CAPSEE.get() != 0) && !see_ge(pos, m, -see_margin) {
                    continue;
                }
                // Losing captures that can't lift the eval to alpha
                if X_BNFP.get() != 0
                    && depth <= 10
                    && !in_check
                    && !checks
                    && !m.flag().is_promotion()
                    && eval + BNFP_BASE.get() + BNFP_MUL.get() * depth + history / 64 <= alpha
                    && !see_ge(pos, m, 0)
                {
                    continue;
                }
            }
        }

        // Extensions
        let mut extension = 0;
        if !root && (ply as i32) < 2 * state.local.root_depth {
            if !singular_search
                && !(SHUFFLE.get() != 0 && shuffling(pos, state, m, ply))
                && depth >= if X_SING.get() != 0 { SING_MIN_DEPTH.get() } else { 7 }
                && m.0 as u16 == tt_move
                && tt.map_or(false, |e| e.depth >= depth - 3 && e.bound != Bound::Upper)
                && tt_score.abs() < MATE_BOUND
            {
                let mut singular_beta = tt_score - SING_MARGIN.get() * depth / 10;
                // a former PV node searched with a null window gets a wider margin
                if tt_pv && !is_pv {
                    singular_beta -= SING_TTPV.get() * depth / 10;
                }
                let score = negamax(pos, state, (depth - 1) / 2, singular_beta - 1, singular_beta, ply, cut_node, m);
                if state.local.stopped {
                    return 0;
                }
                if score < singular_beta {
                    extension = 1;
                    // the other moves get the extra ply too
                    if S19_SINGDEEP.get() != 0 {
                        depth += 1;
                    }
                    if is_pv && SING_PV.get() != 0 && score < singular_beta - SING_PV.get() {
                        extension = 2;
                    }
                    if !is_pv && score < singular_beta - SING_DOUBLE.get() {
                        extension = 2;
                        if X_SING.get() != 0 && score < singular_beta - SING_TRIPLE.get() {
                            extension = 3;
                        }
                    }
                } else if X_SING.get() != 0 {
                    if score >= beta {
                        // Other moves beat beta too: cut without searching them all.
                        return (score * SING_MC_W.get() + beta * (10 - SING_MC_W.get())) / 10;
                    } else if tt_score >= beta {
                        extension = -SING_NEG_TT.get() - (S_NEG2.get() != 0 && !is_pv) as i32;
                    } else if S_NEG2.get() != 0 && (tt_score <= score || tt_score <= alpha) {
                        extension = -1;
                    } else if cut_node {
                        extension = -SING_NEG_CUT.get();
                    }
                } else if singular_beta >= beta {
                    return singular_beta;
                } else if tt_score >= beta {
                    extension = -1;
                }
                // the verification search used this ply's PV slot
                state.local.pv_len[ply] = 0;
            } else if checks && CHECK_EXT.get() != 0 && see_ge(pos, m, 0) {
                extension = 1;
            } else if checks && S_CHECK_DEPTH.get() != 0 && depth > S_CHECK_DEPTH.get() {
                extension = 1;
            } else if X_LDSE.get() != 0
                && move_count == 0
                && depth <= LDSE_DEPTH.get()
                && !in_check
                && cut_node
                && !singular_search
                && eval <= alpha - LDSE_MARGIN.get()
            {
                extension = 1;
            }
        }

        move_count += 1;
        state.local.stack[ply].move_count = move_count;
        let mut new_depth = depth - 1 + extension;
        let nodes_before = state.local.nodes;

        let reducible = depth >= S_LMR_MIN.get() && move_count > 1 + root as i32;
        // reduction by the fitted model, which has to look before the move is made
        let modelled = if LM.get() != 0 && reducible && depth >= 3 {
            let f = Features {
                depth,
                move_count,
                is_quiet,
                history,
                eval_minus_alpha: if in_check { 0 } else { eval - alpha },
                correction: correction.abs(),
                parent_move_count: if root { 0 } else { state.local.stack[ply - 1].move_count },
                is_pv,
                cut_node,
                tt_pv,
                checks,
                killer: m == killers[0] || m == killers[1],
                from_attacked: threats >> m.from_sq() & 1 != 0,
                to_attacked: threats >> m.to_sq() & 1 != 0,
                piece: m.piece() as usize,
                tt_fails_low: tt.map_or(false, |e| e.depth >= 0 && tt_score <= alpha),
                wins_exchange: see_ge(pos, m, 0),
            };
            Some(reduction(&f))
        } else {
            None
        };
        state.shared.tt.prefetch(pos.key_after(m));
        let moved = piece_to(pos, m);
        state.local.stack[ply].piece_to = Some(moved);
        state.local.stack[ply].cont_key = Some(cont_key(moved, is_capture, in_check));
        let (lateral, chain) = (state.local.stack[ply].lateral, state.local.stack[ply].chain);
        state.local.stack[ply + 1].lateral = lateral + (move_count - 1).min(8);
        state.local.stack[ply + 1].chain = if move_count == 1 { chain + 1 } else { 0 };
        state.local.stack[ply].last_move = if is_quiet { m } else { Move::NULL };
        state.push_rep(pos.zobrist_key);
        pos.make_move(m);

        let mut score = 0;
        let mut full_window = is_pv && move_count == 1;
        if !full_window {
            // Late move reductions
            let mut r = 0;
            if let Some(fine) = modelled.filter(|_| LM_MIX.get() == 256) {
                r = ((fine + 128) >> 8).clamp(0, (new_depth - 1).max(0));
            } else if reducible {
                r = lmr(depth, move_count);
                // what is left of the base reduction after whole plies, in 1/256
                let mut part = 128;
                if LMR_FINE.get() != 0 {
                    let base = lmr_fine(depth, move_count) / if is_quiet { 1 } else { 2 } - history * 256 / LMR_HIST_DIV.get();
                    r = base >> 8;
                    part = (base & 255) + LMR_FINE_OFF.get();
                } else if is_quiet {
                    r -= history / LMR_HIST_DIV.get();
                } else {
                    r = r / 2 - history / LMR_HIST_DIV.get();
                }
                if is_quiet {
                    r += !improving as i32;
                    r += tt_capture as i32 * TT_CAPTURE_R.get();
                    if m == killers[0] || m == killers[1] {
                        r -= 1;
                    }
                }
                if cut_node {
                    r += 1;
                }
                if is_pv {
                    r -= 1;
                }
                if in_check || checks && LMR_CHECK.get() != 0 {
                    r -= 1;
                }
                if X_LMR.get() != 0 {
                    // finer terms in 1/256 plies, added to the base reduction
                    let mut f = -few_moves;
                    // the further the line has strayed from the main one the less it matters
                    f += LATERAL.get() * (lateral.min(30) - 10) / 10;
                    f -= CHAIN.get() * chain.min(6) / 2;
                    if let Some(e) = tt.filter(|e| e.depth >= 0) {
                        if tt_score <= alpha {
                            f += LMR_TT_LE_ALPHA.get();
                        }
                        if e.depth < depth {
                            f += LMR_TT_SHALLOW.get();
                        }
                    }
                    if state.local.stack[ply + 1].cutoffs > 2 {
                        f += LMR_CUTOFFS.get();
                    }
                    if let Some(e) = earlier_eval {
                        f -= ((eval - e) * LMR_IMPR.get() / 128).clamp(-60, 290);
                    }
                    if !in_check {
                        f -= (correction.abs() * LMR_CORR.get()).min(400);
                    }
                    if !is_pv && ply >= 1 && state.local.stack[ply - 1].reduction > r + 2 {
                        f += LMR_PARENT.get();
                    }
                    // nodes that were on the PV before deserve a closer look
                    if tt_pv {
                        f -= TTPV_LMR.get();
                    }
                    // a cut node without a TT move is probably not worth much
                    if cut_node && tt_move == 0 {
                        f += LMR_CUT_NOTT.get();
                    }
                    if !is_quiet {
                        f -= piece_value(m.captured()) * CAP_LMR.get() / 1000;
                    }
                    if is_pv && LMR_WINDOW.get() != 0 {
                        f -= LMR_WINDOW.get() * (beta - alpha).min(state.local.root_window) / state.local.root_window.max(1);
                    }
                    if tt_pv && TTPV_MORE.get() != 0 {
                        f -= TTPV_MORE.get() * ((tt_score > alpha && tt.is_some()) as i32 + tt.map_or(false, |e| e.depth >= depth) as i32) / 2;
                    }
                    if is_quiet && !in_check {
                        f += LMR_ALPHA_EVAL.get() * (alpha - eval).clamp(-64, 96) / 16;
                    }
                    // expected all-nodes are reduced proportionally more
                    if !is_pv && !cut_node {
                        f += r * 256 * LMR_ALL.get() / (256 * depth + 286);
                    }
                    if cut_node {
                        f += S_CUT_R.get();
                    }
                    let mut fine = r * 256 + f + part;
                    // let the fitted model have its say next to the rules
                    if let Some(m) = modelled {
                        fine += (m + 128 - fine) * LM_MIX.get() / 256;
                    }
                    r = (fine >> 8).max(-S19_LMREXT.get());
                }
                if S_LMR.get() != 0 {
                    // the parent is far down its list, so this node was unlikely
                    if ply >= 1 && state.local.stack[ply - 1].move_count > 8 {
                        r -= 1;
                    }
                    r += cut_node as i32;
                    r += (tt_capture && is_quiet) as i32;
                }
                // good enough moves may also be searched deeper than the first one
                let floor = if move_count > 3 { 0 } else { -S19_LMREXT.get() };
                r = r.clamp(floor, (new_depth - 1).max(0));
            }
            state.local.stack[ply].reduction = r;
            // the first move of a cut node without a TT move is a guess
            if FIRST_RED.get() != 0 && move_count == 1 && !is_pv && cut_node && tt_move == 0 && new_depth > 2 && is_quiet && history < FIRST_RED.get() * 10 {
                new_depth -= 1;
            }
            let child_cut = match CUT_FIX.get() {
                0 => true,
                1 => !cut_node,
                _ => reducible || !cut_node,
            };
            score = -negamax(pos, state, new_depth - r, -alpha - 1, -alpha, ply + 1, child_cut, Move::NULL);
            state.local.stack[ply].reduction = 0;
            if r > 0 && score > alpha {
                // a surprisingly good reduced result earns a deeper re-search
                let mut re_depth = new_depth;
                if DEEPER_ON.get() != 0 {
                    if score > best + DEEPER_BASE.get() + 2 * new_depth {
                        re_depth += 1;
                    } else if score < best + new_depth {
                        re_depth -= 1;
                    }
                }
                // unless that is no deeper than what was just searched
                if RE_SKIP.get() == 0 || re_depth > new_depth - r {
                    score = -negamax(pos, state, re_depth, -alpha - 1, -alpha, ply + 1, !cut_node, Move::NULL);
                }
                if is_quiet && POST_LMR_HIST.get() != 0 {
                    state.local.history.update_continuation(prev, moved, POST_LMR_HIST.get());
                }
            }
            full_window = is_pv && score > alpha && (root || score < beta);
        }
        if full_window {
            // don't drop the TT move straight into quiescence
            if S19_PVTT.get() != 0 && m.0 as u16 == tt_move && tt.map_or(false, |e| e.depth > 1) {
                new_depth = new_depth.max(1);
            }
            score = -negamax(pos, state, new_depth, -beta, -alpha, ply + 1, false, Move::NULL);
        }

        pos.unmake_move(m);
        state.pop_rep();
        if state.local.stopped {
            return 0;
        }

        if root {
            let spent = state.local.nodes - nodes_before;
            match state.local.root_nodes.iter_mut().find(|(r, _)| *r == m) {
                Some((_, n)) => *n += spent,
                None => state.local.root_nodes.push((m, spent)),
            }
        }
        if root && (move_count == 1 || score > alpha) {
            state.local.best_effort = state.local.nodes - nodes_before;
        }

        // now and then let an equal move take over, so ties don't always go
        // to whatever happened to be searched first
        let tie = TIE.get() != 0 && score == best && ply as i32 + 2 >= state.local.root_depth && state.local.nodes & 14 == 0 && score.abs() < MATE_BOUND;
        if score > best || tie {
            best = score;
            if score + tie as i32 > alpha {
                best_move = m;
                alpha = score;
                if is_pv {
                    state.local.update_pv(ply, m);
                }
                if ALPHA_RED.get() > 0 && score < beta && depth > 2 && depth < 14 && score.abs() < MATE_BOUND {
                    depth -= ALPHA_RED.get();
                }
                if root {
                    if move_count > 1 {
                        state.local.best_changes += 1;
                    }
                    state.local.root_best = m;
                    state.local.root_score = score;
                }
                if score >= beta {
                    state.local.stack[ply].cutoffs += (CUT_EXT.get() == 0 || is_pv || extension < 2) as i32;
                    break;
                }
            }
        }

        if m != best_move {
            if is_quiet && n_quiets < quiets.len() {
                quiets[n_quiets] = m;
                n_quiets += 1;
            } else if is_capture && n_captures < captures.len() {
                captures[n_captures] = m;
                n_captures += 1;
            }
        }
    }

    if move_count == 0 {
        // only the excluded move was legal
        return alpha;
    }

    if best >= beta {
        let stats = S_STATS.get() != 0;
        let level = depth + (stats && best > beta + 45) as i32;
        let bonus = history_bonus(level) + if best_move.0 as u16 == tt_move { BEST_TT.get() } else { 0 };
        // quiet moves may learn at a pace of their own
        let (quiet_bonus, quiet_malus) = if Q_BONUS_MUL.get() != 0 {
            let b = (Q_BONUS_MUL.get() * level - HIST_BONUS_SUB.get()).min(Q_BONUS_MAX.get());
            (b, b * MALUS.get() / 100)
        } else {
            (0, 0)
        };
        let malus = ((HIST_BONUS_MUL.get() * level - HIST_BONUS_SUB.get()) * MALUS.get() / 100).min(HIST_BONUS_MAX.get() * MALUS_CAP.get() / 100);
        if stats && ply >= 1 && !singular_search {
            let before = state.local.stack[ply - 1];
            if !before.last_move.is_null() && (before.move_count <= 2 || before.last_move == before.killers[0]) {
                state.local.history.update_main(pos.side_to_move.opponent().idx(), before.last_move, before.threats, -history_bonus(depth + 1) * PRIOR_MAL.get() / 100);
                if let Some(pt) = before.piece_to.filter(|_| PRIOR_MALUS.get() != 0) {
                    let prev = prev_moves(&state.local.stack, ply - 1);
                    state.local.history.update_continuation(prev, pt, -history_bonus(depth + 1) * PRIOR_MALUS.get() / 16);
                }
            }
        }
        if !best_move.flag().is_capture() && !best_move.flag().is_promotion() {
            let frame = &mut state.local.stack[ply];
            if frame.killers[0] != best_move {
                frame.killers[1] = frame.killers[0];
                frame.killers[0] = best_move;
            }
            state.local.history.set_counter(prev[0], best_move);
            let (bonus, malus) = if quiet_bonus != 0 { (quiet_bonus, quiet_malus) } else { (bonus, malus) };
            // refuting after many tries says more than doing so at once
            let bonus = bonus + bonus * (n_quiets + n_captures) as i32 * BONUS_N.get() / 1024;
            state.local.history.update_quiet(pos, best_move, prev, threats, bonus);
            let mut fading = malus;
            for &q in &quiets[..n_quiets] {
                state.local.history.update_quiet(pos, q, prev, threats, -fading);
                fading -= fading * MALUS_DECAY.get() / 256;
            }
            if LOW_PLY_W.get() != 0 && ply < LOW_PLIES {
                state.local.history.update_low_ply(ply, best_move, bonus);
                for &q in &quiets[..n_quiets] {
                    state.local.history.update_low_ply(ply, q, -malus);
                }
            }
        } else if best_move.flag().is_capture() {
            state.local.history.update_capture(pos, best_move, bonus);
        }
        for &c in &captures[..n_captures] {
            state.local.history.update_capture(pos, c, -malus);
        }
    }

    // the best move of a PV node is worth remembering even without a cutoff
    if PV_HIST.get() != 0 && is_pv && best > orig_alpha && best < beta && !best_move.is_null() && !best_move.flag().is_capture() && !best_move.flag().is_promotion() {
        state.local.history.update_quiet(pos, best_move, prev, threats, history_bonus(depth) * PV_HIST.get() / 16);
    }

    // A node that failed low says the opponent's previous quiet move was good.
    if X_PRIOR.get() != 0 && best <= orig_alpha && ply >= 1 && !singular_search && (cut_node || is_pv || S_PRIOR_ALL.get() != 0) {
        let before = state.local.stack[ply - 1];
        if !before.last_move.is_null() {
            let mut w = PRIOR_W.get();
            if !in_check && best <= eval - PRIOR_DELTA.get() {
                w += w / 2;
            }
            let bonus = history_bonus(depth) * w / 16;
            state.local.history.update_main(pos.side_to_move.opponent().idx(), before.last_move, before.threats, bonus);
            if let Some(pt) = before.piece_to.filter(|_| PRIOR_CONT.get() != 0) {
                let prev = prev_moves(&state.local.stack, ply - 1);
                state.local.history.update_continuation(prev, pt, history_bonus(depth) * PRIOR_CONT.get() / 16);
            }
        }
    }

    // the same for a capture that led to a fail low
    if PRIOR_CAPT.get() != 0 && best <= orig_alpha && ply >= 1 && !singular_search {
        if let Some(u) = pos.undo_stack.last().filter(|u| u.captured != PieceType::None) {
            if let Some(pt) = state.local.stack[ply - 1].piece_to {
                state.local.history.update_capture_at(pt, u.captured, PRIOR_CAPT.get());
            }
        }
    }

    if FH_BLEND.get() != 0 && best >= beta && best.abs() < MATE_BOUND && beta.abs() < MATE_BOUND {
        best = (best * depth + beta) / (depth + 1);
    }

    if !singular_search {
        let bound = if best >= beta {
            Bound::Lower
        } else if best > orig_alpha {
            Bound::Exact
        } else {
            Bound::Upper
        };
        let quiet_best = best_move.is_null() || !best_move.flag().is_capture();
        if !in_check
            && quiet_best
            && best.abs() < MATE_BOUND
            && !(bound == Bound::Lower && best <= eval)
            && !(bound == Bound::Upper && best >= eval)
        {
            state.local.history.update_correction(pos, best - eval, depth, last_moves);
        }
        // A fail-low reached from a PV-ish parent stays marked, so a later
        // visit doesn't reduce it like an ordinary node.
        if bound == Bound::Upper && move_count > 2 && ply >= 1 && state.local.stack[ply - 1].tt_pv {
            tt_pv = true;
        }
        let stored_move = if best_move.is_null() { 0 } else { best_move.0 as u16 };
        state.shared.store(pos.zobrist_key, depth, score_to_tt(best, ply as i32), raw_eval, bound, stored_move, tt_pv);
    }

    best
}
