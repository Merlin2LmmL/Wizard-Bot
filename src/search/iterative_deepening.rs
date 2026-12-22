use super::negamax::negamax;
use super::thread_state::{SearchLimits, SearchState, ThreadLocalSearch};
use super::params::*;
use super::{now_ms, CLOCK_START_BITS, GO_TOKEN, MAX_DEPTH, SOFT_DEADLINE_BITS, STOP_FLAG};
use crate::eval::MATE_SCORE;
use crate::movegen::generate_legal_moves;
use crate::position::*;
use std::sync::atomic::Ordering;

#[allow(dead_code)]
pub struct RootResult {
    pub best_move: Move,
    pub score: i32,
}

fn root_moves(pos: &Position) -> Vec<Move> {
    let mut list = MoveList::new();
    generate_legal_moves(pos, &mut list);
    list.as_slice().to_vec()
}

pub fn iterative_deepening<F: FnMut(&str)>(
    pos: &mut Position,
    state: &mut SearchState,
    limits: SearchLimits,
    go_token: u32,
    send: F,
) -> Move {
    let moves = root_moves(pos);
    if moves.is_empty() {
        return Move::NULL;
    }

    let local = &mut state.local;
    local.go_token = go_token;
    local.deadline_ms = limits.deadline_ms;
    local.stopped = false;
    local.nodes = 0;
    local.root_moves = moves;
    // Keys of earlier game positions, for repetition detection.
    local.rep_stack.clear();
    local.rep_stack.extend(pos.undo_stack.iter().map(|u| u.prev_zobrist));
    local.rep_root = local.rep_stack.len();
    local.clear_line();
    state.shared.nodes_aggregate.store(0, Ordering::Relaxed);

    #[cfg(all(feature = "parallel-search", not(target_arch = "wasm32")))]
    {
        use super::HELPER_STOP;
        HELPER_STOP.store(false, Ordering::SeqCst);
        let threads = match super::THREADS.load(Ordering::Relaxed) {
            0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
            n => n,
        };
        let helpers = threads - 1;
        let mut locals = std::mem::take(&mut state.helpers);
        locals.resize_with(helpers, ThreadLocalSearch::new);
        return std::thread::scope(|scope| {
            let mut running = Vec::with_capacity(helpers);
            for (i, mut local) in locals.into_iter().enumerate() {
                local.helper = true;
                local.start(&state.local);
                let mut helper = SearchState { shared: state.shared.clone(), local, helpers: Vec::new() };
                let mut helper_pos = pos.clone();
                let max_depth = limits.max_depth;
                running.push(scope.spawn(move || {
                    deepen(&mut helper_pos, &mut helper, max_depth, i + 1, |_| {});
                    helper.local
                }));
            }
            let best = deepen(pos, state, limits.max_depth, 0, send);
            HELPER_STOP.store(true, Ordering::SeqCst);
            state.helpers = running.into_iter().filter_map(|h| h.join().ok()).collect();
            best
        });
    }

    #[allow(unreachable_code)]
    deepen(pos, state, limits.max_depth, 0, send)
}

/// Helper threads skip some depths so they don't all search the same thing
/// (the pattern Stockfish uses): which depths a thread leaves out is
/// decided by its index.
const SKIP_SIZE: [i32; 20] = [1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4];
const SKIP_PHASE: [i32; 20] = [0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7];

fn deepen<F: FnMut(&str)>(pos: &mut Position, state: &mut SearchState, max_depth: i32, thread_idx: usize, mut send: F) -> Move {
    let start = now_ms();
    state.local.root_stm = pos.side_to_move.idx();
    let mut best_move = state.local.root_moves[0];
    if state.local.deadline_ms < start {
        return best_move;
    }

    let mut score: i32 = 0;
    let mut stable = 0;
    // root best-move changes, halved every iteration
    let mut changes = 0.0;
    // running average of the iteration scores, seeded with the last search
    let mut average = state.local.prev_score;
    for depth in 1..=max_depth.min(MAX_DEPTH) {
        if depth > 1 && (STOP_FLAG.load(Ordering::Relaxed) || state.local.go_token != GO_TOKEN.load(Ordering::Relaxed)) {
            break;
        }
        if thread_idx > 0 {
            let i = (thread_idx - 1) % 20;
            if ((depth + SKIP_PHASE[i]) / SKIP_SIZE[i]) % 2 != 0 {
                continue;
            }
        }
        state.local.root_depth = depth;
        state.local.best_changes = 0;
        let nodes_before = state.local.nodes;
        let optimism = OPTIMISM.get();
        if optimism != 0 {
            let avg = average.clamp(-2000, 2000);
            state.local.optimism = optimism * avg / (avg.abs() + 200);
        }

        let mut delta = super::params::ASP_DELTA.get();
        // a search that has settled can start with a narrower window
        if stable >= 3 {
            delta -= delta * ASP_STABLE.get() / 100;
        }
        // centre on the running average rather than on the last score alone
        let centre = if ASP_AVG.get() != 0 && score.abs() < 2000 { (score + average) / 2 } else { score };
        let (mut alpha, mut beta) = if depth >= 5 {
            ((centre - delta).max(-MATE_SCORE), (centre + delta).min(MATE_SCORE))
        } else {
            (-MATE_SCORE, MATE_SCORE)
        };
        // each fail high is re-searched a little shallower, a fail low resets that
        let mut fail_high_red = 0;
        let result = loop {
            state.local.root_best = Move::NULL;
            state.local.root_window = beta - alpha;
            let result = negamax(pos, state, (depth - fail_high_red).max(1), alpha, beta, 0, false, Move::NULL);
            if state.local.stopped {
                break result;
            }
            if result <= alpha {
                beta = if ASP_KEEP.get() != 0 { alpha } else { (alpha + beta) / 2 };
                alpha = (result - delta).max(-MATE_SCORE);
                fail_high_red = 0;
            } else if result >= beta {
                if ASP_KEEP.get() != 0 {
                    alpha = alpha.max(beta - delta);
                }
                beta = (result + delta).min(MATE_SCORE);
                best_move = state.local.root_best;
                if result.abs() < MATE_SCORE - 1000 {
                    fail_high_red = (fail_high_red + 1).min(super::params::ASP_FH_RED.get());
                }
            } else {
                break result;
            }
            delta += delta / 2;
        };

        let previous_best = best_move;
        // An interrupted iteration still counts if some move beat alpha: the
        // previous best is searched first, so anything found is at least as good.
        if !state.local.root_best.is_null() {
            best_move = state.local.root_best;
        }
        if state.local.stopped {
            break;
        }
        let score_drop = score - result;
        score = result;
        average = (average + score) / 2;
        stable = if best_move == previous_best { stable + 1 } else { 0 };
        changes = changes / 2.0 + state.local.best_changes as f64;

        let elapsed = (now_ms() - start).max(1.0);
        let nodes = state.local.nodes + state.shared.nodes_aggregate.load(Ordering::Relaxed);
        let score_str = if score.abs() >= MATE_SCORE - 1000 {
            format!("mate {}", (MATE_SCORE - score.abs() + 1) / 2 * score.signum())
        } else {
            format!("cp {}", score)
        };
        let pv: Vec<String> = state.local.pv[0][..state.local.pv_len[0]].iter().map(|m| m.to_uci()).collect();
        send(&format!(
            "info depth {} score {} nodes {} nps {} time {} pv {}",
            depth,
            score_str,
            nodes,
            (nodes as f64 * 1000.0 / elapsed) as u64,
            elapsed as u64,
            pv.join(" ")
        ));

        // Spend less when the best move is settled, more when it keeps
        // changing or the score is falling.
        // a ponderhit moves both the soft deadline and the clock start
        let soft = f64::from_bits(SOFT_DEADLINE_BITS.load(Ordering::Relaxed));
        let clock_start = f64::from_bits(CLOCK_START_BITS.load(Ordering::Relaxed)).max(start);
        if soft > 0.0 && !state.local.helper && depth >= 5 {
            let effort = if TM_EFFORT.get() != 0 {
                let best = state.local.root_nodes.iter().find(|(m, _)| *m == best_move).map_or(0, |(_, n)| *n);
                best as f64 / state.local.nodes.max(1) as f64
            } else {
                state.local.best_effort as f64 / (state.local.nodes - nodes_before).max(1) as f64
            };
            let stability = 1.4 - 0.1 * stable.min(7) as f64;
            let trend = TM_TREND.get();
            let falling = if trend != 0 {
                // weigh the drop since our last move twice the drop since the
                // last iteration; a rising score saves time
                let since_last_move = (state.local.prev_score - score).clamp(-300, 300);
                let drop = 2 * since_last_move + score_drop.clamp(-300, 300);
                (1.0 + (drop * trend) as f64 / 3000.0).clamp(0.75, 1.5)
            } else if score_drop > 25 {
                1.3
            } else {
                1.0
            };
            let pct = |p: &super::params::Param| p.get() as f64 / 100.0;
            let node_scale = (pct(&TM_NODE_BASE) - effort * pct(&TM_NODE_MUL)).clamp(pct(&TM_NODE_MIN), pct(&TM_NODE_MAX));
            // the lead swapping between root moves inside an iteration
            let instability = 1.0 + (changes * TM_BMC.get() as f64 / 100.0).min(1.0);
            // balanced positions are where extra thought pays off, clearly
            // decided ones can be played faster
            let even = if TM_EVEN.get() != 0 {
                let closeness = 1.0 - (score.abs() as f64 / 150.0).min(2.0);
                1.0 + closeness * TM_EVEN.get() as f64 / 100.0 * 0.5
            } else {
                1.0
            };
            let mut scale = stability * falling * node_scale * instability * even.clamp(0.7, 1.4);
            if TM_FIT.get() != 0 {
                // Fitted to 8000 positions so that the moves played give away as
                // little winning chance as possible for the same average time:
                // move quickly once the best move has settled, and spend what
                // that saves where it hasn't.
                let stability = (0.65 - 0.1 * stable.min(7) as f64).max(0.1);
                let since_last_move = (state.local.prev_score - score).clamp(-300, 300);
                let falling = (1.0 + 0.0058 * (score_drop.clamp(-300, 300) + 2 * since_last_move) as f64).clamp(0.49, 1.32);
                let node_scale = (1.78 - effort).clamp(0.6, 1.1);
                let even = (1.0 + 0.64 * (1.0 - (score.abs() as f64 / 150.0).min(2.0))).clamp(0.7, 1.4);
                scale = stability * falling * node_scale * even;
            }
            if now_ms() - clock_start >= (soft - clock_start) * scale {
                break;
            }
        }
    }
    state.local.prev_score = score;
    best_move
}
