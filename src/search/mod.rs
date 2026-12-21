//! Search module entry point.
//!
//! - `tt`                  - lockless transposition table
//! - `thread_state`        - per-thread search state and SearchLimits
//! - `ordering`            - history tables and move picker
//! - `helpers`             - draw detection, mate-score TT adjustment
//! - `quiescence`          - quiescence search
//! - `negamax`             - the main alpha-beta search
//! - `iterative_deepening` - iterative deepening, aspiration, time use, Lazy SMP

mod helpers;
pub mod params;
pub use helpers::is_insufficient_material;
mod iterative_deepening;
mod negamax;
mod ordering;
mod quiescence;
mod reduction;
mod thread_state;
mod tt;

pub use iterative_deepening::{iterative_deepening, RootResult};
pub use thread_state::{SearchLimits, SearchState, ThreadLocalSearch};
pub use tt::{Bound, SharedSearch, TTEntry, TranspositionTable};

use crate::eval::{evaluate, MATE_SCORE};
use crate::position::Position;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64};

pub static STOP_FLAG: AtomicBool = AtomicBool::new(false);
/// Input has ended, so nothing will stop an endless search any more.
pub static QUIT: AtomicBool = AtomicBool::new(false);
pub static NODE_LIMIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static GO_TOKEN: AtomicU32 = AtomicU32::new(0);
/// f64 bits of the "don't start another iteration after this" time (0 = none).
pub static SOFT_DEADLINE_BITS: AtomicU64 = AtomicU64::new(0);
/// f64 bits of the hard stop time; `ponderhit` moves it while a search runs.
pub static HARD_DEADLINE_BITS: AtomicU64 = AtomicU64::new(0);
/// f64 bits of when the clock started for the soft-deadline check (0 = search start).
pub static CLOCK_START_BITS: AtomicU64 = AtomicU64::new(0);
/// Soft and hard time budgets (ms) held back while pondering.
pub static PONDER_SOFT_MS: AtomicU64 = AtomicU64::new(0);
pub static PONDER_HARD_MS: AtomicU64 = AtomicU64::new(0);

/// The opponent played the move we were pondering on: start the clock now.
pub fn ponderhit() {
    use std::sync::atomic::Ordering::SeqCst;
    let now = now_ms();
    let soft = f64::from_bits(PONDER_SOFT_MS.load(SeqCst));
    let mut hard = f64::from_bits(PONDER_HARD_MS.load(SeqCst));
    // the ponder time already counts as deeper search, so don't stretch far
    if soft > 0.0 {
        hard = hard.min(soft * 1.5);
    }
    CLOCK_START_BITS.store(now.to_bits(), SeqCst);
    if soft > 0.0 {
        SOFT_DEADLINE_BITS.store((now + soft).to_bits(), SeqCst);
    }
    HARD_DEADLINE_BITS.store((now + hard).to_bits(), SeqCst);
}
/// Tells Lazy SMP helper threads that the main thread has finished.
pub(crate) static HELPER_STOP: AtomicBool = AtomicBool::new(false);

/// Transposition table size in MB (UCI option Hash).
#[cfg(target_arch = "wasm32")]
pub static HASH_MB: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(64);
#[cfg(not(target_arch = "wasm32"))]
pub static HASH_MB: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(256);
/// Contempt in centipawns (UCI option Contempt): how much the engine dislikes
/// drawing by repetition or the fifty-move rule.
pub static CONTEMPT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
/// Search threads (UCI option Threads); 0 means one per core.
pub static THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(crate) const MAX_PLY: usize = 128;
pub(crate) const MAX_MATE_PLY: i32 = 1000;
/// Deepest iteration, leaving room for extensions below MAX_PLY.
pub const MAX_DEPTH: i32 = MAX_PLY as i32 - 8;

/// Late move reduction for the `move_count`th move at `depth`.
pub(crate) fn lmr(depth: i32, move_count: i32) -> i32 {
    static TABLE: std::sync::OnceLock<[[u8; 64]; 64]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [[0u8; 64]; 64];
        for d in 1..64 {
            for m in 1..64 {
                t[d][m] = (params::LMR_BASE.get() as f64 / 100.0 + (d as f64).ln() * (m as f64).ln() / (params::LMR_DIV.get() as f64 / 100.0)) as u8;
            }
        }
        t
    });
    table[depth.clamp(0, 63) as usize][move_count.clamp(0, 63) as usize] as i32
}

/// The same reduction in 1/256 plies, without rounding it down to whole ones.
pub(crate) fn lmr_fine(depth: i32, move_count: i32) -> i32 {
    static TABLE: std::sync::OnceLock<[[u16; 64]; 64]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [[0u16; 64]; 64];
        for d in 1..64 {
            for m in 1..64 {
                t[d][m] = ((params::LMR_BASE.get() as f64 / 100.0 + (d as f64).ln() * (m as f64).ln() / (params::LMR_DIV.get() as f64 / 100.0)) * 256.0) as u16;
            }
        }
        t
    });
    table[depth.clamp(0, 63) as usize][move_count.clamp(0, 63) as usize] as i32
}

/// Material on the board in pawns (both sides, 1/3/3/5/9), 78 at the start.
pub(crate) fn material(pos: &Position) -> i32 {
    const VALUES: [i32; 5] = [1, 3, 3, 5, 9];
    let mut total = 0;
    for (pt, value) in VALUES.iter().enumerate() {
        total += value * (pos.pieces[0][pt] | pos.pieces[1][pt]).count_ones() as i32;
    }
    total
}

/// Material lead of the side to move in centipawns.
pub(crate) fn material_balance(pos: &Position) -> i32 {
    const VALUES: [i32; 5] = [100, 320, 330, 500, 950];
    let us = pos.side_to_move.idx();
    let count = |c: usize, pt: usize| pos.pieces[c][pt].count_ones() as i32;
    VALUES.iter().enumerate().map(|(pt, v)| v * (count(us, pt) - count(1 - us, pt))).sum()
}

/// NNUE eval, faded towards a draw as the fifty-move counter runs up.
pub(crate) fn static_eval(pos: &mut Position) -> i32 {
    let mut v = evaluate(pos);
    let mat_w = params::EVAL_MAT.get();
    if mat_w != 0 {
        // The same edge is worth more with many pieces left to convert it
        // with, and less in thin endgames.
        v += v * mat_w * (material(pos) - 48) / 4096;
    }
    let v = v * (200 - pos.halfmove_clock.min(100) as i32) / 200;
    v.clamp(-(MATE_SCORE - 2000), MATE_SCORE - 2000)
}

/// wasm32-unknown-unknown has no OS clock: std::time::SystemTime::now()
/// panics outright there ("time not implemented on this platform"), it
/// doesn't just return a wrong value. js_sys::Date is what actually reaches
/// the browser's clock via JS interop, so we route through that on wasm32
/// and keep the normal std path everywhere else. (Same helper as in
/// uci.rs/book.rs -- kept as a local copy here rather than a shared module
/// to avoid introducing a cross-module dependency for one function.)
pub(crate) fn now_ms() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        js_sys::Date::now()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as f64
    }
}
