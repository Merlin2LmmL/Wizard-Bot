//! Finding the best move.

pub mod clock;
mod history;
pub mod params;
mod picker;
mod table;
mod worker;

use crate::bitboard::*;
use crate::eval::MATE_SCORE;
use crate::position::*;
pub use clock::{now_ms, Budget, TimeControl, DEFAULT_OVERHEAD};
use history::{Corrections, History};
use params::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;
use table::Table;
pub use worker::is_quiet;
use worker::{Harvest, Shared, Worker, MATE_BOUND};

pub const MAX_PLY: usize = 240;
pub const MAX_DEPTH: i32 = 200;
/// Units of the network that make up a pawn.
pub const PAWN: i32 = 328;

/// What another thread can tell a running search. Searches are numbered, so
/// that nothing meant for one of them reaches the next.
#[derive(Default)]
pub struct Signals {
    /// Searches up to this number are to stop.
    pub stop: AtomicU64,
    /// The opponent has played the move that this search ponders on.
    pub ponderhit: AtomicU64,
    /// Searches up to this number have ended.
    pub ended: AtomicU64,
    /// Nothing will be said any more.
    pub quit: AtomicBool,
}

#[derive(Clone, Debug)]
pub struct Limits {
    pub depth: i32,
    pub nodes: Option<u64>,
    pub time: TimeControl,
    /// Look at these moves only, unless there are none.
    pub moves: Vec<Move>,
    /// Think on the opponent's time until `ponderhit`.
    pub ponder: bool,
    /// When the clock started, by `now_ms`.
    pub start: f64,
    /// Which search this is for the `Signals`.
    pub number: u64,
}

impl Limits {
    pub fn depth(depth: i32) -> Self {
        Limits { depth, nodes: None, time: TimeControl::None, moves: Vec::new(), ponder: false, start: now_ms(), number: u64::MAX }
    }

    pub fn nodes(nodes: u64) -> Self {
        Limits { nodes: Some(nodes), ..Limits::depth(MAX_DEPTH) }
    }

    pub fn time(milliseconds: f64) -> Self {
        Limits { time: TimeControl::PerMove(milliseconds), ..Limits::depth(MAX_DEPTH) }
    }
}

pub struct Outcome {
    /// `Move::NULL` if there is no legal move.
    pub best: Move,
    /// The reply we expect.
    pub reply: Option<Move>,
    /// For the side to move, in the network's units.
    pub score: i32,
    pub depth: i32,
    pub nodes: u64,
}

pub struct Search {
    hash: usize,
    table: Table,
    /// Threads to search with; 0 means one for every core.
    pub threads: usize,
    /// How much worse than equal a draw is for us, in centipawns.
    pub contempt: i32,
    /// Milliseconds lost on every move, see `Budget`.
    pub overhead: f64,
    /// Whether the opponent's thinking time is ours, too.
    pub ponder: bool,
    workers: Vec<Worker>,
}

/// As much as the main thread usually has; the default is a quarter of it.
const HELPER_STACK: usize = 8 << 20;

fn new_workers(count: usize) -> Vec<Worker> {
    let (moves, errors) = (Arc::new(History::new()), Arc::new(Corrections::new()));
    let worker = |i| {
        let moves = if i == 0 || SHARE_MOVES() != 0 { moves.clone() } else { Arc::new(History::new()) };
        let errors = if i == 0 || SHARE_CORR() != 0 { errors.clone() } else { Arc::new(Corrections::new()) };
        Worker::new(moves, errors)
    };
    (0..count).map(worker).collect()
}

impl Search {
    pub fn new(hash: usize, threads: usize) -> Self {
        Search { hash, table: Table::new(hash), threads, contempt: 0, overhead: DEFAULT_OVERHEAD, ponder: false, workers: Vec::new() }
    }

    /// Forgets everything about earlier positions.
    pub fn new_game(&mut self) {
        self.set_hash(self.hash);
        self.workers.clear();
    }

    /// Replaces the hash table by an empty one of this many megabytes.
    pub fn set_hash(&mut self, megabytes: usize) {
        // free the old one first
        self.table = Table::new(0);
        self.table = Table::new(megabytes);
        self.hash = megabytes;
    }

    fn thread_count(&self) -> usize {
        if cfg!(not(feature = "parallel-search")) || cfg!(target_arch = "wasm32") {
            return 1;
        }
        match self.threads {
            0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
            n => n,
        }
    }

    /// From now on keeps the quiet positions that are searched to this depth.
    pub fn harvest(&mut self, depth: i32) {
        self.warm_up();
        self.workers[0].harvest = Some(Harvest { depth, found: Default::default() });
    }

    /// Records of the positions kept so far.
    pub fn harvested(&mut self) -> Vec<[u8; crate::datagen::RECORD_BYTES]> {
        self.workers[0].harvest.as_mut().map_or(Vec::new(), |h| h.found.drain().map(|(_, record)| record).collect())
    }

    /// Gets the memory of the threads, which would cost the first move time.
    pub fn warm_up(&mut self) {
        let threads = self.thread_count();
        if self.workers.len() != threads {
            self.workers = new_workers(threads);
        }
    }

    pub fn run(&mut self, pos: &Position, limits: &Limits, signals: &Signals, mut send: impl FnMut(&str)) -> Outcome {
        self.table.next_search();
        self.warm_up();
        let contempt = self.contempt * PAWN / 100;
        for worker in &mut self.workers {
            worker.prepare(pos, &limits.moves, contempt);
        }
        let shared = Shared {
            table: &self.table,
            signals,
            limits,
            budget: Budget::new(limits.time, pos.ply(), self.ponder, self.overhead),
            stop: AtomicBool::new(false),
            nodes: AtomicU64::new(0),
            threads: self.workers.len(),
            begun: (0..=MAX_DEPTH).map(|_| AtomicUsize::new(0)).collect(),
        };
        let (main, helpers) = self.workers.split_first_mut().unwrap();
        if helpers.is_empty() {
            main.run(&shared, Some(&mut send));
        } else {
            std::thread::scope(|scope| {
                for helper in helpers {
                    // where the system allows no more threads, fewer have to do
                    let _ = std::thread::Builder::new().stack_size(HELPER_STACK).spawn_scoped(scope, || helper.run(&shared, None));
                }
                main.run(&shared, Some(&mut send));
                shared.stop.store(true, Relaxed);
            });
        }

        let nodes = shared.nodes.load(Relaxed);
        let Some(judge) = elect(&self.workers) else {
            return Outcome { best: Move::NULL, reply: None, score: 0, depth: 0, nodes };
        };
        send(&judge.report(&shared));
        let best = &judge.root_moves[0];
        Outcome { best: best.mv, reply: best.line.get(1).copied(), score: best.score, depth: judge.depth, nodes }
    }
}

/// The thread whose move is played: the deepest of those for the move with the
/// most votes. A vote counts for more from greater depth and with a better
/// score. None if there is no legal move.
fn elect(workers: &[Worker]) -> Option<&Worker> {
    let score = |w: &Worker| w.root_moves[0].score;
    // the main thread last, it wins ties
    let voters: Vec<&Worker> = workers.iter().rev().filter(|w| w.depth > 0).collect();
    let best = *voters.iter().max_by_key(|w| score(w))?;
    if score(best) >= MATE_BOUND {
        return Some(best);
    }
    let lowest = voters.iter().map(|w| score(w)).min()?;
    let weight = |w: &Worker| (score(w) - lowest + PAWN / 8) as i64 * w.depth as i64;
    let votes = |mv: Move| voters.iter().filter(|w| w.root_moves[0].mv == mv).map(|w| weight(w)).sum::<i64>();
    voters.iter().max_by_key(|w| (votes(w.root_moves[0].mv), w.depth, score(w))).copied()
}

/// A score the way UCI wants it.
pub fn score_text(score: i32) -> String {
    if score.abs() < MATE_BOUND {
        return format!("cp {}", score * 100 / PAWN);
    }
    let plies = MATE_SCORE - score.abs();
    format!("mate {}", if score > 0 { (plies + 1) / 2 } else { -(plies / 2) })
}

/// Whether neither side can ever mate: bare kings, a single minor piece, or
/// only bishops on squares of one color.
pub fn is_insufficient_material(pos: &Position) -> bool {
    let both = |p: PieceType| pos.pieces[0][p as usize] | pos.pieces[1][p as usize];
    if both(PieceType::Pawn) | both(PieceType::Rook) | both(PieceType::Queen) != 0 {
        return false;
    }
    let (knights, bishops) = (both(PieceType::Knight), both(PieceType::Bishop));
    if popcount(knights | bishops) <= 1 {
        return true;
    }
    const DARK: Bitboard = 0xAA55_AA55_AA55_AA55;
    knights == 0 && (bishops & DARK == 0 || bishops & !DARK == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Threads that finished this depth with this move and score.
    fn elected(results: &[(i32, &str, i32)]) -> String {
        let mut workers = new_workers(results.len());
        for (worker, &(depth, mv, score)) in workers.iter_mut().zip(results) {
            worker.prepare(&Position::startpos(), &[], 0);
            worker.depth = depth;
            let i = worker.root_moves.iter().position(|m| m.mv.to_uci() == mv).unwrap();
            worker.root_moves.swap(0, i);
            worker.root_moves[0].score = score;
        }
        elect(&workers).map_or(String::new(), |w| format!("{} {}", w.root_moves[0].mv.to_uci(), w.depth))
    }

    #[test]
    fn threads_vote_for_the_move() {
        assert_eq!(elected(&[(20, "e2e4", 50)]), "e2e4 20");
        assert_eq!(elected(&[(20, "e2e4", 50), (20, "d2d4", 50)]), "e2e4 20", "the main thread wins ties");
        assert_eq!(elected(&[(20, "e2e4", 50), (20, "d2d4", 50), (21, "d2d4", 48)]), "d2d4 21");
        assert_eq!(elected(&[(20, "e2e4", 50), (20, "e2e4", 50), (21, "d2d4", 50)]), "e2e4 20");
        assert_eq!(elected(&[(20, "e2e4", 50), (20, "d2d4", 250)]), "d2d4 20");
        assert_eq!(elected(&[(0, "e2e4", 900), (1, "d2d4", 0)]), "d2d4 1", "nothing finished, no vote");
        assert_eq!(elected(&[(0, "e2e4", 0)]), "");
    }

    #[test]
    fn a_mate_needs_no_majority() {
        let mate = |plies: i32| MATE_SCORE - plies;
        assert_eq!(elected(&[(30, "e2e4", 900), (30, "e2e4", 900), (9, "d2d4", mate(9))]), "d2d4 9");
        assert_eq!(elected(&[(12, "e2e4", mate(9)), (12, "e2e4", mate(9)), (11, "d2d4", mate(5))]), "d2d4 11");
        // mated either way, but not as soon
        assert_eq!(elected(&[(12, "e2e4", -mate(4)), (12, "d2d4", -mate(12))]), "d2d4 12");
    }
}
