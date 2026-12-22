use super::ordering::History;
use super::tt::SharedSearch;
use super::{NODE_LIMIT, now_ms, GO_TOKEN, HARD_DEADLINE_BITS, HELPER_STOP, MAX_PLY, STOP_FLAG};
use crate::position::{Move, Position};
use std::sync::atomic::Ordering;

pub struct SearchLimits {
    pub max_depth: i32,
    pub deadline_ms: f64, // absolute JS Date.now() timestamp
}

/// Per-ply information the children look back at.
#[derive(Clone, Copy)]
pub struct Frame {
    pub static_eval: i32,
    /// piece * 64 + to-square of the move made from this ply, for
    /// continuation history. None after a null move.
    pub piece_to: Option<usize>,
    pub killers: [Move; 2],
    /// The quiet move made from this ply, NULL for anything else.
    pub last_move: Move,
    /// Reduction the move out of this ply was searched with, in plies.
    pub reduction: i32,
    /// Beta cutoffs seen at this ply.
    pub cutoffs: i32,
    /// Number of the move being searched at this ply.
    pub move_count: i32,
    /// What the continuation histories are keyed by: piece_to, told apart by
    /// whether the move captured and whether it answered a check.
    pub cont_key: Option<usize>,
    /// How far the line has strayed from the first moves, summed over its nodes.
    pub lateral: i32,
    /// Number of first moves in a row that led here.
    pub chain: i32,
    /// The node at this ply is or was on a principal variation.
    pub tt_pv: bool,
    /// Squares the opponent attacks, for the threat-aware quiet history.
    pub threats: u64,
}

pub struct ThreadLocalSearch {
    pub history: History,
    pub stack: [Frame; MAX_PLY + 4],
    pub pv: Vec<[Move; MAX_PLY]>,
    pub pv_len: [usize; MAX_PLY],
    pub rep_stack: Vec<u64>,
    /// Length of `rep_stack` at the root: earlier entries are game history.
    pub rep_root: usize,
    pub root_moves: Vec<Move>,
    /// Best root move of the running iteration, if any move has finished.
    pub root_best: Move,
    pub root_score: i32,
    pub root_depth: i32,
    /// Width of the root's aspiration window.
    pub root_window: i32,
    /// Side to move at the root (0/1), for contempt.
    pub root_stm: usize,
    /// Nodes spent on the current best root move, for time management.
    pub best_effort: u64,
    /// Nodes spent on every root move since the search began.
    pub root_nodes: Vec<(Move, u64)>,
    /// How often another root move took over the lead this iteration.
    pub best_changes: u32,
    pub nodes: u64,
    pub go_token: u32,
    pub stopped: bool,
    pub deadline_ms: f64,
    pub helper: bool,
    /// Null move pruning is off below this ply during its verification search.
    pub nmp_min_ply: usize,
    /// Eval bonus for the side to move at the root, from its recent scores.
    pub optimism: i32,
    /// Final score of the previous search, from the same side's view.
    pub prev_score: i32,
}

impl ThreadLocalSearch {
    pub fn new() -> Self {
        ThreadLocalSearch {
            history: History::new(),
            stack: [Frame { static_eval: 0, piece_to: None, killers: [Move::NULL; 2], last_move: Move::NULL, reduction: 0, cutoffs: 0, move_count: 0, cont_key: None, lateral: 0, chain: 0, tt_pv: false, threats: 0 }; MAX_PLY + 4],
            pv: vec![[Move::NULL; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            rep_stack: Vec::with_capacity(512),
            rep_root: 0,
            root_moves: Vec::new(),
            root_best: Move::NULL,
            root_score: 0,
            root_depth: 0,
            root_window: 1,
            root_stm: 0,
            best_effort: 0,
            root_nodes: Vec::new(),
            best_changes: 0,
            nodes: 0,
            go_token: 0,
            stopped: false,
            deadline_ms: 0.0,
            helper: false,
            nmp_min_ply: 0,
            optimism: 0,
            prev_score: 0,
        }
    }

    /// Forgets what belonged to the last search only.
    pub(crate) fn clear_line(&mut self) {
        self.root_nodes.clear();
        self.history.clear_low_ply();
        self.history.fade();
        for frame in self.stack.iter_mut() {
            frame.killers = [Move::NULL; 2];
            frame.piece_to = None;
            frame.cont_key = None;
        }
    }

    /// Sets a helper thread up for the search the main thread is about to do.
    pub(crate) fn start(&mut self, main: &ThreadLocalSearch) {
        self.go_token = main.go_token;
        self.deadline_ms = main.deadline_ms;
        self.stopped = false;
        self.nodes = 0;
        self.root_moves.clone_from(&main.root_moves);
        self.rep_stack.clone_from(&main.rep_stack);
        self.rep_root = main.rep_root;
        self.clear_line();
    }

    /// The root side's optimism as seen by the side to move in `pos`, larger
    /// with more material on the board.
    pub(crate) fn optimism(&self, pos: &Position) -> i32 {
        if self.optimism == 0 {
            return 0;
        }
        let o = self.optimism * (12 + super::material(pos)) / 216;
        if pos.side_to_move.idx() == self.root_stm { o } else { -o }
    }

    /// Prefix `m` to the child's principal variation.
    pub(crate) fn update_pv(&mut self, ply: usize, m: Move) {
        let child_len = if ply + 1 < MAX_PLY { self.pv_len[ply + 1].min(MAX_PLY - 1) } else { 0 };
        self.pv[ply][0] = m;
        for i in 0..child_len {
            self.pv[ply][i + 1] = self.pv[ply + 1][i];
        }
        self.pv_len[ply] = child_len + 1;
    }
}

pub struct SearchState {
    pub shared: SharedSearch,
    pub local: ThreadLocalSearch,
    /// What the helper threads learned in the last search.
    pub helpers: Vec<ThreadLocalSearch>,
}

impl SearchState {
    pub fn new() -> Self {
        SearchState {
            shared: SharedSearch::new(super::HASH_MB.load(Ordering::Relaxed)),
            local: ThreadLocalSearch::new(),
            helpers: Vec::new(),
        }
    }

    pub fn nodes(&self) -> u64 {
        self.local.nodes
    }

    pub(crate) fn time_up(&mut self) -> bool {
        if self.local.stopped {
            return true;
        }
        // The first iteration always finishes so there is a move to play.
        if self.local.nodes % 1024 != 0 || self.local.root_depth <= 1 {
            return false;
        }
        if self.local.helper {
            self.shared.nodes_aggregate.fetch_add(1024, Ordering::Relaxed);
        }
        if STOP_FLAG.load(Ordering::Relaxed)
            || self.local.go_token != GO_TOKEN.load(Ordering::Relaxed)
            || (self.local.helper && HELPER_STOP.load(Ordering::Relaxed))
            || now_ms() >= f64::from_bits(HARD_DEADLINE_BITS.load(Ordering::Relaxed))
            || (NODE_LIMIT.load(Ordering::Relaxed) > 0 && self.local.nodes >= NODE_LIMIT.load(Ordering::Relaxed))
        {
            self.local.stopped = true;
        }
        self.local.stopped
    }

    pub(crate) fn push_rep(&mut self, key: u64) {
        self.local.rep_stack.push(key);
    }
    pub(crate) fn pop_rep(&mut self) {
        self.local.rep_stack.pop();
    }
    /// A position repeated inside the search tree counts as a draw at once;
    /// one that only occurred in the game needs to have occurred twice.
    pub(crate) fn is_search_repetition(&self, key: u64, halfmove_clock: u16) -> bool {
        let stack = &self.local.rep_stack;
        let len = stack.len();
        let start = len.saturating_sub(halfmove_clock as usize);
        let mut seen = 0;
        // only positions with the same side to move: 2, 4, ... plies back
        let mut i = len;
        while i >= start + 2 {
            i -= 2;
            if stack[i] == key {
                if i >= self.local.rep_root {
                    return true;
                }
                seen += 1;
                if seen >= 2 {
                    return true;
                }
            }
        }
        false
    }
}
