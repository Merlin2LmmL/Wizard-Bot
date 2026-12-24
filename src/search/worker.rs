//! One thread's search: iterative deepening, the tree, the captures at its end.

use super::clock::{now_ms, Pace};
use super::history::*;
use super::params::*;
use super::picker::{is_noisy, Picker};
use super::table::{Bound, Entry, Table, NO_EVAL};
use super::*;
use crate::eval::{Doubt, MATE_SCORE, USUAL};
use crate::memory::Stack;
use crate::movegen::*;

const INFINITE: i32 = MATE_SCORE + 1;
/// Scores beyond this are mates.
pub const MATE_BOUND: i32 = MATE_SCORE - MAX_PLY as i32;
/// Largest static evaluation.
const EVAL_BOUND: i32 = MATE_BOUND - 1;
const POLL_INTERVAL: u64 = 1024;

#[derive(Clone, Copy)]
struct Ply {
    /// The move made here, and what the histories know it by.
    mv: Move,
    trace: Trace,
    in_check: bool,
    /// Static evaluation for the side to move, NO_EVAL in check.
    eval: i32,
    /// Move to leave out, when finding out how much depends on it.
    excluded: Move,
    /// What rounding took off the reductions on the way here, in 1/1024.
    rest: i32,
    /// How many nodes at this ply failed high since the grandparent was entered.
    cutoffs: i32,
    /// Plies the move made here was reduced by.
    reduced: i32,
    /// Its number in the order of moves.
    count: i32,
    /// How late the moves on the way here came altogether.
    late: i32,
    /// Whether the position was on an expected line.
    on_line: bool,
    doubt: Doubt,
    /// How often on this line a doubtful end was searched further.
    looked: u8,
}

/// Not worked out yet.
const NO_REDUCTION: i32 = i32::MIN;
const BLANK: Ply = Ply { mv: Move::NULL, trace: NO_TRACE, in_check: false, eval: NO_EVAL, excluded: Move::NULL, rest: 0, cutoffs: 0, reduced: 0, count: 0, late: 0, on_line: false, doubt: USUAL, looked: 0 };

/// What a search found out about the positions inside its tree: the last word on
/// each. As results they have 2 for unknown, 3 if the score is at least that and
/// 4 if it is at most that.
pub struct Harvest {
    pub depth: i32,
    pub found: std::collections::HashMap<u64, [u8; crate::datagen::RECORD_BYTES]>,
}

/// Nothing hangs on either side: the network is only asked about positions
/// where the captures have been played out.
pub fn is_quiet(pos: &Position) -> bool {
    let mut captures = MoveList::new();
    generate_legal_captures(pos, &mut captures);
    attacked_pieces(pos) == 0 && !captures.as_slice().iter().any(|&m| see_ge(pos, m, 50))
}

/// `value` for a position where the network is more or less sure than usual;
/// `share` says in percent how far it follows that.
#[inline(always)]
fn stretched(value: i32, doubt: Doubt, share: i32) -> i32 {
    const FACTORS: [i32; 8] = [35, 50, 71, 100, 141, 200, 283, 400];
    if share == 0 {
        return value;
    }
    // a negative share turns it around: less in doubt
    let doubt = if share < 0 { (2 * USUAL).saturating_sub(doubt) } else { doubt };
    value + value * (FACTORS[doubt as usize] - 100) / 100 * share.abs() / 100
}

/// The expected continuation from some ply on.
#[derive(Clone)]
struct Line {
    moves: [Move; MAX_PLY + 1],
    len: usize,
}

#[derive(Clone)]
pub struct RootMove {
    pub mv: Move,
    pub score: i32,
    pub line: Vec<Move>,
    nodes: u64,
}

/// What the threads of one search have in common.
pub struct Shared<'a> {
    pub table: &'a Table,
    pub signals: &'a Signals,
    pub limits: &'a Limits,
    pub budget: Option<Budget>,
    pub stop: AtomicBool,
    pub nodes: AtomicU64,
    pub threads: usize,
    /// How many threads have begun each depth.
    pub begun: Vec<AtomicUsize>,
}

impl Shared<'_> {
    fn pondering(&self) -> bool {
        self.limits.ponder && self.signals.ponderhit.load(Relaxed) < self.limits.number
    }

    /// Whether nobody is left who could end this search.
    fn abandoned(&self) -> bool {
        let endless = self.budget.is_none() && self.limits.nodes.is_none() && self.limits.depth == MAX_DEPTH;
        self.signals.quit.load(Relaxed) && (endless || self.pondering())
    }

    fn crowded(&self, depth: i32) -> bool {
        SPREAD() != 0 && 2 * self.begun[depth as usize].load(Relaxed) >= self.threads
    }
}

pub struct Worker {
    pos: Position,
    plies: Vec<Ply>,
    /// What the moves on the current path were chosen from.
    contexts: Vec<Context>,
    lines: Vec<Line>,
    /// Possibly shared with the other threads.
    history: Arc<History>,
    corrections: Arc<Corrections>,
    /// Plies to reduce by depth and move number, in 1/1024.
    reductions: Vec<[i32; 64]>,
    pub root_moves: Vec<RootMove>,
    /// Last iteration that was finished.
    pub depth: i32,
    selective_depth: usize,
    nodes: u64,
    reported: u64,
    next_poll: u64,
    stopped: bool,
    ponderhit_at: Option<f64>,
    /// Pondered for longer than the move would have got: play at `ponderhit`.
    enough: bool,
    /// Quiet positions searched to some depth, for training.
    pub harvest: Option<Harvest>,
    contempt: i32,
    root_side: Color,
    /// Bonus for every position from the root side's view: who has done well
    /// so far expects more.
    mood: i32,
    /// First ply where null moves are allowed.
    null_from: usize,
    /// Width of the window at the root.
    window: i32,
    /// How often the move from the table turns out best, -1024 to 1024.
    table_trust: i32,
    /// How unsure the network was about the last position it was asked.
    doubt: Doubt,
    root_doubt: Doubt,
    /// The next node takes the place of a doubtful end.
    look_further: bool,
}

#[inline(always)]
fn from_table(score: i32, ply: usize) -> i32 {
    match score {
        s if s >= MATE_BOUND => s - ply as i32,
        s if s <= -MATE_BOUND => s + ply as i32,
        s => s,
    }
}

#[inline(always)]
fn to_table(score: i32, ply: usize) -> i32 {
    match score {
        s if s >= MATE_BOUND => s + ply as i32,
        s if s <= -MATE_BOUND => s - ply as i32,
        s => s,
    }
}

impl Worker {
    pub fn new(history: Arc<History>, corrections: Arc<Corrections>) -> Self {
        Worker {
            pos: Position::startpos(),
            plies: vec![BLANK; MAX_PLY + 3],
            contexts: vec![Context::default(); MAX_PLY + 1],
            lines: vec![Line { moves: [Move::NULL; MAX_PLY + 1], len: 0 }; MAX_PLY + 2],
            history,
            corrections,
            reductions: vec![[NO_REDUCTION; 64]; 64],
            root_moves: Vec::new(),
            depth: 0,
            selective_depth: 0,
            nodes: 0,
            reported: 0,
            next_poll: 0,
            stopped: false,
            ponderhit_at: None,
            enough: false,
            harvest: None,
            contempt: 0,
            root_side: Color::White,
            mood: 0,
            null_from: 0,
            window: 1,
            table_trust: 0,
            doubt: USUAL,
            root_doubt: USUAL,
            look_further: false,
        }
    }

    /// Gets ready to search these moves, or all if there are none.
    pub fn prepare(&mut self, pos: &Position, wanted: &[Move], contempt: i32) {
        self.pos = pos.clone();
        let mut moves = MoveList::new();
        generate_legal_moves(pos, &mut moves);
        let moves = moves.as_slice().iter().filter(|m| wanted.is_empty() || wanted.contains(m));
        self.root_moves = moves.map(|&mv| RootMove { mv, score: -INFINITE, line: vec![mv], nodes: 0 }).collect();
        // they only change with the parameters
        let fresh = !cfg!(feature = "fixed-params") || self.reductions[1][1] == NO_REDUCTION;
        for (depth, row) in self.reductions.iter_mut().enumerate().filter(|_| fresh) {
            for (count, r) in row.iter_mut().enumerate() {
                let (depth, count) = (depth.max(1) as f64, count.max(1) as f64);
                let product = RED_BOTH() as f64 * count.ln() * depth.ln();
                *r = RED_BASE() + (RED_MOVES() as f64 * count.ln() + RED_DEPTH() as f64 * depth.ln() + product) as i32;
            }
        }
        self.plies.fill(BLANK);
        self.plies[0].in_check = is_in_check(pos, pos.side_to_move);
        self.depth = 0;
        self.nodes = 0;
        self.reported = 0;
        self.next_poll = 0;
        self.stopped = false;
        self.ponderhit_at = None;
        self.enough = false;
        self.null_from = 0;
        self.contempt = contempt;
        self.root_side = pos.side_to_move;
        self.mood = 0;
        if LEARN_NEAR() != 0 {
            self.history.forget_near();
        }
    }

    /// Deepens until told to stop. `send` gets the info lines and is only
    /// there for the main thread, which also watches the limits.
    pub fn run(&mut self, shared: &Shared, mut send: Option<&mut dyn FnMut(&str)>) {
        if self.root_moves.is_empty() {
            return;
        }
        let limits = shared.limits;
        let mut pace = Pace::new();
        let mut swing = 0;
        let mut previous = None;
        let last = limits.depth.clamp(1, MAX_DEPTH);
        for depth in 1..=last {
            if send.is_none() && depth < last && shared.crowded(depth) {
                continue;
            }
            shared.begun[depth as usize].fetch_add(1, Relaxed);
            self.selective_depth = 0;
            self.mood = previous.map_or(0, |p: i32| MOOD() * p / (p.abs() + 90));
            let nodes_before = self.nodes;
            for m in &mut self.root_moves {
                m.nodes = 0;
            }
            let score = self.aspire(shared, depth, previous, ASP_BASE() + swing);
            if self.stopped {
                break;
            }
            self.depth = depth;
            swing = (swing + previous.map_or(0, |p: i32| (score - p).abs()).min(200)) / 2;
            previous = Some(score);

            let Some(send) = &mut send else { continue };
            self.flush_nodes(shared);
            send(&self.report(shared));
            let Some(budget) = &shared.budget else { continue };
            let best = &self.root_moves[0];
            let effort = best.nodes as f64 / (self.nodes - nodes_before).max(1) as f64;
            let unsure = 1.0 + (self.root_doubt as f64 - USUAL as f64) * TM_DOUBT() as f64 / 100.0;
            let stretch = pace.stretch(best.mv.0, score, effort) * unsure;
            let elapsed = now_ms() - limits.start;
            let nothing_to_decide = self.root_moves.len() == 1 && budget.normal < f64::MAX;
            self.enough = elapsed > budget.normal * stretch || nothing_to_decide;
            if self.enough && !shared.pondering() {
                break;
            }
        }
        self.flush_nodes(shared);
    }

    /// Searches the root with a small window around the expected score, and
    /// with wider ones until the score lies inside.
    fn aspire(&mut self, shared: &Shared, depth: i32, expected: Option<i32>, mut width: i32) -> i32 {
        let (mut alpha, mut beta) = match expected {
            Some(score) if depth >= 4 => ((score - width).max(-INFINITE), (score + width).min(INFINITE)),
            _ => (-INFINITE, INFINITE),
        };
        let mut searched = depth;
        loop {
            let score = self.root(shared, alpha, beta, searched);
            // the moves after the first in the order of the work they made
            self.root_moves[1..].sort_by_key(|m| std::cmp::Reverse(m.nodes));
            if self.stopped {
                return score;
            }
            if score <= alpha {
                beta = (alpha + beta) / 2;
                alpha = (score - width).max(-INFINITE);
                searched = depth;
            } else if score >= beta {
                beta = (score + width).min(INFINITE);
                // the move is good, now it is only about how good
                searched = (searched - 1).max(depth - 3).max(1);
            } else {
                return score;
            }
            width += width * ASP_GROW() / 100 + 4;
            if width > 1500 {
                (alpha, beta) = (-INFINITE, INFINITE);
            }
        }
    }

    /// The info line for the best move so far.
    pub fn report(&self, shared: &Shared) -> String {
        let elapsed = (now_ms() - shared.limits.start).max(0.0);
        let nodes = shared.nodes.load(Relaxed);
        let best = &self.root_moves[0];
        let line: Vec<String> = best.line.iter().map(|m| m.to_uci()).collect();
        format!(
            "info depth {} seldepth {} score {} nodes {nodes} nps {} hashfull {} time {} pv {}",
            self.depth,
            self.selective_depth.max(self.depth as usize),
            score_text(best.score),
            (nodes as f64 * 1000.0 / elapsed.max(1.0)) as u64,
            shared.table.fullness(),
            elapsed as u64,
            line.join(" ")
        )
    }

    fn flush_nodes(&mut self, shared: &Shared) {
        shared.nodes.fetch_add(self.nodes - self.reported, Relaxed);
        self.reported = self.nodes;
    }

    #[cold]
    fn poll(&mut self, shared: &Shared) {
        self.flush_nodes(shared);
        self.next_poll = self.nodes + POLL_INTERVAL;
        if shared.stop.load(Relaxed) {
            self.stopped = true;
            return;
        }
        // whoever notices stops them all
        let mut over = shared.signals.stop.load(Relaxed) >= shared.limits.number || shared.abandoned();
        if let Some(limit) = shared.limits.nodes {
            let total = shared.nodes.load(Relaxed);
            over |= total >= limit;
            self.next_poll = self.next_poll.min(self.nodes + limit.saturating_sub(total));
        }
        if let (Some(budget), false) = (&shared.budget, shared.pondering()) {
            let now = now_ms();
            let start = if shared.limits.ponder { *self.ponderhit_at.get_or_insert(now) } else { shared.limits.start };
            over |= self.enough || now - start >= budget.most;
        }
        if over && self.depth > 0 {
            self.stopped = true;
            shared.stop.store(true, Relaxed);
        }
    }

    #[inline]
    fn make(&mut self, shared: &Shared, ply: usize, m: Move, check: bool) {
        shared.table.prefetch(self.pos.key_after(m));
        self.plies[ply].mv = m;
        self.plies[ply].trace = trace(self.pos.side_to_move, m);
        self.plies[ply + 1].in_check = check;
        self.pos.make_move(m);
        self.nodes += 1;
        if self.nodes >= self.next_poll {
            self.poll(shared);
        }
    }

    fn draw(&self, ply: usize) -> i32 {
        if ply % 2 == 0 {
            -self.contempt
        } else {
            self.contempt
        }
    }

    fn is_draw(&self, ply: usize) -> bool {
        if self.pos.halfmove_clock >= 100 {
            // mate on the last move counts
            if !self.plies[ply].in_check {
                return true;
            }
            let mut moves = MoveList::new();
            generate_legal_moves(&self.pos, &mut moves);
            return moves.count > 0;
        }
        self.pos.repeats(ply) || is_insufficient_material(&self.pos)
    }

    #[inline]
    fn trace(&self, ply: usize, back: usize) -> Trace {
        if ply >= back {
            self.plies[ply - back].trace
        } else {
            NO_TRACE
        }
    }

    fn context(&self, ply: usize, checks: &CheckSquares) -> Context {
        Context::new(&self.pos, checks, ply, |back| self.trace(ply, back))
    }

    fn similar(&self, ply: usize) -> Similar {
        Similar::new(&self.pos, |back| self.trace(ply, back))
    }

    /// A position that leads nowhere is worth less and less.
    fn faded(&self, raw: i32) -> i32 {
        if self.harvest.is_some() {
            return raw;
        }
        raw * (FIFTY() - self.pos.halfmove_clock as i32) / FIFTY()
    }

    fn corrected(&self, raw: i32, similar: &Similar, doubt: Doubt) -> i32 {
        let mut correction = self.corrections.get(similar);
        if doubt < USUAL {
            // where the network is sure there is less to correct; correcting more
            // elsewhere would feed on itself, as the search learns from its own scores
            correction = stretched(correction, doubt, DOUBT_CORR());
        }
        (self.faded(raw) + correction).clamp(-EVAL_BOUND, EVAL_BOUND)
    }

    /// The network's verdict, weighed by how much there is left to play with.
    fn evaluate(&mut self) -> i32 {
        let (value, doubt) = crate::eval::evaluate_with_doubt(&mut self.pos);
        self.doubt = doubt;
        let mut value = value.clamp(-EVAL_BOUND, EVAL_BOUND);
        if self.harvest.is_some() {
            // a network that learns from these scores would take our adjustments
            // for its own, and they would add up from one to the next
            return value;
        }
        if EVAL_MASS() != 0 || self.mood != 0 {
            let mass = self.mass();
            let ours = if self.pos.side_to_move == self.root_side { self.mood } else { -self.mood };
            value += value * (mass - 60) / 64 * EVAL_MASS() / 960 + ours * mass / 60;
        }
        if DOUBT_LIKE() != 0 {
            // go for positions that are hard to judge, or keep away from them
            let like = (doubt as i32 - USUAL as i32) * DOUBT_LIKE();
            value += if self.pos.side_to_move == self.root_side { like } else { -like };
        }
        value.clamp(-EVAL_BOUND, EVAL_BOUND)
    }

    /// What is on the board, 96 at the start.
    fn mass(&self) -> i32 {
        const WEIGHTS: [i32; 5] = [2, 3, 3, 5, 10];
        let [white, black] = &self.pos.pieces;
        (0..5).map(|i| WEIGHTS[i] * (white[i] | black[i]).count_ones() as i32).sum()
    }

    /// By how much the side to move improved over its last two moves.
    fn trend(&self, ply: usize) -> i32 {
        let now = self.plies[ply].eval;
        for back in [2, 4] {
            if ply >= back && self.plies[ply - back].eval != NO_EVAL {
                return now - self.plies[ply - back].eval;
            }
        }
        0
    }

    /// A score that a shallow look gave, nearer to beta: how far above it lies
    /// means little.
    fn settle(score: i32, beta: i32) -> i32 {
        if score.abs() < MATE_BOUND {
            beta + (score - beta) * BLEND() / 100
        } else {
            score
        }
    }

    /// The opponent tried the last move first, and it was no good.
    #[inline]
    fn learn_refuted(&self, ply: usize, depth: i32) {
        let last = &self.plies[ply - 1];
        if LEARN_REFUTED() != 0 && last.count == 1 && !last.mv.is_null() && !is_noisy(last.mv) {
            self.history.learn_quiet_by(&self.contexts[ply - 1], last.mv, false, depth, LEARN_REFUTED());
        }
    }

    fn keep_line(&mut self, ply: usize, m: Move) {
        let (before, after) = self.lines.split_at_mut(ply + 1);
        let (line, rest) = (&mut before[ply], &after[0]);
        line.moves[0] = m;
        line.moves[1..=rest.len].copy_from_slice(&rest.moves[..rest.len]);
        line.len = rest.len + 1;
    }

    fn root(&mut self, shared: &Shared, mut alpha: i32, beta: i32, depth: i32) -> i32 {
        self.window = beta - alpha;
        let in_check = self.plies[0].in_check;
        if !in_check {
            let raw = self.evaluate();
            self.root_doubt = self.doubt;
            self.plies[0].eval = self.corrected(raw, &self.similar(0), self.doubt);
        }
        let checks = CheckSquares::new(&self.pos);
        let context = self.context(0, &checks);
        let mut best = -INFINITE;
        let old_alpha = alpha;
        self.contexts[0] = context.clone();
        self.plies[0].on_line = true;
        self.plies[2].cutoffs = 0;
        for i in 0..self.root_moves.len() {
            let m = self.root_moves[i].mv;
            let nodes_before = self.nodes;
            self.plies[0].count = i as i32 + 1;
            self.plies[0].late = (self.plies[0].count.ilog2() as i32 - 1).max(0);
            self.make(shared, 0, m, checks.is_check(&self.pos, m));
            let mut score = alpha;
            if i > 0 {
                let mut reduced = depth - 1;
                if depth >= 3 && i > 2 && !is_noisy(m) {
                    let r = self.reductions[depth.min(63) as usize][i.min(63)] - RED_PV() - self.history.quiet_odds(&context, m) * RED_HISTORY() / UNIT;
                    reduced -= (r / 1024).clamp(0, depth - 2);
                }
                score = -self.node::<false>(shared, 1, -alpha - 1, -alpha, reduced, true);
                if score > alpha && reduced < depth - 1 {
                    score = -self.node::<false>(shared, 1, -alpha - 1, -alpha, depth - 1, true);
                }
            }
            if i == 0 || score > alpha {
                score = -self.node::<true>(shared, 1, -beta, -alpha, depth - 1, false);
            }
            self.pos.unmake_move(m);
            if self.stopped {
                return best;
            }
            let root_move = &mut self.root_moves[i];
            root_move.nodes += self.nodes - nodes_before;
            if i == 0 || score > alpha {
                root_move.score = score;
                root_move.line.truncate(1);
                root_move.line.extend_from_slice(&self.lines[1].moves[..self.lines[1].len]);
                self.root_moves[..=i].rotate_right(1);
            }
            best = best.max(score);
            alpha = alpha.max(score);
            if alpha >= beta {
                break;
            }
        }
        let bound = match best {
            s if s >= beta => Bound::Lower,
            s if s > old_alpha => Bound::Exact,
            _ => Bound::Upper,
        };
        let mv = self.root_moves[0].mv.0 as u16;
        shared.table.store(self.pos.zobrist_key, Entry { mv, score: to_table(best, 0), eval: NO_EVAL, depth, bound, pv: true, doubt: USUAL });
        best
    }

    /// The value of the position for the side to move, as far as it lies
    /// between alpha and beta. `cut`: some move is expected to reach beta.
    fn node<const PV: bool>(&mut self, shared: &Shared, ply: usize, mut alpha: i32, mut beta: i32, mut depth: i32, cut: bool) -> i32 {
        if PV {
            self.lines[ply].len = 0;
            self.selective_depth = self.selective_depth.max(ply);
        }
        if depth <= 0 {
            return self.captures::<PV>(shared, ply, alpha, beta, true);
        }
        if self.stopped {
            return 0;
        }
        if self.is_draw(ply) {
            return self.draw(ply);
        }
        self.plies[ply].looked = self.plies[ply - 1].looked + std::mem::take(&mut self.look_further) as u8;
        let in_check = self.plies[ply].in_check;
        if ply >= MAX_PLY {
            return if in_check { self.draw(ply) } else { self.evaluate() };
        }
        alpha = alpha.max(-MATE_SCORE + ply as i32);
        beta = beta.min(MATE_SCORE - ply as i32 - 1);
        let mut at_least = -INFINITE;
        if S_CYCLE() != 0 && alpha < self.draw(ply) && self.pos.can_repeat(ply) {
            at_least = self.draw(ply);
            alpha = at_least;
        }
        if alpha >= beta {
            return alpha;
        }

        let key = self.pos.zobrist_key;
        let excluded = self.plies[ply].excluded;
        let alone = excluded.is_null();
        let mut entry = if alone { shared.table.probe(key) } else { None };
        let table_move = entry.and_then(|e| if e.mv != 0 { legal_move(&self.pos, e.mv) } else { None }).unwrap_or(Move::NULL);
        if table_move.is_null() && entry.is_some_and(|e| e.mv != 0) {
            // it belongs to another position
            entry = None;
        }
        let entry_score = entry.map_or(0, |e| from_table(e.score, ply));
        let entry_bound = entry.map_or(Bound::None, |e| e.bound);
        let mut on_line = PV || entry.is_some_and(|e| e.pv);
        if alone {
            self.plies[ply].on_line = on_line;
        } else {
            on_line |= LINE_STAYS() != 0 && self.plies[ply].on_line;
        }
        if let Some(e) = &entry {
            let high = entry_score >= beta;
            let needed = if high { depth + HASH_HIGH() } else { depth - HASH_LOW() };
            let expected = high == cut || depth > HASH_GUARD();
            // far beyond beta a shallower search will do
            let far = high && HASH_FAR() < 3000 && e.depth >= depth - 4 && entry_score - beta > HASH_FAR() && entry_score < MATE_BOUND;
            if !PV && (e.depth >= needed && expected || far) && e.bound.settles(entry_score, beta) && self.pos.halfmove_clock < 90 {
                if high && !table_move.is_null() && !is_noisy(table_move) {
                    let context = self.context(ply, &CheckSquares::new(&self.pos));
                    self.history.learn_quiet(&context, table_move, true, depth);
                }
                if high {
                    self.learn_refuted(ply, depth);
                }
                return entry_score;
            }
        }

        // what the position is worth without looking further
        let similar = self.similar(ply);
        let mut raw = NO_EVAL;
        let mut guess = NO_EVAL;
        let mut net_doubt = USUAL;
        if in_check {
            self.plies[ply].eval = NO_EVAL;
        } else if alone {
            raw = match &entry {
                Some(e) if e.eval != NO_EVAL => {
                    net_doubt = e.doubt;
                    e.eval
                }
                _ => {
                    let raw = self.evaluate();
                    net_doubt = self.doubt;
                    if entry.is_none() {
                        shared.table.store(key, Entry { mv: 0, score: 0, eval: raw, depth: 0, bound: Bound::None, pv: false, doubt: net_doubt });
                    }
                    raw
                }
            };
            self.plies[ply].eval = self.corrected(raw, &similar, net_doubt);
            self.plies[ply].doubt = net_doubt;
            guess = self.plies[ply].eval;
            if entry_bound.settles(entry_score, guess) {
                guess = entry_score;
            }
        } else {
            guess = self.plies[ply].eval;
            net_doubt = self.plies[ply].doubt;
        }
        // where much had to be corrected the evaluation is less sure
        let doubt = if in_check { 0 } else { self.corrections.get(&similar).abs().min(200) };
        self.plies[ply + 2].cutoffs = 0;
        let trend = if in_check { 0 } else { self.trend(ply).clamp(-300, 300) };
        // Reduced a lot to get here: if the evaluation says the opponent's move
        // was better than thought, or no better, that was too much or too little.
        let before = &self.plies[ply - 1];
        if alone && !in_check && before.reduced >= HIND_PLIES() && before.eval != NO_EVAL {
            let gained = (-before.eval - self.plies[ply].eval).clamp(-2000, 2000);
            if gained > HIND_DEEPER() {
                depth += 1;
            } else if gained < -HIND_SHALLOWER() && depth > 1 {
                depth -= 1;
            }
        }
        if ODDS_GAIN() != 0 && alone && !in_check && before.eval != NO_EVAL && !before.mv.is_null() && !is_noisy(before.mv) {
            self.history.learn_gain(1 - self.pos.side_to_move.idx(), before.mv, -before.eval - self.plies[ply].eval);
        }
        let us = self.pos.side_to_move;
        let table_quiet = !table_move.is_null() && !is_noisy(table_move);
        let has_pieces = self.pos.non_pawn_king_material(us);

        if !PV && !in_check && alone && beta.abs() < MATE_BOUND {
            if depth <= RAZOR_DEPTH() && guess + stretched(RAZOR_BASE() + RAZOR_SLOPE() * depth, net_doubt, DOUBT_RAZOR()) + cut as i32 * RAZOR_CUT() <= alpha {
                let score = self.captures::<false>(shared, ply, alpha, beta, true);
                if score <= alpha {
                    return score;
                }
            }

            // only one of the attacked pieces can move away
            let attacked = if STAND_ATTACKED() != 0 || NULL_ATTACKED() != 0 { attacked_pieces(&self.pos).min(2) } else { 0 };
            let margin = STAND_BASE() + STAND_SLOPE() * depth + STAND_CURVE() * depth * depth / 10 - trend * STAND_TREND() / 100 - cut as i32 * STAND_CUT() + doubt * STAND_DOUBT() / 100
                + table_quiet as i32 * STAND_QUIET()
                + on_line as i32 * STAND_LINE()
                + attacked * STAND_ATTACKED();
            let margin = stretched(margin, net_doubt, DOUBT_STAND());
            if guess - margin.max(0) >= beta && guess < MATE_BOUND {
                if depth <= STAND_DEPTH() {
                    return Self::settle(guess, beta);
                }
                // with more depth at stake make sure that no capture spoils it
                if depth <= STAND_DEPTH() + STAND_LOOK() {
                    let score = self.captures::<false>(shared, ply, alpha, beta, true);
                    if score >= beta {
                        return score;
                    }
                }
            }

            // let the opponent move twice: if that is still good enough, a
            // real move will be, too
            if depth >= NULL_DEPTH()
                && guess >= beta
                && self.plies[ply].eval + NULL_MARGIN() * depth.min(12) + trend * NULL_TREND() / 100 >= beta + 200 + !cut as i32 * NULL_ALL() + attacked * NULL_ATTACKED() + stretched(DOUBT_NULL(), net_doubt, 100) - DOUBT_NULL()
                && has_pieces
                && !self.plies[ply - 1].mv.is_null()
                && (cut || NULL_ALWAYS() != 0)
                && ply >= self.null_from
            {
                let r = (NULL_BASE() + NULL_SLOPE() * depth) / 100 + ((guess - beta) / NULL_EVAL()).min(3);
                self.plies[ply].mv = Move::NULL;
                self.plies[ply].late = self.plies[ply - 1].late;
                self.plies[ply].trace = NO_TRACE;
                self.plies[ply + 1].in_check = false;
                self.pos.make_null_move();
                shared.table.prefetch(self.pos.zobrist_key);
                let score = -self.node::<false>(shared, ply + 1, -beta, -beta + 1, depth - r, !cut);
                self.pos.unmake_null_move();
                if self.stopped {
                    return 0;
                }
                if score >= beta {
                    let score = if score >= MATE_BOUND { beta } else { Self::settle(score, beta) };
                    if depth < NULL_VERIFY() || self.null_from > 0 {
                        return score;
                    }
                    // deep down make sure that it isn't just zugzwang
                    self.null_from = ply + (depth - r).max(1) as usize * 3 / 4;
                    let real = self.node::<false>(shared, ply, beta - 1, beta, depth - r, false);
                    self.null_from = 0;
                    if self.stopped {
                        return 0;
                    }
                    if real >= beta {
                        return score;
                    }
                } else if score >= beta - NULL_NEAR() && depth > 1 {
                    depth -= 1;
                }
            }

            // a capture that beats beta by far in a shallow search
            let target = beta + stretched(PROBE_MARGIN(), net_doubt, DOUBT_PROBE()) - (trend > 0) as i32 * PROBE_TREND() + !cut as i32 * PROBE_ALL();
            let hopeless = entry.is_some_and(|e| e.depth >= depth - PROBE_REDUCTION() && e.bound != Bound::None && entry_score < target);
            if depth >= PROBE_DEPTH() && !hopeless {
                let context = Context::of_captures(&self.pos);
                let checks = CheckSquares::new(&self.pos);
                let mut picker = Picker::new(table_move, false, Some((target - self.plies[ply].eval) * 100 / PAWN));
                while let Some(next) = picker.next(&self.pos, &self.history, &context, true) {
                    let m = next.mv;
                    self.make(shared, ply, m, checks.is_check(&self.pos, m));
                    let mut score = -self.captures::<false>(shared, ply + 1, -target, -target + 1, false);
                    if score >= target {
                        let less = (score - target).min(1000) * PROBE_MORE() / 1000;
                        score = -self.node::<false>(shared, ply + 1, -target, -target + 1, depth - PROBE_REDUCTION() - less, !cut);
                    }
                    self.pos.unmake_move(m);
                    if self.stopped {
                        return 0;
                    }
                    if score >= target {
                        let depth = depth - PROBE_REDUCTION() + 1;
                        shared.table.store(key, Entry { mv: m.0 as u16, score: to_table(score, ply), eval: raw, depth, bound: Bound::Lower, pv: on_line, doubt: net_doubt });
                        return score;
                    }
                }
            }
        }

        // without a move to start with, first find one with less effort
        let old = entry.is_none_or(|e| e.depth + IIR_OLD() < depth);
        if depth >= IIR_DEPTH() && alone && (table_move.is_null() || old) && (PV || cut) {
            depth -= 1 + (cut && depth >= IIR_TWICE()) as i32;
        }

        let checks = CheckSquares::new(&self.pos);
        let context = self.context(ply, &checks);
        let mut picker = Picker::new(table_move, in_check, None);
        let old_alpha = alpha;
        let mut best = -INFINITE;
        let mut best_move = Move::NULL;
        let mut count = 0i32;
        let mut skip_quiets = false;
        let table_noisy = !table_move.is_null() && is_noisy(table_move);
        let deserved = if trend > 0 || in_check { 100 } else { 100 - SKIP_TREND() };
        let limit = stretched(SKIP_BASE() * 100 + SKIP_SLOPE() * depth * depth, net_doubt, DOUBT_SKIP()) * deserved / 10000;
        let mut raised = 0;
        // by how much the table move is better than all others, if that is known
        let mut singular_gap = 0;
        let Ply { reduced: before_reduced, rest: before_rest, .. } = self.plies[ply - 1];
        self.contexts[ply] = context.clone();
        let mut quiets: Stack<Move, MAX_MOVES> = Stack::new();
        let mut noisies: Stack<Move, MAX_MOVES> = Stack::new();

        while let Some(next) = picker.next(&self.pos, &self.history, &context, skip_quiets) {
            let m = next.mv;
            if m == excluded {
                continue;
            }
            count += 1;
            let noisy = is_noisy(m);
            let check = checks.is_check(&self.pos, m);
            let odds = if noisy { self.history.capture_odds(context.side, m) } else { next.score };

            let mut r = self.reductions[depth.min(63) as usize][count.min(63) as usize];
            r -= odds * RED_HISTORY() / UNIT;
            r -= cut as i32 * RED_CUT() + on_line as i32 * RED_PV() + check as i32 * RED_CHECK() + noisy as i32 * RED_CAPTURE();
            r -= trend * RED_TREND() / PAWN;
            if let (Some(e), true) = (&entry, m != table_move) {
                r += (e.depth >= depth && e.bound != Bound::None) as i32 * RED_KNOWN();
            }
            r += raised * RED_RAISED() + table_noisy as i32 * RED_TABLE_NOISY() - doubt * RED_DOUBT() / 100;
            r += (self.plies[ply + 1].cutoffs > 2) as i32 * RED_CUTOFFS();
            r += (cut && table_move.is_null()) as i32 * RED_BLIND();
            r += (!PV && !cut) as i32 * RED_ALL() + singular_gap * RED_SINGULAR() / 100 + before_reduced * RED_PARENT();
            r += self.table_trust * RED_TRUST() / 1024;
            r += self.plies[ply - 1].late * RED_LATE();
            r -= (net_doubt as i32 - USUAL as i32) * DOUBT_RED();
            r += (on_line && entry_bound == Bound::Upper && entry_score <= alpha) as i32 * RED_LINE_LOW();
            r -= (on_line && entry_bound != Bound::None && entry_score > alpha) as i32 * RED_LINE_HIGH();
            r -= (on_line && entry.as_ref().is_some_and(|e| e.bound != Bound::None && e.depth >= depth)) as i32 * RED_LINE_DEEP();
            if RED_LOSES() != 0 && !noisy && count > 1 && depth > 2 {
                r += !see_ge(&self.pos, m, 0) as i32 * RED_LOSES();
            }
            if PV {
                r -= RED_WINDOW() * (beta - alpha).min(self.window) / self.window;
            }
            r = r * RED_SCALE() / 100;
            // The depth the move gets if nothing speaks for or against it but
            // the move itself. The evaluation has a say in pruning anyway.
            let left = (depth - 1 - (r / 1024).max(0)).max(0);
            r += before_rest * RED_CARRY() / 1024;
            r += (cut && count > 1) as i32 * (RED_HURRY() + table_move.is_null() as i32 * RED_HURRY_BLIND());
            if !in_check {
                let gap = (self.plies[ply].eval - alpha).clamp(-RED_GAP_MAX(), RED_GAP_MAX());
                r -= gap * RED_GAP() / PAWN;
            }

            if best > -MATE_BOUND && has_pieces && !(in_check && EVADE_ALL() != 0) {
                if !noisy {
                    if count > limit {
                        skip_quiets = true;
                    }
                    let hope = self.plies[ply].eval + stretched(FUT_BASE() + FUT_SLOPE() * left, net_doubt, DOUBT_FUT()) + doubt * FUT_DOUBT() / 100 + odds * FUT_ODDS() / UNIT
                        - count * FUT_COUNT()
                        - (entry_bound == Bound::Upper) as i32 * FUT_KNOWN();
                    if !in_check && !check && left <= FUT_DEPTH() && hope <= alpha {
                        best = best.max(hope);
                        skip_quiets = true;
                        continue;
                    }
                    if left <= HIST_DEPTH() && odds < -HIST_BASE() - HIST_PRUNE() * left {
                        continue;
                    }
                    if left <= 8 && !see_ge(&self.pos, m, -SEE_QUIET() * left * left - odds * SEE_ODDS() / UNIT) {
                        continue;
                    }
                } else if m != table_move {
                    if !in_check && !check && left <= 6 {
                        let value = first_step(m).0 * 328 / 100;
                        let hope = self.plies[ply].eval + value + stretched(FUTC_BASE() + FUTC_SLOPE() * left, net_doubt, DOUBT_FUTC());
                        if hope <= alpha {
                            best = best.max(hope);
                            continue;
                        }
                    }
                    if !see_ge(&self.pos, m, -SEE_NOISY() * depth) {
                        continue;
                    }
                }
            }

            // does everything hang on the move from the table?
            let mut extension = 0;
            if m == table_move && alone && depth >= SING_DEPTH() && ply < 2 * self.depth as usize + 2 {
                let e = entry.as_ref().unwrap();
                if e.depth >= depth - SING_TT() && matches!(e.bound, Bound::Lower | Bound::Exact) && entry_score.abs() < MATE_BOUND {
                    let target = entry_score - stretched((SING_MARGIN() + on_line as i32 * SING_LINE()) * depth / 8, net_doubt, DOUBT_SING());
                    self.plies[ply].excluded = m;
                    let score = self.node::<false>(shared, ply, target - 1, target, (depth - 1) / 2, cut);
                    self.plies[ply].excluded = Move::NULL;
                    if self.stopped {
                        return 0;
                    }
                    if score < target {
                        singular_gap = (target - score).min(400);
                        extension = 1 + (!PV && score < target - SING_DOUBLE() + self.table_trust * SING_TRUST() / 1024) as i32 + (!PV && (target - score).min(1500) > SING_TRIPLE()) as i32;
                        if SING_WIDER() != 0 {
                            // the others get more depth as well
                            depth += 1;
                            extension -= 1;
                        }
                    } else if target >= beta {
                        // several moves are good enough
                        return beta + (target - beta) * MULTI_BLEND() / 100;
                    } else if entry_score >= beta {
                        extension = -SING_LESS();
                    } else if cut {
                        extension = -SING_CUT();
                    }
                }
            } else if m == table_move && alone && !in_check && depth <= 7 && SING_SHALLOW() < 2000 && entry_bound == Bound::Lower {
                // too shallow to test it, but only this move promises anything
                extension = (self.plies[ply].eval <= alpha - SING_SHALLOW()) as i32;
            }

            if EVADE_LONGER() != 0 && in_check && count == 1 && extension == 0 && !noisy && ply < 2 * self.depth as usize + 2 {
                extension = 1;
            }
            self.make(shared, ply, m, check);
            let full = depth - 1 + extension;
            let mut score = alpha;
            self.plies[ply].rest = before_rest;
            self.plies[ply].count = count;
            self.plies[ply].late = self.plies[ply - 1].late + (count.ilog2() as i32 - 1).max(0);
            // even the first move may not deserve the full depth
            let doubted = !PV && RED_FIRST() < 8000 && count == 1 && extension == 0 && r >= RED_FIRST() + 1024;
            if doubted {
                r -= RED_FIRST();
            }
            if count > 1 || doubted {
                let reduced = if depth >= 2 { full - (r / 1024).clamp(-RED_LONGER(), (full - 1).max(0)) } else { full };
                self.plies[ply].reduced = full - reduced;
                self.plies[ply].rest = if reduced < full { r - (full - reduced) * 1024 } else { before_rest }.clamp(0, 1023);
                score = -self.node::<false>(shared, ply + 1, -alpha - 1, -alpha, reduced, true);
                self.plies[ply].reduced = 0;
                if score > alpha && reduced < full {
                    // by how much it was better says how much it deserves
                    let again = full + (score > best + AGAIN_DEEPER()) as i32 + (AGAIN_FAR() < 5000 && score > best + AGAIN_FAR()) as i32 - (score < best + AGAIN_SHALLOWER()) as i32;
                    if again > reduced {
                        score = -self.node::<false>(shared, ply + 1, -alpha - 1, -alpha, again, !cut);
                        if LEARN_NOW() != 0 && !noisy && !self.stopped && (score <= alpha || score >= beta) {
                            self.history.learn_quiet_by(&context, m, score >= beta, depth, LEARN_NOW());
                        }
                    }
                }
            }
            if count == 1 && !doubted || PV && score > alpha {
                score = -self.node::<PV>(shared, ply + 1, -beta, -alpha, full, !PV && !cut);
            }
            self.pos.unmake_move(m);
            if self.stopped {
                return 0;
            }

            if score > best {
                best = score;
                if score > alpha {
                    best_move = m;
                    if PV {
                        self.keep_line(ply, m);
                    }
                    if score >= beta {
                        self.plies[ply].cutoffs += 1;
                        break;
                    }
                    alpha = score;
                    raised += 1;
                }
            }
            if m != best_move {
                if noisy {
                    noisies.push(m);
                } else {
                    quiets.push(m);
                }
            }
        }

        if count == 0 {
            return if !alone {
                alpha
            } else if in_check {
                -MATE_SCORE + ply as i32
            } else {
                self.draw(ply)
            };
        }
        // the move that repeats may have been pruned
        best = best.max(at_least);

        if !best_move.is_null() {
            let surprised = !in_check && self.plies[ply].eval <= old_alpha;
            let depth = depth + ((best - beta).min(2000) > LEARN_CLEAR()) as i32 + surprised as i32 * LEARN_SURPRISE();
            if !is_noisy(best_move) {
                self.history.learn_quiet(&context, best_move, true, depth);
            } else {
                self.history.learn_capture(context.side, best_move, true, depth);
            }
            if !is_noisy(best_move) || LEARN_ALL() != 0 {
                for (i, &m) in quiets.as_slice().iter().enumerate() {
                    // that a move sorted far down failed is no news
                    self.history.learn_quiet_by(&context, m, false, depth, 100 * 1024 / (100 + LEARN_DECAY() * i as i32));
                }
            }
            for &m in noisies.as_slice() {
                self.history.learn_capture(context.side, m, false, depth);
            }
        }

        if alone && !table_move.is_null() && !best_move.is_null() {
            let right = if best_move == table_move { 1024 } else { -1024 };
            self.table_trust += (right - self.table_trust) / 64;
        }

        if alone && best >= beta {
            self.learn_refuted(ply, depth);
        }
        // nothing helped, so the opponent's last move was a good one
        let last = self.plies[ply - 1].mv;
        if LEARN_REPLY() != 0 && best <= old_alpha && alone && !last.is_null() && !is_noisy(last) {
            self.history.learn_quiet(&self.contexts[ply - 1], last, true, depth - 1);
        }

        // the deeper the search, the more a score beyond the window is worth
        if !PV && best >= beta && best < MATE_BOUND && beta > -MATE_BOUND {
            best = (best * depth * 10 + beta * SOFTEN()) / (depth * 10 + SOFTEN());
        }

        if LINE_STAYS() != 0 && best <= old_alpha && self.plies[ply - 1].on_line {
            on_line = true;
            self.plies[ply].on_line = true;
        }
        if alone {
            let bound = match best {
                s if s >= beta => Bound::Lower,
                s if s > old_alpha => Bound::Exact,
                _ => Bound::Upper,
            };
            if let Some(harvest) = self.harvest.as_mut().filter(|h| depth >= h.depth && !in_check && best.abs() < 4000) {
                if (best_move.is_null() || !is_noisy(best_move)) && is_quiet(&self.pos) {
                    harvest.found.insert(key, crate::datagen::record(&self.pos, best, raw, [2, 4, 3, 2][bound as usize]));
                }
            }
            shared.table.store(key, Entry { mv: best_move.0 as u16 * !best_move.is_null() as u16, score: to_table(best, ply), eval: raw, depth, bound, pv: on_line, doubt: net_doubt });
            let quiet_result = best_move.is_null() || !is_noisy(best_move);
            if !in_check && quiet_result && best.abs() < MATE_BOUND && bound.settles(best, self.plies[ply].eval) {
                self.corrections.learn(&similar, self.faded(raw), best, depth);
            }
        }
        best
    }

    /// Only captures, until the position is quiet enough for the evaluation.
    fn captures<const PV: bool>(&mut self, shared: &Shared, ply: usize, mut alpha: i32, beta: i32, first: bool) -> i32 {
        let old_alpha = alpha;
        if self.stopped {
            return 0;
        }
        if PV {
            self.lines[ply].len = 0;
            self.selective_depth = self.selective_depth.max(ply);
        }
        if self.is_draw(ply) {
            return self.draw(ply);
        }
        let in_check = self.plies[ply].in_check;
        if ply >= MAX_PLY {
            return if in_check { self.draw(ply) } else { self.evaluate() };
        }
        let key = self.pos.zobrist_key;
        let entry = shared.table.probe(key);
        let entry_score = entry.map_or(0, |e| from_table(e.score, ply));
        if let Some(e) = &entry {
            if !PV && e.bound.settles(entry_score, beta) {
                return entry_score;
            }
        }

        let mut raw = NO_EVAL;
        let mut net_doubt = USUAL;
        let mut best = -INFINITE;
        let mut hope = INFINITE;
        if in_check {
            self.plies[ply].eval = NO_EVAL;
        } else {
            raw = match &entry {
                Some(e) if e.eval != NO_EVAL => {
                    net_doubt = e.doubt;
                    e.eval
                }
                _ => {
                    let raw = self.evaluate();
                    net_doubt = self.doubt;
                    raw
                }
            };
            best = self.corrected(raw, &self.similar(ply), net_doubt);
            self.plies[ply].eval = best;
            hope = best + stretched(QS_MARGIN(), net_doubt, DOUBT_QS());
            // where the network is lost and it matters, look at all moves first
            if first && net_doubt >= DOUBT_LEAF() as Doubt && (best - beta).abs() < DOUBT_NEAR() && self.plies[ply - 1].looked < 2 && ply < 2 * self.depth as usize {
                self.look_further = true;
                return self.node::<PV>(shared, ply, old_alpha, beta, 1, !PV && best >= beta);
            }
            if entry.is_some_and(|e| e.bound.settles(entry_score, best)) {
                best = entry_score;
            }
            if best >= beta {
                if entry.is_none() {
                    shared.table.store(key, Entry { mv: 0, score: to_table(best, ply), eval: raw, depth: 0, bound: Bound::Lower, pv: false, doubt: net_doubt });
                }
                return if best < MATE_BOUND { beta + (best - beta) * QS_BLEND() / 100 } else { best };
            }
            alpha = alpha.max(best);
        }

        let table_move = entry.and_then(|e| if e.mv != 0 { legal_move(&self.pos, e.mv) } else { None }).unwrap_or(Move::NULL);
        let checks = CheckSquares::new(&self.pos);
        let context = if in_check || first && QS_CHECKS() != 0 { self.context(ply, &checks) } else { Context::of_captures(&self.pos) };
        let with_checks = first && QS_CHECKS() != 0;
        let mut picker = Picker::new(table_move, in_check, if with_checks { None } else { Some(QS_SEE()) });
        let last = self.plies[ply - 1].mv;
        let answered = if last.is_null() { None } else { Some(last.to_sq()) };
        let mut best_move = Move::NULL;
        let mut count = 0;
        while let Some(next) = picker.next(&self.pos, &self.history, &context, best > -MATE_BOUND) {
            let m = next.mv;
            count += 1;
            if with_checks && !in_check && (m != table_move || !is_noisy(m)) && !see_ge(&self.pos, m, QS_SEE()) {
                continue;
            }
            let check = checks.is_check(&self.pos, m);
            if best > -MATE_BOUND && !in_check && !check && !m.flag().is_promotion() {
                let value = hope + piece_value(m.captured()) * 328 / 100;
                if value <= alpha {
                    best = best.max(value);
                    continue;
                }
                // the best captures come first, later ones only answer the last move
                if count > QS_MANY() && Some(m.to_sq()) != answered {
                    continue;
                }
                // nor does it help to win less than what is missing
                if QS_NEED() != 0 && hope <= alpha && !see_ge(&self.pos, m, (alpha - hope) * QS_NEED() / 328) {
                    best = best.max(hope);
                    continue;
                }
            }
            self.make(shared, ply, m, check);
            let score = -self.captures::<PV>(shared, ply + 1, -beta, -alpha, false);
            self.pos.unmake_move(m);
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    best_move = m;
                    if PV {
                        self.keep_line(ply, m);
                    }
                    if score >= beta {
                        break;
                    }
                    alpha = score;
                }
            }
        }
        if in_check && count == 0 {
            return -MATE_SCORE + ply as i32;
        }
        let bound = if best >= beta { Bound::Lower } else { Bound::Upper };
        let mv = if best_move.is_null() { 0 } else { best_move.0 as u16 };
        shared.table.store(key, Entry { mv, score: to_table(best, ply), eval: raw, depth: 0, bound, pv: entry.is_some_and(|e| e.pv), doubt: net_doubt });
        best
    }
}
