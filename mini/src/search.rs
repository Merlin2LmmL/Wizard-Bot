//! Alpha-beta with iterative deepening. Everything lives in a caller supplied
//! buffer: stack, move lists, history and the transposition table.

use crate::board::*;
use crate::movegen::{attacked, gave_check, left_in_check, pseudo_moves};
use crate::params::*;

/// Every ply takes about 240 bytes of the 10 KB stack in ffi.rs.
const MAX_PLY: usize = 28;
const MOVE_STACK: usize = 1024;
const MAX_KEYS: usize = 128 + MAX_PLY;
const MATE: i32 = 30_000;
const MATE_BOUND: i32 = MATE - 100;
const VALUE: [i32; 7] = [0, 100, 320, 330, 500, 950, 10_000];

/// 16 * ln(n)
const LN: [u8; 64] = [
    0, 0, 11, 18, 22, 26, 29, 31, 33, 35, 37, 38, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 49, 50, 51, 52, 52, 53, 53, 54, 54, 55,
    55, 56, 56, 57, 57, 58, 58, 59, 59, 59, 60, 60, 61, 61, 61, 62, 62, 62, 63, 63, 63, 64, 64, 64, 64, 65, 65, 65, 66, 66, 66, 66,
];

const EXACT: u8 = 0;
const LOWER: u8 = 1;
const UPPER: u8 = 2;

#[derive(Copy, Clone)]
struct Entry {
    key: u16,
    best: Move,
    score: i16,
    depth: i8,
    bound: u8,
}

#[derive(Copy, Clone)]
pub struct Limits {
    pub nodes: u32,
    /// 0 for no time limit
    pub ms: u32,
    /// random evaluation error in centipawns, for the weaker levels
    pub noise: u32,
    pub seed: u32,
    /// start from what the last search in this buffer left in the table
    pub keep_tt: bool,
    /// stop as soon as a button on the controller is pressed
    pub watch_buttons: bool,
    /// append score and depth to the move
    pub info: bool,
}

impl Limits {
    pub fn nodes(nodes: u32) -> Limits {
        Limits { nodes, ms: 0, noise: 0, seed: 0, keep_tt: false, watch_buttons: false, info: false }
    }
}

#[cfg(target_os = "none")]
fn micros() -> u32 {
    // RP2040 timer, TIMERAWL
    unsafe { core::ptr::read_volatile(0x4005_4028 as *const u32) }
}

#[cfg(not(target_os = "none"))]
fn micros() -> u32 {
    use std::sync::OnceLock;
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_micros() as u32
}

/// Any of the buttons on GPIO 0-4 and 29 (active low).
#[cfg(target_os = "none")]
fn button_down() -> bool {
    // RP2040 SIO, GPIO_IN
    let pins = unsafe { core::ptr::read_volatile(0xd000_0004 as *const u32) };
    !pins & 0x2000_001F != 0
}

#[cfg(not(target_os = "none"))]
fn button_down() -> bool {
    false
}

struct State {
    keys: [u32; MAX_KEYS],
    n_keys: usize,
    moves: [Move; MOVE_STACK],
    scores: [i16; MOVE_STACK],
    top: usize,
    killers: [[Move; 2]; MAX_PLY],
    history: [[i16; 64]; 12],
    evals: [i16; MAX_PLY],
    limits: Limits,
    start: u32,
    nodes: u32,
    stop: bool,
    can_stop: bool,
    best: Move,
}

pub struct Searcher<'a> {
    pub board: &'a mut Board,
    s: &'a mut State,
    tt: &'a mut [Entry],
}

pub struct Outcome {
    pub best: Move,
    pub score: i32,
    pub depth: i32,
    pub nodes: u32,
}

/// Splits the next aligned `T` off the buffer.
unsafe fn carve<'a, T>(buf: &mut &'a mut [u8], count: usize) -> Option<&'a mut [T]> {
    let pad = buf.as_ptr().align_offset(core::mem::align_of::<T>());
    let size = pad + count * core::mem::size_of::<T>();
    if size > buf.len() {
        return None;
    }
    let (head, tail) = core::mem::take(buf).split_at_mut(size);
    *buf = tail;
    Some(core::slice::from_raw_parts_mut(head[pad..].as_mut_ptr() as *mut T, count))
}

impl<'a> Searcher<'a> {
    /// None if the buffer is too small. All state is plain integers, so zeroed
    /// memory is a valid start and any old table content is harmless.
    pub fn new(mut buf: &'a mut [u8], board: Board, keep_tt: bool) -> Option<Searcher<'a>> {
        unsafe {
            let slot: &mut [core::mem::MaybeUninit<Board>] = carve(&mut buf, 1)?;
            let board = slot[0].write(board);
            let s: &mut [State] = carve(&mut buf, 1)?;
            core::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            let mut entries = 1;
            while 2 * entries * core::mem::size_of::<Entry>() + 4 <= buf.len() {
                entries *= 2;
            }
            if entries < 256 {
                return None;
            }
            let tt: &mut [Entry] = carve(&mut buf, entries)?;
            if !keep_tt {
                core::ptr::write_bytes(tt.as_mut_ptr(), 0, tt.len());
            }
            Some(Searcher { board, s: &mut s[0], tt })
        }
    }

    /// Adds a position of the game so far, for repetition detection.
    pub fn push_history(&mut self) {
        if self.s.n_keys == MAX_KEYS - MAX_PLY {
            self.s.keys.copy_within(1..self.s.n_keys, 0);
            self.s.n_keys -= 1;
        }
        self.s.keys[self.s.n_keys] = self.board.key;
        self.s.n_keys += 1;
    }

    fn repeated(&self) -> bool {
        let n = self.s.n_keys;
        let back = (self.board.halfmove as usize).min(n);
        self.s.keys[n - back..n].iter().any(|&k| k == self.board.key)
    }

    fn evaluate(&self) -> i32 {
        let mut v = self.board.eval.value(self.board.side);
        let noise = self.s.limits.noise;
        if noise > 0 {
            v += (mix(self.board.key ^ self.s.limits.seed) % (2 * noise + 1)) as i32 - noise as i32;
        }
        v.clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    fn count_node(&mut self) {
        let s = &mut *self.s;
        s.nodes += 1;
        if !s.can_stop {
            return;
        }
        if s.nodes >= s.limits.nodes
            || (s.limits.ms > 0 && s.nodes & 63 == 0 && micros().wrapping_sub(s.start) / 1000 >= s.limits.ms)
            || (s.limits.watch_buttons && s.nodes & 63 == 0 && button_down())
        {
            s.stop = true;
        }
    }

    pub fn think(&mut self, limits: Limits) -> Outcome {
        self.s.limits = limits;
        self.s.start = micros();
        self.s.nodes = 0;
        self.s.stop = false;
        self.s.can_stop = false;
        self.s.best = Move::NONE;
        let mut out = Outcome { best: Move::NONE, score: 0, depth: 0, nodes: 0 };

        let mut list = crate::movegen::MoveBuf::new();
        crate::movegen::legal_moves(self.board, &mut list);
        if list.len <= 1 {
            out.best = list.moves[0];
            if list.len == 0 {
                out.best = Move::NONE;
            }
            return out;
        }

        let in_check = self.board.in_check();
        for depth in 1..MAX_PLY as i32 {
            // start with a narrow window around the last score
            let (mut alpha, mut beta, mut width) = (-MATE, MATE, ASP.get());
            if depth >= 4 {
                alpha = (out.score - width).max(-MATE);
                beta = (out.score + width).min(MATE);
            }
            let score = loop {
                let score = self.search(alpha, beta, depth, 0, false, in_check);
                if self.s.stop || (score > alpha && score < beta) || width > 1000 {
                    break score;
                }
                width *= 3;
                if score <= alpha {
                    alpha = (score - width).max(-MATE);
                } else {
                    beta = (score + width).min(MATE);
                }
                if width > 1000 {
                    (alpha, beta) = (-MATE, MATE);
                }
            };
            // an interrupted iteration still counts if it finished a move
            if self.s.best != Move::NONE {
                out.best = self.s.best;
            }
            if self.s.stop {
                break;
            }
            out.score = score;
            out.depth = depth;
            self.s.can_stop = true;
            let used = micros().wrapping_sub(self.s.start) / 1000;
            if score.abs() > MATE_BOUND || (limits.ms > 0 && used * 2 > limits.ms) || self.s.nodes >= limits.nodes {
                break;
            }
        }
        out.nodes = self.s.nodes;
        out
    }

    fn score_moves(&mut self, from: usize, n: usize, tt_move: Move, ply: usize) {
        for i in from..from + n {
            let m = self.s.moves[i];
            let piece = self.board.sq[m.from() as usize];
            let victim = self.board.sq[m.to() as usize] & 7;
            let score = if m == tt_move {
                30_000
            } else if victim != EMPTY || m.flag() == EN_PASSANT {
                let order = victim.max(PAWN) as i16 * 100 - (piece & 7) as i16;
                let loses = VALUE[(piece & 7) as usize] > VALUE[victim.max(PAWN) as usize] + 50 && attacked(self.board, m.to(), self.board.side ^ 1);
                if loses && BAD_CAP.get() != 0 {
                    order - 20_000
                } else {
                    20_000 + order
                }
            } else if m.promotion() == QUEEN {
                19_000
            } else if m == self.s.killers[ply][0] {
                18_001
            } else if m == self.s.killers[ply][1] {
                18_000
            } else {
                self.s.history[hist_index(piece)][(m.0 >> 6 & 63) as usize]
            };
            self.s.scores[i] = score;
        }
    }

    /// Moves the best remaining move to `i`.
    fn pick(&mut self, i: usize, end: usize) -> Move {
        let mut best = i;
        for j in i + 1..end {
            if self.s.scores[j] > self.s.scores[best] {
                best = j;
            }
        }
        self.s.moves.swap(i, best);
        self.s.scores.swap(i, best);
        self.s.moves[i]
    }

    fn search(&mut self, mut alpha: i32, beta: i32, mut depth: i32, ply: usize, allow_null: bool, in_check: bool) -> i32 {
        if ply > 0 && (self.board.halfmove >= 100 || self.repeated()) {
            return 0;
        }
        if in_check {
            depth += 1;
        }
        if depth <= 0 || ply >= MAX_PLY - 1 {
            return self.quiesce(alpha, beta, ply, in_check, 0);
        }
        self.count_node();
        if self.s.stop {
            return 0;
        }

        let pv = beta - alpha > 1;
        let slot = (self.board.key as usize) & (self.tt.len() - 1);
        let check = (self.board.key >> 16) as u16;
        let entry = self.tt[slot];
        let mut tt_move = Move::NONE;
        if entry.key == check {
            tt_move = entry.best;
            if !pv && ply > 0 && entry.depth as i32 >= depth {
                let score = from_tt(entry.score as i32, ply);
                if entry.bound == EXACT || (entry.bound == LOWER && score >= beta) || (entry.bound == UPPER && score <= alpha) {
                    return score;
                }
            }
        }

        // nothing to try first: a shallower search will find something
        if depth >= IIR_DEPTH.get() && tt_move == Move::NONE {
            depth -= 1;
        }

        let eval = if in_check { -MATE } else { self.evaluate() };
        self.s.evals[ply] = eval as i16;
        let improving = !in_check && ply >= 2 && eval > self.s.evals[ply - 2] as i32;
        if !pv && !in_check && beta.abs() < MATE_BOUND {
            if depth <= RFP_DEPTH.get() && eval - RFP_MUL.get() * depth + RFP_IMPR.get() * improving as i32 >= beta {
                return eval;
            }
            if depth <= 3 && eval + RAZOR.get() * depth <= alpha {
                let score = self.quiesce(alpha, beta, ply, false, 0);
                if score <= alpha {
                    return score;
                }
            }
            if allow_null && depth >= 2 && eval >= beta && self.board.pieces[self.board.side as usize] > 0 {
                let u = self.board.make_null();
                self.push_key(0);
                let less = NMP_BASE.get() + depth / NMP_DIV.get() + ((eval - beta) / NMP_EVAL.get()).min(3);
                let score = -self.search(-beta, -beta + 1, depth - less, ply + 1, false, false);
                self.s.n_keys -= 1;
                self.board.unmake_null(u);
                if self.s.stop {
                    return 0;
                }
                if score >= beta {
                    return beta;
                }
            }
        }

        let start = self.s.top;
        let n = pseudo_moves(self.board, &mut self.s.moves[start..], false);
        let end = start + n;
        self.s.top = end;
        self.score_moves(start, n, tt_move, ply);

        let mut best = -MATE;
        let mut best_move = Move::NONE;
        let mut bound = UPPER;
        let mut legal = 0;
        for i in start..end {
            let m = self.pick(i, end);
            let piece = self.board.sq[m.from() as usize];
            let quiet = self.board.sq[m.to() as usize] == EMPTY && m.flag() != EN_PASSANT && m.flag() < PROMO;
            let key = self.board.key;
            let u = self.board.make(m);
            if left_in_check(self.board, m, in_check) {
                self.board.unmake(m, u);
                continue;
            }
            legal += 1;
            let checks = gave_check(self.board, m);
            if quiet && !in_check && !checks && !pv && best > -MATE_BOUND {
                let late = depth <= LMP_DEPTH.get() && legal > (LMP_BASE.get() + depth * depth) * 2 / (3 - improving as i32);
                let left = (depth - self.reduction(depth, legal) / 100).max(0);
                let futile = left <= 6 && eval + FUT_BASE.get() + FUT_MUL.get() * left <= alpha;
                if late || futile {
                    self.board.unmake(m, u);
                    continue;
                }
            }

            self.push_key(key);
            let score = if legal == 1 {
                -self.search(-beta, -alpha, depth - 1, ply + 1, true, checks)
            } else {
                let mut reduce = 0;
                if depth >= 3 && legal > 2 && !in_check && !checks {
                    let mut r = self.reduction(depth, legal);
                    if quiet {
                        let to = (m.0 >> 6 & 63) as usize;
                        r -= self.s.history[hist_index(piece)][to] as i32 * 100 / LMR_HIST.get();
                        r += 80 * !improving as i32;
                        if m == self.s.killers[ply][0] || m == self.s.killers[ply][1] {
                            r -= 100;
                        }
                    } else {
                        r /= 2;
                    }
                    r -= 100 * pv as i32;
                    reduce = (r / 100).clamp(0, depth - 2);
                }
                let mut score = -self.search(-alpha - 1, -alpha, depth - 1 - reduce, ply + 1, true, checks);
                if score > alpha && reduce > 0 {
                    score = -self.search(-alpha - 1, -alpha, depth - 1, ply + 1, true, checks);
                }
                if score > alpha && score < beta {
                    score = -self.search(-beta, -alpha, depth - 1, ply + 1, true, checks);
                }
                score
            };
            self.s.n_keys -= 1;
            self.board.unmake(m, u);
            if self.s.stop {
                break;
            }

            if score > best {
                best = score;
            }
            if score > alpha {
                alpha = score;
                best_move = m;
                bound = EXACT;
                if ply == 0 {
                    self.s.best = m;
                }
                if score >= beta {
                    bound = LOWER;
                    if quiet {
                        if self.s.killers[ply][0] != m {
                            self.s.killers[ply][1] = self.s.killers[ply][0];
                            self.s.killers[ply][0] = m;
                        }
                        let bonus = (HIST_MUL.get() * depth).min(HIST_MAX.get());
                        self.learn(m, bonus);
                        // the quiet moves tried before it were worse
                        for j in start..i {
                            let other = self.s.moves[j];
                            if self.board.sq[other.to() as usize] == EMPTY && other.flag() != EN_PASSANT && other.flag() < PROMO {
                                self.learn(other, -bonus);
                            }
                        }
                    }
                    break;
                }
            }
        }
        self.s.top = start;
        if self.s.stop {
            return 0;
        }
        if legal == 0 {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        if best_move == Move::NONE {
            best_move = tt_move;
        }
        self.tt[slot] = Entry { key: check, best: best_move, score: to_tt(best, ply) as i16, depth: depth as i8, bound };
        best
    }

    /// Late move reduction in 1/100 plies.
    fn reduction(&self, depth: i32, count: i32) -> i32 {
        LMR_BASE.get() + LN[depth.min(63) as usize] as i32 * LN[count.min(63) as usize] as i32 * 10_000 / 256 / LMR_DIV.get()
    }

    fn learn(&mut self, m: Move, bonus: i32) {
        let piece = self.board.sq[m.from() as usize];
        let h = &mut self.s.history[hist_index(piece)][(m.0 >> 6 & 63) as usize];
        *h += (bonus - *h as i32 * bonus.abs() / 16_384) as i16;
    }

    fn push_key(&mut self, key: u32) {
        self.s.keys[self.s.n_keys] = key;
        self.s.n_keys += 1;
    }

    fn quiesce(&mut self, mut alpha: i32, beta: i32, ply: usize, in_check: bool, deep: i32) -> i32 {
        self.count_node();
        if self.s.stop {
            return 0;
        }
        // in check every way out counts, at least for the first few plies
        let evade = in_check && deep < QS_CHECKS.get() && ply < MAX_PLY - 1;
        let eval = if evade { -MATE + ply as i32 } else { self.evaluate() };
        if eval >= beta || ply >= MAX_PLY - 1 {
            return eval;
        }
        alpha = alpha.max(eval);

        let start = self.s.top;
        let n = pseudo_moves(self.board, &mut self.s.moves[start..], !evade);
        let end = start + n;
        self.s.top = end;
        self.score_moves(start, n, Move::NONE, ply);

        let mut best = eval;
        for i in start..end {
            let m = self.pick(i, end);
            let us = self.board.side;
            let victim = (self.board.sq[m.to() as usize] & 7) as usize;
            let attacker = (self.board.sq[m.from() as usize] & 7) as usize;
            if !evade && m.flag() < PROMO {
                let gain = VALUE[victim.max(PAWN as usize)];
                if eval + gain + QS_MARGIN.get() <= alpha {
                    continue;
                }
                // a more valuable piece taking a defended one loses material
                if VALUE[attacker] > gain + 50 && attacked(self.board, m.to(), us ^ 1) {
                    continue;
                }
            }
            let u = self.board.make(m);
            if left_in_check(self.board, m, in_check) {
                self.board.unmake(m, u);
                continue;
            }
            let checks = gave_check(self.board, m);
            let score = -self.quiesce(-beta, -alpha, ply + 1, checks, deep + 1);
            self.board.unmake(m, u);
            if self.s.stop {
                break;
            }
            best = best.max(score);
            alpha = alpha.max(score);
            if alpha >= beta {
                break;
            }
        }
        self.s.top = start;
        best
    }
}

fn hist_index(piece: u8) -> usize {
    ((piece >> 3) * 6 + (piece & 7) - 1) as usize
}

fn to_tt(score: i32, ply: usize) -> i32 {
    if score > MATE_BOUND {
        score + ply as i32
    } else if score < -MATE_BOUND {
        score - ply as i32
    } else {
        score
    }
}

fn from_tt(score: i32, ply: usize) -> i32 {
    if score > MATE_BOUND {
        score - ply as i32
    } else if score < -MATE_BOUND {
        score + ply as i32
    } else {
        score
    }
}
