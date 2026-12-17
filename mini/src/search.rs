//! Alpha-beta with iterative deepening. Everything lives in a caller supplied
//! buffer: stack, move lists, history and the transposition table.

use crate::board::*;
use crate::movegen::{attacked, gave_check, left_in_check, pseudo_moves};

const MAX_PLY: usize = 32;
const MOVE_STACK: usize = 1024;
const MAX_KEYS: usize = 128 + MAX_PLY;
const MATE: i32 = 30_000;
const MATE_BOUND: i32 = MATE - 100;
const VALUE: [i32; 7] = [0, 100, 320, 330, 500, 950, 10_000];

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
            let score = self.search(-MATE, MATE, depth, 0, false, in_check);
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
                20_000 + victim.max(PAWN) as i16 * 100 - (piece & 7) as i16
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
            return self.quiesce(alpha, beta, ply, in_check);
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

        let eval = if in_check { -MATE } else { self.evaluate() };
        if !pv && !in_check && beta.abs() < MATE_BOUND {
            if depth <= 3 && eval - 120 * depth >= beta {
                return eval;
            }
            if allow_null && depth >= 3 && eval >= beta && self.board.pieces[self.board.side as usize] > 0 {
                let u = self.board.make_null();
                self.push_key(0);
                let score = -self.search(-beta, -beta + 1, depth - 3 - depth / 4, ply + 1, false, false);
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
                let late = depth <= 3 && legal > 4 + 2 * depth * depth;
                let futile = depth <= 2 && eval + 150 * depth <= alpha;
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
                if depth >= 3 && legal > 3 && quiet && !in_check && !checks {
                    reduce = 1 + (legal > 10) as i32 + (depth > 6) as i32;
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
                        let h = &mut self.s.history[hist_index(piece)][(m.0 >> 6 & 63) as usize];
                        let bonus = (depth * depth).min(400) as i16;
                        *h += bonus - (*h as i32 * bonus as i32 / 16_384) as i16;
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
        self.tt[slot] = Entry { key: check, best: best_move, score: to_tt(best, ply) as i16, depth: depth as i8, bound };
        best
    }

    fn push_key(&mut self, key: u32) {
        self.s.keys[self.s.n_keys] = key;
        self.s.n_keys += 1;
    }

    fn quiesce(&mut self, mut alpha: i32, beta: i32, ply: usize, in_check: bool) -> i32 {
        self.count_node();
        if self.s.stop {
            return 0;
        }
        let eval = self.evaluate();
        if eval >= beta || ply >= MAX_PLY - 1 {
            return eval;
        }
        alpha = alpha.max(eval);

        let start = self.s.top;
        let n = pseudo_moves(self.board, &mut self.s.moves[start..], true);
        let end = start + n;
        self.s.top = end;
        self.score_moves(start, n, Move::NONE, ply);

        let mut best = eval;
        for i in start..end {
            let m = self.pick(i, end);
            let us = self.board.side;
            let victim = (self.board.sq[m.to() as usize] & 7) as usize;
            let attacker = (self.board.sq[m.from() as usize] & 7) as usize;
            if m.flag() < PROMO {
                let gain = VALUE[victim.max(PAWN as usize)];
                if eval + gain + 200 <= alpha {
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
            let score = -self.quiesce(-beta, -alpha, ply + 1, checks);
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
