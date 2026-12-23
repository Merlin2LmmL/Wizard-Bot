//! What the search has learned about moves, and about the evaluation's errors.
//!
//! The move statistics are one logistic regression that learns while searching:
//! every table holds a part of the log-odds that a move turns out best, and all
//! parts move together towards what happened. A move's score is their sum.
//!
//! Everything here can be shared by several threads. They overwrite each
//! other's updates now and then, which does no harm to averages.

use super::params::*;
use super::PAWN;
use crate::bitboard::*;
use crate::movegen::CheckSquares;
use crate::position::*;
use std::sync::atomic::{AtomicI16, AtomicI32, Ordering::Relaxed};

/// 1.0 in log-odds.
pub const UNIT: i32 = 1024;
const LIMIT: i32 = 16 * UNIT;

/// One learned number.
#[derive(Default)]
struct Part(AtomicI16);

impl Part {
    #[inline(always)]
    fn get(&self) -> i32 {
        self.0.load(Relaxed) as i32
    }

    #[inline(always)]
    fn add(&self, step: i32) {
        self.0.store((self.get() + step).clamp(-LIMIT, LIMIT) as i16, Relaxed);
    }
}

fn parts(len: usize) -> Vec<Part> {
    crate::memory::big_table(len, Part::default)
}

/// A learned number that knows how much it has seen: the more, the less a
/// single case changes it.
#[derive(Default)]
struct Seasoned(AtomicI32);

/// Cases that are counted.
const MOST_SEEN: i32 = 255;

impl Seasoned {
    #[inline(always)]
    fn get(&self) -> i32 {
        self.0.load(Relaxed) as i16 as i32
    }

    #[inline(always)]
    fn add(&self, step: i32) {
        let old = self.0.load(Relaxed);
        let (value, seen) = (old as i16 as i32, old >> 16);
        let step = step * 1024 / (1024 + seen.min(LEARN_SEEN()) * LEARN_SETTLE());
        let value = (value + step).clamp(-LIMIT, LIMIT);
        self.0.store((seen + 1).min(MOST_SEEN) << 16 | value & 0xFFFF, Relaxed);
    }
}

fn seasoned(len: usize) -> Vec<Seasoned> {
    crate::memory::big_table(len, Seasoned::default)
}

/// A move by color, piece and target square, for what follows on it.
pub type Trace = usize;
pub const NO_TRACE: Trace = 768;
/// How many earlier moves a move is seen in connection with.
pub const MEMORY: usize = 3;
/// How many plies back the moves are that share one table.
pub const FAR: [usize; 2] = [4, 6];
/// Pawn structures told apart.
const STRUCTURES: usize = 1024;
/// Plies from the root on with statistics of their own.
const NEAR: usize = 4;

#[inline(always)]
pub fn trace(color: Color, m: Move) -> Trace {
    (color.idx() * 6 + m.piece() as usize) * TARGETS / 6 + m.to_sq() as usize
}

/// Pieces of one color times squares.
const TARGETS: usize = 6 * 64;

#[inline(always)]
fn target(m: Move) -> usize {
    m.piece() as usize * 64 + m.to_sq() as usize
}

/// For every piece type the squares where an enemy piece worth less attacks.
fn dangers(pos: &Position, them: Color) -> [Bitboard; 6] {
    let pieces = &pos.pieces[them.idx()];
    let all = |mut from: Bitboard, attacks: &dyn Fn(u8) -> Bitboard| {
        let mut reached = 0;
        while from != 0 {
            reached |= attacks(pop_lsb(&mut from));
        }
        reached
    };
    let pawns = all_pawn_attacks(pieces[PieceType::Pawn as usize], them);
    let minors = pawns
        | all(pieces[PieceType::Knight as usize], &knight_attacks)
        | all(pieces[PieceType::Bishop as usize], &|s| bishop_attacks(s, pos.occ_all));
    let rooks = minors | all(pieces[PieceType::Rook as usize], &|s| rook_attacks(s, pos.occ_all));
    [0, pawns, pawns, minors, rooks, 0]
}

/// How many pieces the side to move could lose to cheaper ones.
pub fn attacked_pieces(pos: &Position) -> i32 {
    let us = pos.side_to_move;
    let dangers = dangers(pos, us.opponent());
    (1..5).map(|pt| (pos.pieces[us.idx()][pt] & dangers[pt]).count_ones() as i32).sum()
}

fn all_pawn_attacks(pawns: Bitboard, color: Color) -> Bitboard {
    let (left, right) = (pawns & !FILE_A, pawns & !(FILE_A << 7));
    match color {
        Color::White => left << 7 | right << 9,
        Color::Black => left >> 9 | right >> 7,
    }
}

/// The circumstances of the moves in a node.
#[derive(Clone, Default)]
pub struct Context {
    pub side: usize,
    dangers: [Bitboard; 6],
    checks: [Bitboard; 6],
    /// The last moves, latest first.
    before: [Trace; MEMORY],
    far: [Trace; FAR.len()],
    structure: usize,
    ply: usize,
}

impl Context {
    pub fn new(pos: &Position, checks: &CheckSquares, ply: usize, back: impl Fn(usize) -> Trace) -> Self {
        let us = pos.side_to_move;
        let pawn = PieceType::Pawn as usize;
        Context {
            side: us.idx(),
            dangers: dangers(pos, us.opponent()),
            checks: checks.direct,
            before: std::array::from_fn(|i| back(i + 1)),
            far: FAR.map(back),
            structure: slot(&[pos.pieces[0][pawn], pos.pieces[1][pawn]]) % STRUCTURES,
            ply,
        }
    }

    /// Only good for captures.
    pub fn of_captures(pos: &Position) -> Self {
        Context { side: pos.side_to_move.idx(), before: [NO_TRACE; MEMORY], far: [NO_TRACE; FAR.len()], ..Context::default() }
    }

    /// Whether the moved piece itself will attack the king.
    #[inline(always)]
    pub fn gives_check(&self, m: Move) -> bool {
        self.checks[m.piece() as usize] >> m.to_sq() & 1 != 0
    }

    /// Whether the move leaves a square where a cheaper piece attacks, and
    /// whether it goes to one.
    #[inline(always)]
    pub fn danger(&self, m: Move) -> (bool, bool) {
        let squares = self.dangers[m.piece() as usize];
        (squares >> m.from_sq() & 1 != 0, squares >> m.to_sq() & 1 != 0)
    }
}

/// Takes and captured pieces: color and piece, square, victim (or none).
const CAPTURES: usize = 12 * 64 * 7;

pub struct History {
    /// By color, danger on both squares, and both squares.
    squares: Vec<Seasoned>,
    /// By color, piece and target.
    pieces: Vec<Seasoned>,
    /// The same after each of the earlier moves.
    after: [Vec<Seasoned>; MEMORY],
    /// The same after both of the moves further back.
    far: Vec<Seasoned>,
    /// By pawn structure, color, piece and target.
    structures: Vec<Seasoned>,
    /// By ply and both squares, for this search only.
    near: Vec<Seasoned>,
    captures: Vec<Seasoned>,
    /// By color and both squares, what the move does to the evaluation on
    /// average, in 1/8 units.
    gains: Vec<Part>,
    /// 1 / (1 + exp(-x)) for x from -8 to 8.
    sigmoid: [i16; 512],
}

impl History {
    pub fn new() -> Self {
        History {
            squares: seasoned(2 * 4 * 4096),
            pieces: seasoned(2 * TARGETS),
            after: std::array::from_fn(|_| seasoned((NO_TRACE + 1) * TARGETS)),
            far: seasoned((NO_TRACE + 1) * TARGETS),
            structures: seasoned(STRUCTURES * 2 * TARGETS),
            near: seasoned(NEAR * 4096),
            captures: seasoned(CAPTURES),
            gains: parts(2 * 4096),
            sigmoid: std::array::from_fn(|i| {
                let odds = (i as f64 - 255.5) / 32.0;
                (1024.0 / (1.0 + (-odds).exp())).round() as i16
            }),
        }
    }

    /// The probability that belongs to log-odds, in 1/1024.
    #[inline]
    fn probability(&self, odds: i32) -> i32 {
        self.sigmoid[((odds >> 5) + 256).clamp(0, 511) as usize] as i32
    }

    #[inline(always)]
    fn squares(&self, context: &Context, m: Move) -> &Seasoned {
        let (from, to) = context.danger(m);
        &self.squares[(context.side * 4 + from as usize * 2 + to as usize) * 4096 + (m.0 as usize & 0xFFF)]
    }

    #[inline(always)]
    fn pieces(&self, context: &Context, m: Move) -> &Seasoned {
        &self.pieces[context.side * TARGETS + target(m)]
    }

    #[inline(always)]
    fn after(&self, context: &Context, m: Move) -> [&Seasoned; MEMORY] {
        std::array::from_fn(|i| &self.after[i][context.before[i] * TARGETS + target(m)])
    }

    #[inline(always)]
    fn far(&self, context: &Context, m: Move) -> [&Seasoned; FAR.len()] {
        context.far.map(|before| &self.far[before * TARGETS + target(m)])
    }

    #[inline(always)]
    fn structure(&self, context: &Context, m: Move) -> &Seasoned {
        &self.structures[(context.structure * 2 + context.side) * TARGETS + target(m)]
    }

    #[inline(always)]
    fn near(&self, context: &Context, m: Move) -> &Seasoned {
        &self.near[context.ply * 4096 + (m.0 as usize & 0xFFF)]
    }

    /// What was learned near the root doesn't hold for the next search.
    pub fn forget_near(&self) {
        for part in &self.near {
            part.0.store(0, Relaxed);
        }
    }

    /// Log-odds of a quiet move.
    #[inline(always)]
    pub fn quiet_odds(&self, context: &Context, m: Move) -> i32 {
        let (from, to) = context.danger(m);
        let prior = from as i32 * ODDS_ESCAPE() - to as i32 * ODDS_HANGING() + context.gives_check(m) as i32 * ODDS_CHECK()
            + if ODDS_GAIN() != 0 { (self.gain(context.side, m).get() / 8 + ODDS_TEMPO()) * ODDS_GAIN() / PAWN } else { 0 };
        prior
            + self.squares(context, m).get()
            + self.pieces(context, m).get()
            + self.after(context, m).iter().map(|p| p.get()).sum::<i32>()
            + if LEARN_FAR() != 0 { self.far(context, m).iter().map(|p| p.get()).sum() } else { 0 }
            + if LEARN_STRUCTURE() != 0 { self.structure(context, m).get() } else { 0 }
            + if LEARN_NEAR() != 0 && context.ply < NEAR { self.near(context, m).get() } else { 0 }
    }

    #[inline(always)]
    fn gain(&self, side: usize, m: Move) -> &Part {
        &self.gains[side * 4096 + (m.0 as usize & 0xFFF)]
    }

    /// The evaluation went up by this much for the side that moved.
    pub fn learn_gain(&self, side: usize, m: Move, gained: i32) {
        let average = self.gain(side, m);
        average.add((8 * gained.clamp(-2 * PAWN, 2 * PAWN) - average.get()) / 16);
    }

    #[inline(always)]
    fn capture(&self, side: usize, m: Move) -> &Seasoned {
        &self.captures[((side * 6 + m.piece() as usize) * 64 + m.to_sq() as usize) * 7 + m.captured() as usize]
    }

    #[inline(always)]
    pub fn capture_odds(&self, side: usize, m: Move) -> i32 {
        self.capture(side, m).get()
    }

    /// How far a node of this depth moves the odds at most.
    fn rate(depth: i32) -> i32 {
        (LEARN_BASE() + LEARN_DEPTH() * depth).min(LEARN_MAX())
    }

    pub fn learn_quiet(&self, context: &Context, m: Move, good: bool, depth: i32) {
        self.learn_quiet_by(context, m, good, depth, 1024);
    }

    /// `weight`: how much of the usual step, in 1/1024.
    pub fn learn_quiet_by(&self, context: &Context, m: Move, good: bool, depth: i32, weight: i32) {
        let expected = self.probability(self.quiet_odds(context, m) - ODDS_AGAINST());
        let (rate, right) = (Self::rate(depth) * weight / 1024, good as i32 * 1024);
        let step = rate * (right - expected) / 1024;
        // Between learning what the others missed and learning as if there
        // were no others.
        let step_of = |part: &Seasoned| {
            if LEARN_ALONE() == 0 {
                return step;
            }
            let alone = rate * (right - self.probability(part.get() * LEARN_SPREAD() / 1024)) / 1024;
            step + (alone - step) * LEARN_ALONE() / 1024
        };
        for part in [self.squares(context, m), self.pieces(context, m)] {
            part.add(step_of(part) / 2);
        }
        for part in self.after(context, m) {
            part.add(step_of(part));
        }
        if LEARN_FAR() != 0 {
            for part in self.far(context, m) {
                part.add(step_of(part) * LEARN_FAR() / 1024);
            }
        }
        if LEARN_STRUCTURE() != 0 {
            let part = self.structure(context, m);
            part.add(step_of(part) * LEARN_STRUCTURE() / 1024);
        }
        if LEARN_NEAR() != 0 && context.ply < NEAR {
            let part = self.near(context, m);
            part.add(step_of(part) * LEARN_NEAR() / 1024);
        }
    }

    pub fn learn_capture(&self, side: usize, m: Move, good: bool, depth: i32) {
        let part = self.capture(side, m);
        let expected = self.probability(part.get());
        part.add(Self::rate(depth) * (good as i32 * 1024 - expected) / 1024);
    }
}

const SLOTS: usize = 1 << 14;
/// Corrections are kept in fractions of the evaluation's units.
const FINE: i32 = 8;

/// Learns by how much the static evaluation misses what the search finds in
/// similar positions: with the same pawns, with the same pieces of one side,
/// after the same move, and in general.
pub struct Corrections {
    /// For each side to move.
    parts: Vec<Part>,
}

/// Where a position's corrections are, and how many of the places count.
#[derive(Clone, Copy)]
pub struct Similar([usize; 8], usize);

fn slot(boards: &[Bitboard]) -> usize {
    const FACTORS: [u64; 5] =
        [0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F, 0x1656_67B1_9E37_79F9, 0xD6E8_FEB8_6659_FD93, 0xA076_1D64_78BD_642F];
    let mixed = boards.iter().zip(FACTORS).fold(0u64, |h, (&b, f)| h ^ (b ^ b >> 32).wrapping_mul(f));
    (mixed.wrapping_mul(FACTORS[0]) >> (64 - SLOTS.ilog2())) as usize
}

/// Where the corrections by a single move begin, and those after them.
const BY_MOVE: usize = 3 * SLOTS;
const BY_MORE: usize = BY_MOVE + NO_TRACE + 2;

impl Similar {
    /// `back`: the move made that many plies ago.
    #[inline]
    pub fn new(pos: &Position, back: impl Fn(usize) -> Trace) -> Self {
        let pawn = PieceType::Pawn as usize;
        let [white, black] = &pos.pieces;
        let side = pos.side_to_move.idx();
        let last = back(1);
        let mut at = Similar([0; 8], 5);
        at.0[..5].copy_from_slice(&[
            2 * slot(&[white[pawn], black[pawn]]) + side,
            2 * (SLOTS + slot(&white[1..])) + side,
            2 * (2 * SLOTS + slot(&black[1..])) + side,
            2 * (BY_MOVE + last) + side,
            2 * (BY_MOVE + NO_TRACE + 1) + side,
        ]);
        let mut more = |table: usize, slot: usize| {
            at.0[at.1] = 2 * (BY_MORE + table * SLOTS + slot) + side;
            at.1 += 1;
        };
        // after the same two moves
        for (i, distance) in [2, 4].into_iter().enumerate() {
            if CORR_MORE() >> i & 1 != 0 && last != NO_TRACE {
                more(i, slot(&[(last * (NO_TRACE + 1) + back(distance)) as u64]));
            }
        }
        if CORR_MORE() & 4 != 0 {
            more(2, slot(&[white[1], black[1], white[2], black[2]]));
        }
        at
    }

    #[inline(always)]
    fn places(&self) -> &[usize] {
        &self.0[..self.1]
    }
}

impl Corrections {
    pub fn new() -> Self {
        Corrections { parts: parts(2 * (BY_MORE + 3 * SLOTS)) }
    }

    #[inline(always)]
    fn sum(&self, at: &Similar) -> i32 {
        at.places().iter().map(|&i| self.parts[i].get()).sum()
    }

    #[inline]
    pub fn get(&self, at: &Similar) -> i32 {
        self.sum(at) * CORR_WEIGHT() / (100 * FINE)
    }

    /// The search came to `score` where the evaluation without corrections
    /// said `eval`.
    pub fn learn(&self, at: &Similar, eval: i32, score: i32, depth: i32) {
        let error = ((score - eval) * FINE - self.sum(at)).clamp(-CORR_CLIP() * FINE, CORR_CLIP() * FINE);
        let step = error * (CORR_RATE() * depth).min(CORR_MAX()) / 1024;
        for &i in at.places() {
            self.parts[i].add(step);
        }
    }
}
