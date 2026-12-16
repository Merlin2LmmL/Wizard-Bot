use crate::bitboard::*;
use crate::movegen::{compute_checking_squares, see_ge};
use super::params::{CAP_ORD_W, CONT1_W, CONT2_W, CONT4_W, CORR_CONT_DIV, CORR_PAWN_DIV, CORR_PIECE_DIV, LOW_PLY_W, ORD_CHECK, ORD_THREAT, PAWN_HIST_W, THREAT_HIST};
use std::mem::MaybeUninit;
use crate::position::*;

const MAX_HISTORY: i32 = 16384;
/// 12 pieces * 64 squares
const PIECE_TO: usize = 768;
const CORR_SIZE: usize = 16384;
const PAWN_HIST: usize = 512;
/// Piece-to of the moves 1, 2 and 4 plies back feed the quiet history.
pub(crate) const PREV_PLIES: usize = 3;
/// Plies near the root that keep their own from-to history.
pub(crate) const LOW_PLIES: usize = 4;

/// All the move-ordering statistics one thread learns.
pub struct History {
    /// [color][from attacked, to attacked][from][to]
    main: Box<[[[[i16; 64]; 64]; 4]; 2]>,
    capture: Box<[[i16; 8]; PIECE_TO]>,
    /// [ply distance 1, 2, 4][previous piece-to][piece-to]
    continuation: Vec<i16>,
    counter: Box<[Move; PIECE_TO]>,
    /// Indexed by pawn structure and piece-to, for quiet moves.
    pawn: Vec<i16>,
    /// Indexed by pawn structure, white pieces and black pieces.
    correction: Box<[[[i32; CORR_SIZE]; 2]; 3]>,
    /// Eval correction keyed by the last two moves (piece-to two plies
    /// back, piece-to one ply back).
    cont_correction: Vec<i32>,
    /// [ply][from][to] for the first few plies, cleared every search: the
    /// moves that matter close to the root differ from the tree average.
    low_ply: Box<[[[i16; 64]; 64]; LOW_PLIES]>,
}

#[inline]
pub(crate) fn piece_to(pos: &Position, m: Move) -> usize {
    (pos.side_to_move.idx() * 6 + m.piece() as usize) * 64 + m.to_sq() as usize
}

#[inline]
fn piece_index(pos: &Position, color: usize) -> usize {
    let p = &pos.pieces[color];
    let h = p[PieceType::Knight as usize].wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ p[PieceType::Bishop as usize].wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ p[PieceType::Rook as usize].wrapping_mul(0x1656_67B1_9E37_79F9)
        ^ p[PieceType::Queen as usize].wrapping_mul(0x27D4_EB2F_1656_67C5)
        ^ p[PieceType::King as usize].wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    (h >> 50) as usize
}

fn correction_indices(pos: &Position) -> [usize; 3] {
    [pawn_index(pos), piece_index(pos, 0), piece_index(pos, 1)]
}

/// Moves the entry towards the bonus, saturating at +/- MAX_HISTORY.
#[inline]
fn apply(entry: &mut i16, bonus: i32) {
    let v = *entry as i32;
    *entry = (v + bonus - v * bonus.abs() / MAX_HISTORY) as i16;
}

/// Which of the four main-history tables a quiet move uses: whether it
/// leaves an attacked square and whether it lands on one.
#[inline]
fn threat_bucket(threats: Bitboard, m: Move) -> usize {
    ((threats >> m.from_sq()) & 1) as usize * 2 + ((threats >> m.to_sq()) & 1) as usize
}

/// Every square the opponent attacks, or 0 while the threat-aware history
/// is switched off.
pub(crate) fn quiet_threats(pos: &Position) -> Bitboard {
    if THREAT_HIST.get() == 0 {
        return 0;
    }
    let them = pos.side_to_move.opponent();
    let p = &pos.pieces[them.idx()];
    let occ = pos.occ_all;
    attacks_from(p[PieceType::Pawn as usize], |s| pawn_attacks(them == Color::White, s))
        | attacks_from(p[PieceType::Knight as usize], knight_attacks)
        | attacks_from(p[PieceType::Bishop as usize] | p[PieceType::Queen as usize], |s| bishop_attacks(s, occ))
        | attacks_from(p[PieceType::Rook as usize] | p[PieceType::Queen as usize], |s| rook_attacks(s, occ))
        | attacks_from(p[PieceType::King as usize], king_attacks)
}

#[inline]
fn pawn_index(pos: &Position) -> usize {
    let w = pos.pieces[0][PieceType::Pawn as usize].wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let b = pos.pieces[1][PieceType::Pawn as usize].wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    ((w ^ b) >> 50) as usize
}

impl History {
    pub fn new() -> Self {
        History {
            main: Box::new([[[[0; 64]; 64]; 4]; 2]),
            capture: Box::new([[0; 8]; PIECE_TO]),
            continuation: vec![0; PREV_PLIES * PIECE_TO * PIECE_TO],
            counter: Box::new([Move::NULL; PIECE_TO]),
            pawn: vec![0; PAWN_HIST * PIECE_TO],
            correction: Box::new([[[0; CORR_SIZE]; 2]; 3]),
            cont_correction: vec![0; PIECE_TO * PIECE_TO],
            low_ply: Box::new([[[0; 64]; 64]; LOW_PLIES]),
        }
    }

    #[inline]
    fn cont_index(i: usize, prev: usize, pt: usize) -> usize {
        (i * PIECE_TO + prev) * PIECE_TO + pt
    }

    /// Combined quiet-move score. `prev` holds the piece-to indices of the
    /// moves one, two and four plies back, `threats` the squares the
    /// opponent attacks (0 when the threat-aware history is off).
    #[inline]
    pub(crate) fn quiet(&self, pos: &Position, m: Move, prev: [Option<usize>; PREV_PLIES], threats: Bitboard) -> i32 {
        let mut score = self.main[pos.side_to_move.idx()][threat_bucket(threats, m)][m.from_sq() as usize][m.to_sq() as usize] as i32;
        let pt = piece_to(pos, m);
        let weights = [CONT1_W.get(), CONT2_W.get(), CONT4_W.get()];
        for (i, p) in prev.into_iter().enumerate() {
            if let Some(p) = p {
                score += self.continuation[Self::cont_index(i, p, pt)] as i32 * weights[i] / 16;
            }
        }
        score + self.pawn[pawn_index(pos) % PAWN_HIST * PIECE_TO + pt] as i32 * PAWN_HIST_W.get() / 16
    }

    /// Plain from-to history only (used to rate the opponent's last move).
    pub(crate) fn update_main(&mut self, color: usize, m: Move, threats: Bitboard, bonus: i32) {
        apply(&mut self.main[color][threat_bucket(threats, m)][m.from_sq() as usize][m.to_sq() as usize], bonus);
    }

    pub(crate) fn update_quiet(&mut self, pos: &Position, m: Move, prev: [Option<usize>; PREV_PLIES], threats: Bitboard, bonus: i32) {
        apply(&mut self.main[pos.side_to_move.idx()][threat_bucket(threats, m)][m.from_sq() as usize][m.to_sq() as usize], bonus);
        let pt = piece_to(pos, m);
        for (i, p) in prev.into_iter().enumerate() {
            if let Some(p) = p {
                apply(&mut self.continuation[Self::cont_index(i, p, pt)], bonus);
            }
        }
        apply(&mut self.pawn[pawn_index(pos) % PAWN_HIST * PIECE_TO + pt], bonus);
    }

    /// Continuation entries only, for a move whose reduced search failed high.
    pub(crate) fn update_continuation(&mut self, prev: [Option<usize>; PREV_PLIES], pt: usize, bonus: i32) {
        for (i, p) in prev.into_iter().enumerate() {
            if let Some(p) = p {
                apply(&mut self.continuation[Self::cont_index(i, p, pt)], bonus);
            }
        }
    }

    pub(crate) fn low_ply(&self, ply: usize, m: Move) -> i32 {
        self.low_ply[ply][m.from_sq() as usize][m.to_sq() as usize] as i32
    }

    pub(crate) fn update_low_ply(&mut self, ply: usize, m: Move, bonus: i32) {
        apply(&mut self.low_ply[ply][m.from_sq() as usize][m.to_sq() as usize], bonus);
    }

    pub(crate) fn clear_low_ply(&mut self) {
        self.low_ply.iter_mut().for_each(|t| *t = [[0; 64]; 64]);
    }

    #[inline]
    pub(crate) fn capture(&self, pos: &Position, m: Move) -> i32 {
        self.capture[piece_to(pos, m)][m.captured() as usize] as i32
    }

    pub(crate) fn update_capture(&mut self, pos: &Position, m: Move, bonus: i32) {
        apply(&mut self.capture[piece_to(pos, m)][m.captured() as usize], bonus);
    }

    pub(crate) fn counter(&self, prev: Option<usize>) -> Move {
        prev.map_or(Move::NULL, |p| self.counter[p])
    }

    pub(crate) fn set_counter(&mut self, prev: Option<usize>, m: Move) {
        if let Some(p) = prev {
            self.counter[p] = m;
        }
    }

    /// Static eval nudged by how far off it has been in similar positions.
    /// `last_moves` is the piece-to of the moves two plies and one ply back.
    pub(crate) fn corrected_eval(&self, pos: &Position, raw: i32, last_moves: Option<(usize, usize)>) -> i32 {
        let stm = pos.side_to_move.idx();
        let [pawns, white, black] = correction_indices(pos);
        let c = &self.correction;
        let mut eval = raw + c[0][stm][pawns] / CORR_PAWN_DIV.get() + (c[1][stm][white] + c[2][stm][black]) / CORR_PIECE_DIV.get();
        if let Some((a, b)) = last_moves {
            if CORR_CONT_DIV.get() != 0 {
                eval += self.cont_correction[a * PIECE_TO + b] / CORR_CONT_DIV.get();
            }
        }
        eval
    }

    pub(crate) fn update_correction(&mut self, pos: &Position, diff: i32, depth: i32, last_moves: Option<(usize, usize)>) {
        let bonus = (diff * depth / 8).clamp(-256, 256);
        let stm = pos.side_to_move.idx();
        for (table, index) in self.correction.iter_mut().zip(correction_indices(pos)) {
            let e = &mut table[stm][index];
            *e += bonus - *e * bonus.abs() / 1024;
        }
        if let Some((a, b)) = last_moves {
            if CORR_CONT_DIV.get() != 0 {
                let e = &mut self.cont_correction[a * PIECE_TO + b];
                *e += bonus - *e * bonus.abs() / 1024;
            }
        }
    }
}

const GOOD_CAPTURE: i32 = 1 << 24;
const KILLER_1: i32 = 1 << 22;
const KILLER_2: i32 = KILLER_1 - 1;
const COUNTER: i32 = KILLER_1 - 2;
const BAD_CAPTURE: i32 = -(1 << 24);
/// Ordering bonus for moving a piece out of reach of a cheaper attacker
/// (and the same penalty for moving it into reach of one), by piece type.
const THREAT_VALUE: [i32; 6] = [0, 8192, 8192, 12288, 16384, 0];

fn attacks_from(mut pieces: Bitboard, attacks: impl Fn(u8) -> Bitboard) -> Bitboard {
    let mut all = 0;
    while pieces != 0 {
        all |= attacks(pop_lsb(&mut pieces));
    }
    all
}

/// Squares the opponent attacks with pawns, with pawns or minors, and with
/// anything up to a rook.
fn enemy_threats(pos: &Position) -> [Bitboard; 3] {
    let them = pos.side_to_move.opponent();
    let p = &pos.pieces[them.idx()];
    let occ = pos.occ_all;
    let pawns = attacks_from(p[PieceType::Pawn as usize], |s| pawn_attacks(them == Color::White, s));
    let minors = pawns
        | attacks_from(p[PieceType::Knight as usize], knight_attacks)
        | attacks_from(p[PieceType::Bishop as usize], |s| bishop_attacks(s, occ));
    let rooks = minors | attacks_from(p[PieceType::Rook as usize], |s| rook_attacks(s, occ));
    [pawns, minors, rooks]
}

/// Picks the best remaining move on demand, so a node that cuts off early
/// never scores (or sorts) the rest. The TT move is handed out before any
/// scoring happens.
pub(crate) struct MovePicker<'a> {
    moves: &'a mut [Move],
    scores: [MaybeUninit<i32>; MAX_MOVES],
    tt_move: u16,
    killers: [Move; 2],
    prev: [Option<usize>; PREV_PLIES],
    threats: Bitboard,
    /// Distance from the root, for the low-ply history.
    ply: usize,
    next: usize,
    scored: bool,
}

impl<'a> MovePicker<'a> {
    pub(crate) fn new(moves: &'a mut [Move], tt_move: u16, killers: [Move; 2], prev: [Option<usize>; PREV_PLIES], threats: Bitboard, ply: usize) -> Self {
        MovePicker {
            moves,
            scores: [MaybeUninit::uninit(); MAX_MOVES],
            tt_move,
            killers,
            prev,
            threats,
            ply,
            next: 0,
            scored: false,
        }
    }

    fn score_rest(&mut self, pos: &Position, history: &History) {
        let counter = history.counter(self.prev[0]);
        let threat_w = ORD_THREAT.get();
        let threats = if threat_w != 0 { enemy_threats(pos) } else { [0; 3] };
        let check_bonus = ORD_CHECK.get();
        let check_squares = if check_bonus != 0 { Some(compute_checking_squares(pos, pos.side_to_move)) } else { None };
        let cap_w = CAP_ORD_W.get();
        let low_ply_w = if self.ply < LOW_PLIES { LOW_PLY_W.get() } else { 0 };
        for i in self.next..self.moves.len() {
            let m = self.moves[i];
            let flag = m.flag();
            let score = if m.0 as u16 == self.tt_move {
                1 << 30
            } else if flag.is_capture() || flag == MoveFlag::PromoQ {
                let victim = if flag.is_capture() { piece_value(m.captured()) } else { 0 };
                let capture_hist = if cap_w != 0 { history.capture(pos, m) * cap_w / 16 } else { history.capture(pos, m) / 8 };
                let order = victim * 16 + capture_hist;
                let good = !flag.is_promotion() || flag.promo_piece() == PieceType::Queen;
                if good && see_ge(pos, m, -50) {
                    GOOD_CAPTURE + order
                } else {
                    BAD_CAPTURE + order
                }
            } else if flag.is_promotion() {
                BAD_CAPTURE
            } else if m == self.killers[0] {
                KILLER_1
            } else if m == self.killers[1] {
                KILLER_2
            } else if m == counter {
                COUNTER
            } else {
                let mut score = history.quiet(pos, m, self.prev, self.threats);
                if low_ply_w != 0 {
                    score += history.low_ply(self.ply, m) * low_ply_w / 16;
                }
                let piece = m.piece();
                if threat_w != 0 {
                    let danger = match piece {
                        PieceType::Knight | PieceType::Bishop => threats[0],
                        PieceType::Rook => threats[1],
                        PieceType::Queen => threats[2],
                        _ => 0,
                    };
                    let value = THREAT_VALUE[piece as usize] * threat_w / 16;
                    if danger & bit(m.from_sq()) != 0 {
                        score += value;
                    }
                    if danger & bit(m.to_sq()) != 0 {
                        score -= value;
                    }
                }
                if let Some(cs) = &check_squares {
                    let checking = match piece {
                        PieceType::Pawn => cs.pawn,
                        PieceType::Knight => cs.knight,
                        PieceType::Bishop => cs.bishop,
                        PieceType::Rook => cs.rook,
                        PieceType::Queen => cs.queen,
                        _ => 0,
                    };
                    if checking & bit(m.to_sq()) != 0 && see_ge(pos, m, -75) {
                        score += check_bonus;
                    }
                }
                score
            };
            self.scores[i] = MaybeUninit::new(score);
        }
        self.scored = true;
    }

    pub(crate) fn next(&mut self, pos: &Position, history: &History) -> Option<Move> {
        let len = self.moves.len();
        if self.next >= len {
            return None;
        }
        if !self.scored {
            if false && self.next == 0 && self.tt_move != 0 {
                if let Some(i) = self.moves.iter().position(|m| m.0 as u16 == self.tt_move) {
                    self.moves.swap(0, i);
                    self.next = 1;
                    return Some(self.moves[0]);
                }
            }
            self.score_rest(pos, history);
        }
        // SAFETY: score_rest filled every score from the first unpicked move on.
        let score = |s: &[MaybeUninit<i32>; MAX_MOVES], i: usize| unsafe { s[i].assume_init() };
        let mut best = self.next;
        for i in self.next + 1..len {
            if score(&self.scores, i) > score(&self.scores, best) {
                best = i;
            }
        }
        self.moves.swap(self.next, best);
        self.scores.swap(self.next, best);
        self.next += 1;
        Some(self.moves[self.next - 1])
    }
}
