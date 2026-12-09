use crate::movegen::see_ge;
use crate::position::*;

const MAX_HISTORY: i32 = 16384;
/// 12 pieces * 64 squares
const PIECE_TO: usize = 768;
const CORR_SIZE: usize = 16384;

/// All the move-ordering statistics one thread learns.
pub struct History {
    main: Box<[[[i16; 64]; 64]; 2]>,
    capture: Box<[[i16; 8]; PIECE_TO]>,
    continuation: Vec<i16>,
    counter: Box<[Move; PIECE_TO]>,
    correction: Box<[[i32; CORR_SIZE]; 2]>,
}

#[inline]
pub(crate) fn piece_to(pos: &Position, m: Move) -> usize {
    (pos.side_to_move.idx() * 6 + m.piece() as usize) * 64 + m.to_sq() as usize
}

/// Moves the entry towards the bonus, saturating at +/- MAX_HISTORY.
#[inline]
fn apply(entry: &mut i16, bonus: i32) {
    let v = *entry as i32;
    *entry = (v + bonus - v * bonus.abs() / MAX_HISTORY) as i16;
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
            main: Box::new([[[0; 64]; 64]; 2]),
            capture: Box::new([[0; 8]; PIECE_TO]),
            continuation: vec![0; PIECE_TO * PIECE_TO],
            counter: Box::new([Move::NULL; PIECE_TO]),
            correction: Box::new([[0; CORR_SIZE]; 2]),
        }
    }

    /// Combined quiet-move score. `prev` holds the piece-to indices of the
    /// moves one and two plies back.
    #[inline]
    pub(crate) fn quiet(&self, pos: &Position, m: Move, prev: [Option<usize>; 2]) -> i32 {
        let mut score = self.main[pos.side_to_move.idx()][m.from_sq() as usize][m.to_sq() as usize] as i32;
        let pt = piece_to(pos, m);
        for p in prev.into_iter().flatten() {
            score += self.continuation[p * PIECE_TO + pt] as i32;
        }
        score
    }

    pub(crate) fn update_quiet(&mut self, pos: &Position, m: Move, prev: [Option<usize>; 2], bonus: i32) {
        apply(&mut self.main[pos.side_to_move.idx()][m.from_sq() as usize][m.to_sq() as usize], bonus);
        let pt = piece_to(pos, m);
        for p in prev.into_iter().flatten() {
            apply(&mut self.continuation[p * PIECE_TO + pt], bonus);
        }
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

    /// Static eval nudged by how far off it has been for this pawn structure.
    pub(crate) fn corrected_eval(&self, pos: &Position, raw: i32) -> i32 {
        raw + self.correction[pos.side_to_move.idx()][pawn_index(pos)] / 16
    }

    pub(crate) fn update_correction(&mut self, pos: &Position, diff: i32, depth: i32) {
        let bonus = (diff * depth / 8).clamp(-256, 256);
        let e = &mut self.correction[pos.side_to_move.idx()][pawn_index(pos)];
        *e += bonus - *e * bonus.abs() / 1024;
    }
}

const TT_MOVE: i32 = 1 << 30;
const GOOD_CAPTURE: i32 = 1 << 24;
const KILLER_1: i32 = 1 << 22;
const KILLER_2: i32 = KILLER_1 - 1;
const COUNTER: i32 = KILLER_1 - 2;
const BAD_CAPTURE: i32 = -(1 << 24);

/// Scores every move once, then picks the best remaining one on demand, so a
/// node that cuts off early never sorts the rest.
pub(crate) struct MovePicker {
    moves: [Move; MAX_MOVES],
    scores: [i32; MAX_MOVES],
    len: usize,
    next: usize,
}

impl MovePicker {
    pub(crate) fn new(
        pos: &Position,
        list: &[Move],
        tt_move: u16,
        killers: [Move; 2],
        history: &History,
        prev: [Option<usize>; 2],
    ) -> Self {
        let mut picker = MovePicker { moves: [Move::NULL; MAX_MOVES], scores: [0; MAX_MOVES], len: list.len(), next: 0 };
        let counter = history.counter(prev[0]);
        for (i, &m) in list.iter().enumerate() {
            let flag = m.flag();
            picker.moves[i] = m;
            picker.scores[i] = if m.0 as u16 == tt_move {
                TT_MOVE
            } else if flag.is_capture() || flag == MoveFlag::PromoQ {
                let victim = if flag.is_capture() { piece_value(m.captured()) } else { 0 };
                let order = victim * 16 + history.capture(pos, m) / 8;
                let good = !flag.is_promotion() || flag.promo_piece() == PieceType::Queen;
                if good && see_ge(pos, m, -50) {
                    GOOD_CAPTURE + order
                } else {
                    BAD_CAPTURE + order
                }
            } else if flag.is_promotion() {
                BAD_CAPTURE
            } else if m == killers[0] {
                KILLER_1
            } else if m == killers[1] {
                KILLER_2
            } else if m == counter {
                COUNTER
            } else {
                history.quiet(pos, m, prev)
            };
        }
        picker
    }

    pub(crate) fn next(&mut self) -> Option<Move> {
        if self.next >= self.len {
            return None;
        }
        let mut best = self.next;
        for i in self.next + 1..self.len {
            if self.scores[i] > self.scores[best] {
                best = i;
            }
        }
        self.moves.swap(self.next, best);
        self.scores.swap(self.next, best);
        self.next += 1;
        Some(self.moves[self.next - 1])
    }
}
