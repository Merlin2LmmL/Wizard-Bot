use crate::board::*;

const KNIGHT_STEPS: [u8; 8] = [33, 31, 18, 14, 242, 238, 225, 223];
// straight first, then diagonal
const RAYS: [u8; 8] = [1, 255, 16, 240, 15, 241, 17, 239];

pub struct MoveBuf {
    pub moves: [Move; 256],
    pub len: usize,
}

impl MoveBuf {
    pub fn new() -> MoveBuf {
        MoveBuf { moves: [Move::NONE; 256], len: 0 }
    }
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

#[inline]
fn at(b: &Board, s: u8) -> u8 {
    if s & 0x88 == 0 {
        b.sq[s as usize]
    } else {
        EMPTY
    }
}

pub fn attacked(b: &Board, s: u8, by: u8) -> bool {
    let side = by << 3;
    let behind: u8 = if by == WHITE { 240 } else { 16 };
    let pawn_from = s.wrapping_add(behind);
    if at(b, pawn_from.wrapping_add(1)) == side | PAWN || at(b, pawn_from.wrapping_sub(1)) == side | PAWN {
        return true;
    }
    for d in KNIGHT_STEPS {
        if at(b, s.wrapping_add(d)) == side | KNIGHT {
            return true;
        }
    }
    for (i, &d) in RAYS.iter().enumerate() {
        let slider = if i < 4 { ROOK } else { BISHOP };
        let mut t = s.wrapping_add(d);
        if at(b, t) == side | KING {
            return true;
        }
        while t & 0x88 == 0 {
            let p = b.sq[t as usize];
            if p != EMPTY {
                if p == side | slider || p == side | QUEEN {
                    return true;
                }
                break;
            }
            t = t.wrapping_add(d);
        }
    }
    false
}

/// Whether moving a piece away from `from` could open a line to the king.
#[inline]
fn aligned(king: u8, from: u8) -> bool {
    let rank = (from >> 4) as i32 - (king >> 4) as i32;
    let file = (from & 7) as i32 - (king & 7) as i32;
    rank == 0 || file == 0 || rank == file || rank == -file
}

/// Whether the pseudo-legal move `m`, already made, left the mover's king
/// attacked. Most moves can't and are answered without looking.
#[inline]
pub fn left_in_check(b: &Board, m: Move, was_in_check: bool) -> bool {
    let us = b.side ^ 1;
    let king = b.king[us as usize];
    if !was_in_check && m.flag() != EN_PASSANT && m.to() != king && !aligned(king, m.from()) {
        return false;
    }
    attacked(b, king, b.side)
}

/// Whether the legal move `m`, already made, gives check.
#[inline]
pub fn gave_check(b: &Board, m: Move) -> bool {
    let king = b.king[b.side as usize];
    let to = m.to();
    let knight_hop = || {
        let rank = (to >> 4) as i32 - (king >> 4) as i32;
        let file = (to & 7) as i32 - (king & 7) as i32;
        b.sq[to as usize] & 7 == KNIGHT && (rank * file).abs() == 2
    };
    let special = m.flag() == EN_PASSANT || m.flag() == CASTLE;
    (special || aligned(king, m.from()) || aligned(king, to) || knight_hop()) && b.in_check()
}

/// Pseudo-legal moves (the own king may be left in check). With `noisy` only
/// captures and promotions to a queen.
pub fn pseudo_moves(b: &Board, out: &mut [Move], noisy: bool) -> usize {
    let mut n = 0;
    let mut push = |m: Move| {
        if n < out.len() {
            out[n] = m;
            n += 1;
        }
    };
    let us = b.side;
    let them = us ^ 1;
    let mut from = 0u8;
    while from < 0x78 {
        let p = b.sq[from as usize];
        if p != EMPTY && p >> 3 == us {
            let enemy = |q: u8| q != EMPTY && q >> 3 == them;
            match p & 7 {
                PAWN => {
                    let (up, start, last): (u8, u8, u8) = if us == WHITE { (16, 1, 7) } else { (240, 6, 0) };
                    let one = from.wrapping_add(up);
                    let promotes = one >> 4 == last;
                    let add = |to: u8, push: &mut dyn FnMut(Move)| {
                        if promotes {
                            push(Move::new(from, to, PROMO + 3));
                            if !noisy {
                                for k in (0..3).rev() {
                                    push(Move::new(from, to, PROMO + k));
                                }
                            }
                        } else {
                            push(Move::new(from, to, QUIET));
                        }
                    };
                    if b.sq[one as usize] == EMPTY && (!noisy || promotes) {
                        add(one, &mut push);
                        let two = one.wrapping_add(up);
                        if from >> 4 == start && b.sq[two as usize] == EMPTY {
                            push(Move::new(from, two, DOUBLE));
                        }
                    }
                    for to in [one.wrapping_sub(1), one.wrapping_add(1)] {
                        if enemy(at(b, to)) {
                            add(to, &mut push);
                        } else if to == b.ep {
                            push(Move::new(from, to, EN_PASSANT));
                        }
                    }
                }
                KNIGHT | KING => {
                    let steps = if p & 7 == KNIGHT { &KNIGHT_STEPS } else { &RAYS };
                    for &d in steps {
                        let to = from.wrapping_add(d);
                        if to & 0x88 == 0 {
                            let q = b.sq[to as usize];
                            if enemy(q) || (q == EMPTY && !noisy) {
                                push(Move::new(from, to, QUIET));
                            }
                        }
                    }
                }
                kind => {
                    let rays = match kind {
                        ROOK => &RAYS[..4],
                        BISHOP => &RAYS[4..],
                        _ => &RAYS[..],
                    };
                    for &d in rays {
                        let mut to = from.wrapping_add(d);
                        while to & 0x88 == 0 {
                            let q = b.sq[to as usize];
                            if q == EMPTY {
                                if !noisy {
                                    push(Move::new(from, to, QUIET));
                                }
                            } else {
                                if q >> 3 == them {
                                    push(Move::new(from, to, QUIET));
                                }
                                break;
                            }
                            to = to.wrapping_add(d);
                        }
                    }
                }
            }
        }
        from = (from + 9) & !8;
    }
    if !noisy {
        castles(b, &mut push);
    }
    n
}

fn castles(b: &Board, push: &mut impl FnMut(Move)) {
    let us = b.side;
    let e: u8 = if us == WHITE { 0x04 } else { 0x74 };
    let empty = |s: u8| b.sq[s as usize] == EMPTY;
    let safe = |s: u8| !attacked(b, s, us ^ 1);
    if b.castle & (WK << (2 * us)) != 0 && empty(e + 1) && empty(e + 2) && safe(e) && safe(e + 1) {
        push(Move::new(e, e + 2, CASTLE));
    }
    if b.castle & (WQ << (2 * us)) != 0 && empty(e - 1) && empty(e - 2) && empty(e - 3) && safe(e) && safe(e - 1) {
        push(Move::new(e, e - 2, CASTLE));
    }
}

pub fn legal_moves(b: &mut Board, list: &mut MoveBuf) {
    let n = pseudo_moves(b, &mut list.moves, false);
    list.len = 0;
    for i in 0..n {
        let m = list.moves[i];
        let us = b.side;
        let u = b.make(m);
        if !attacked(b, b.king[us as usize], us ^ 1) {
            list.moves[list.len] = m;
            list.len += 1;
        }
        b.unmake(m, u);
    }
}
