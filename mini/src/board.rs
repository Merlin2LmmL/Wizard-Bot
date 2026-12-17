//! 0x88 board. Squares are `rank * 16 + file`, pieces `color << 3 | kind`.

use crate::eval::Eval;
use crate::movegen::{self, MoveBuf};

pub const WHITE: u8 = 0;
pub const BLACK: u8 = 1;

pub const EMPTY: u8 = 0;
pub const PAWN: u8 = 1;
pub const KNIGHT: u8 = 2;
pub const BISHOP: u8 = 3;
pub const ROOK: u8 = 4;
pub const QUEEN: u8 = 5;
pub const KING: u8 = 6;

pub const NO_SQ: u8 = 0x80;

pub const WK: u8 = 1;
pub const WQ: u8 = 2;
pub const BK: u8 = 4;
pub const BQ: u8 = 8;

pub const QUIET: u8 = 0;
pub const DOUBLE: u8 = 1;
pub const EN_PASSANT: u8 = 2;
pub const CASTLE: u8 = 3;
pub const PROMO: u8 = 4; // + 0..3 for N B R Q

const SIDE_KEY: u32 = 0x5AD1_C3E7;
const LETTERS: &[u8] = b".pnbrqk";

#[inline]
pub fn mix(x: u32) -> u32 {
    let mut h = x.wrapping_mul(0x9E37_79B1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85EB_CA77);
    h ^ (h >> 13)
}

#[inline]
pub fn sq64(s: u8) -> u8 {
    (s >> 4) << 3 | (s & 7)
}

#[inline]
pub fn sq88(s: u8) -> u8 {
    (s >> 3) << 4 | (s & 7)
}

/// from | to << 6 | flag << 12, squares 0..63
#[derive(Copy, Clone, PartialEq, Eq, Default, Debug)]
pub struct Move(pub u16);

impl Move {
    pub const NONE: Move = Move(0);

    #[inline]
    pub fn new(from: u8, to: u8, flag: u8) -> Move {
        Move(sq64(from) as u16 | (sq64(to) as u16) << 6 | (flag as u16) << 12)
    }
    #[inline]
    pub fn from(self) -> u8 {
        sq88((self.0 & 63) as u8)
    }
    #[inline]
    pub fn to(self) -> u8 {
        sq88((self.0 >> 6 & 63) as u8)
    }
    #[inline]
    pub fn flag(self) -> u8 {
        (self.0 >> 12) as u8
    }
    #[inline]
    pub fn promotion(self) -> u8 {
        if self.flag() >= PROMO {
            self.flag() - PROMO + KNIGHT
        } else {
            EMPTY
        }
    }

    pub fn write_uci(self, out: &mut [u8]) -> usize {
        let (f, t) = (self.from(), self.to());
        out[..4].copy_from_slice(&[b'a' + (f & 7), b'1' + (f >> 4), b'a' + (t & 7), b'1' + (t >> 4)]);
        if self.promotion() == EMPTY {
            return 4;
        }
        out[4] = LETTERS[self.promotion() as usize];
        5
    }

    /// The legal move with this UCI notation, if there is one.
    pub fn from_uci(b: &mut Board, uci: &str) -> Option<Move> {
        let mut list = MoveBuf::new();
        movegen::legal_moves(b, &mut list);
        let mut text = [0u8; 5];
        list.as_slice().iter().copied().find(|m| {
            let n = m.write_uci(&mut text);
            &text[..n] == uci.as_bytes()
        })
    }
}

#[derive(Copy, Clone)]
pub struct Undo {
    captured: u8,
    castle: u8,
    ep: u8,
    halfmove: u8,
    key: u32,
}

#[derive(Clone)]
pub struct Board {
    pub sq: [u8; 128],
    pub king: [u8; 2],
    pub side: u8,
    pub castle: u8,
    pub ep: u8,
    pub halfmove: u8,
    pub key: u32,
    /// knights, bishops, rooks and queens per side
    pub pieces: [u8; 2],
    pub eval: Eval,
}

#[inline]
fn piece_key(p: u8, s: u8) -> u32 {
    mix((p as u32) << 8 | s as u32)
}

impl Board {
    fn empty() -> Board {
        Board {
            sq: [EMPTY; 128],
            king: [NO_SQ; 2],
            side: WHITE,
            castle: 0,
            ep: NO_SQ,
            halfmove: 0,
            key: 0,
            pieces: [0; 2],
            eval: Eval::new(),
        }
    }

    #[inline]
    fn put(&mut self, s: u8, p: u8) {
        self.sq[s as usize] = p;
        self.key ^= piece_key(p, s);
        let (color, kind) = (p >> 3, p & 7);
        self.eval.add(color, kind, sq64(s));
        if kind == KING {
            self.king[color as usize] = s;
        } else if kind != PAWN {
            self.pieces[color as usize] += 1;
        }
    }

    #[inline]
    fn take(&mut self, s: u8) -> u8 {
        let p = self.sq[s as usize];
        self.sq[s as usize] = EMPTY;
        self.key ^= piece_key(p, s);
        let (color, kind) = (p >> 3, p & 7);
        self.eval.remove(color, kind, sq64(s));
        if kind != PAWN && kind != KING {
            self.pieces[color as usize] -= 1;
        }
        p
    }

    /// Only counts towards the key when a pawn can actually capture there.
    fn ep_key(&self) -> u32 {
        if self.ep == NO_SQ {
            return 0;
        }
        let pawn = self.side << 3 | PAWN;
        let behind = if self.side == WHITE { self.ep - 16 } else { self.ep + 16 };
        for s in [behind.wrapping_sub(1), behind + 1] {
            if s & 0x88 == 0 && self.sq[s as usize] == pawn {
                return mix(0x2_0000 | self.ep as u32);
            }
        }
        0
    }

    pub fn in_check(&self) -> bool {
        movegen::attacked(self, self.king[self.side as usize], self.side ^ 1)
    }

    pub fn make(&mut self, m: Move) -> Undo {
        let undo = Undo { captured: EMPTY, castle: self.castle, ep: self.ep, halfmove: self.halfmove, key: self.key };
        let (from, to, flag) = (m.from(), m.to(), m.flag());
        self.key ^= self.ep_key() ^ mix(0x1_0000 | self.castle as u32);
        self.ep = NO_SQ;
        self.halfmove = self.halfmove.saturating_add(1);

        let mut captured = EMPTY;
        if flag == EN_PASSANT {
            captured = self.take(if self.side == WHITE { to - 16 } else { to + 16 });
        } else if self.sq[to as usize] != EMPTY {
            captured = self.take(to);
        }
        let mut piece = self.take(from);
        if piece & 7 == PAWN || captured != EMPTY {
            self.halfmove = 0;
        }
        if flag >= PROMO {
            piece = self.side << 3 | m.promotion();
        }
        self.put(to, piece);
        if flag == CASTLE {
            let (rook_from, rook_to) = castle_rook(to);
            let rook = self.take(rook_from);
            self.put(rook_to, rook);
        }

        self.castle &= rights_kept(from) & rights_kept(to);
        self.side ^= 1;
        self.key ^= SIDE_KEY ^ mix(0x1_0000 | self.castle as u32);
        if flag == DOUBLE {
            self.ep = (from + to) / 2;
            self.key ^= self.ep_key();
        }
        Undo { captured, ..undo }
    }

    pub fn unmake(&mut self, m: Move, u: Undo) {
        let (from, to, flag) = (m.from(), m.to(), m.flag());
        self.side ^= 1;
        if flag == CASTLE {
            let (rook_from, rook_to) = castle_rook(to);
            let rook = self.take(rook_to);
            self.put(rook_from, rook);
        }
        let mut piece = self.take(to);
        if flag >= PROMO {
            piece = self.side << 3 | PAWN;
        }
        self.put(from, piece);
        if u.captured != EMPTY {
            let s = if flag != EN_PASSANT {
                to
            } else if self.side == WHITE {
                to - 16
            } else {
                to + 16
            };
            self.put(s, u.captured);
        }
        self.castle = u.castle;
        self.ep = u.ep;
        self.halfmove = u.halfmove;
        self.key = u.key;
    }

    /// Passes the turn, for null move pruning.
    pub fn make_null(&mut self) -> Undo {
        let undo = Undo { captured: EMPTY, castle: self.castle, ep: self.ep, halfmove: self.halfmove, key: self.key };
        self.key ^= self.ep_key() ^ SIDE_KEY;
        self.ep = NO_SQ;
        self.halfmove = 0;
        self.side ^= 1;
        undo
    }

    pub fn unmake_null(&mut self, u: Undo) {
        self.side ^= 1;
        self.ep = u.ep;
        self.halfmove = u.halfmove;
        self.key = u.key;
    }

    pub fn from_fen(fen: &str) -> Option<Board> {
        let mut b = Board::empty();
        let mut fields = fen.split_ascii_whitespace();
        let (mut rank, mut file) = (7u8, 0u8);
        let mut kings = [0u8; 2];
        for c in fields.next()?.bytes() {
            match c {
                b'/' => {
                    if file != 8 || rank == 0 {
                        return None;
                    }
                    rank -= 1;
                    file = 0;
                }
                b'1'..=b'8' => file += c - b'0',
                _ => {
                    let kind = LETTERS.iter().position(|&l| l == c.to_ascii_lowercase())? as u8;
                    let color = if c.is_ascii_uppercase() { WHITE } else { BLACK };
                    if kind == EMPTY || file > 7 || (kind == PAWN && (rank == 0 || rank == 7)) {
                        return None;
                    }
                    if kind == KING {
                        kings[color as usize] += 1;
                    }
                    b.put(rank << 4 | file, color << 3 | kind);
                    file += 1;
                }
            }
            if file > 8 {
                return None;
            }
        }
        if rank != 0 || file != 8 || kings != [1, 1] {
            return None;
        }

        b.side = match fields.next()? {
            "w" => WHITE,
            "b" => BLACK,
            _ => return None,
        };
        for c in fields.next().unwrap_or("-").bytes() {
            // rights without king and rook at home are dropped
            let (right, king, rook, color) = match c {
                b'K' => (WK, 0x04, 0x07, WHITE),
                b'Q' => (WQ, 0x04, 0x00, WHITE),
                b'k' => (BK, 0x74, 0x77, BLACK),
                b'q' => (BQ, 0x74, 0x70, BLACK),
                _ => continue,
            };
            if b.sq[king] == color << 3 | KING && b.sq[rook] == color << 3 | ROOK {
                b.castle |= right;
            }
        }
        if let Some(&[file @ b'a'..=b'h', rank @ (b'3' | b'6')]) = fields.next().map(str::as_bytes) {
            if (rank == b'6') == (b.side == WHITE) {
                b.ep = (rank - b'1') << 4 | (file - b'a');
            }
        }
        b.halfmove = fields.next().and_then(|f| f.parse().ok()).unwrap_or(0);

        b.key ^= mix(0x1_0000 | b.castle as u32);
        if b.side == BLACK {
            b.key ^= SIDE_KEY;
        }
        b.key ^= b.ep_key();
        if movegen::attacked(&b, b.king[(b.side ^ 1) as usize], b.side) {
            return None;
        }
        Some(b)
    }

    /// Writes the position as FEN (the move number is always 1). Needs 90 bytes.
    pub fn write_fen(&self, out: &mut [u8]) -> usize {
        let mut n = 0;
        let mut push = |c: u8| {
            out[n] = c;
            n += 1;
        };
        for rank in (0..8u8).rev() {
            let mut gap = 0;
            for file in 0..8u8 {
                let p = self.sq[(rank << 4 | file) as usize];
                if p == EMPTY {
                    gap += 1;
                    continue;
                }
                if gap > 0 {
                    push(b'0' + gap);
                    gap = 0;
                }
                let c = LETTERS[(p & 7) as usize];
                push(if p >> 3 == WHITE { c.to_ascii_uppercase() } else { c });
            }
            if gap > 0 {
                push(b'0' + gap);
            }
            if rank > 0 {
                push(b'/');
            }
        }
        push(b' ');
        push(if self.side == WHITE { b'w' } else { b'b' });
        push(b' ');
        if self.castle == 0 {
            push(b'-');
        }
        for (i, &c) in b"KQkq".iter().enumerate() {
            if self.castle & (1 << i) != 0 {
                push(c);
            }
        }
        push(b' ');
        if self.ep == NO_SQ {
            push(b'-');
        } else {
            push(b'a' + (self.ep & 7));
            push(b'1' + (self.ep >> 4));
        }
        push(b' ');
        if self.halfmove >= 100 {
            push(b'0' + self.halfmove / 100);
        }
        if self.halfmove >= 10 {
            push(b'0' + self.halfmove / 10 % 10);
        }
        push(b'0' + self.halfmove % 10);
        push(b' ');
        push(b'1');
        n
    }
}

/// Rook squares for a king that castled to `to`.
fn castle_rook(to: u8) -> (u8, u8) {
    if to & 7 == 6 {
        (to + 1, to - 1)
    } else {
        (to - 2, to + 1)
    }
}

fn rights_kept(s: u8) -> u8 {
    match s {
        0x00 => !WQ,
        0x04 => !(WK | WQ),
        0x07 => !WK,
        0x70 => !BQ,
        0x74 => !(BK | BQ),
        0x77 => !BK,
        _ => 0xFF,
    }
}
