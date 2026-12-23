//! What the network looks at, always from one side's view: which piece stands
//! where, which piece attacks which, and which pawns are neighbours.
//!
//! For black's view the board is turned upside down. It is also mirrored so
//! that the own king always stands on the same wing.

use crate::bitboard::*;
use crate::memory::Stack;
use crate::position::{piece_code, Color, PieceType};

pub const THREAT_INPUTS: usize = 59808;
pub const PAIR_INPUTS: usize = 96 * 95 / 2;

/// Everything about a position that the network can see.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Board {
    codes: [u8; 64],
    pieces: [[Bitboard; 6]; 2],
    pub kings: [u8; 2],
}

const PAWN: usize = PieceType::Pawn as usize;
const KNIGHT: usize = PieceType::Knight as usize;
const BISHOP: usize = PieceType::Bishop as usize;
const ROOK: usize = PieceType::Rook as usize;
const QUEEN: usize = PieceType::Queen as usize;
const KING: usize = PieceType::King as usize;

/// The color bit of a piece code.
const THEIRS: u8 = 8;

impl Board {
    pub const EMPTY: Board = Board { codes: [0; 64], pieces: [[0; 6]; 2], kings: [0; 2] };

    #[inline(always)]
    pub fn new(pieces: &[[Bitboard; 6]; 2], codes: &[u8; 64], kings: [u8; 2]) -> Self {
        Board { codes: *codes, pieces: *pieces, kings }
    }

    /// Squares that don't hold the same on both boards.
    #[inline(always)]
    pub fn changed(&self, other: &Board) -> Bitboard {
        super::simd::differing(&self.codes, &other.codes)
    }

    #[inline(always)]
    fn both(&self, piece: usize) -> Bitboard {
        self.pieces[0][piece] | self.pieces[1][piece]
    }

    #[inline(always)]
    fn occupied(&self) -> Bitboard {
        self.pieces.iter().flatten().fold(0, |all, b| all | b)
    }

    /// Occupied squares the piece with this code attacks from `square`.
    #[inline(always)]
    fn victims(&self, code: u8, square: u8, occupied: Bitboard) -> Bitboard {
        let reach = match (code & 7) as usize - 1 {
            PAWN => pawn_attacks(code & THEIRS == 0, square),
            KNIGHT => knight_attacks(square),
            BISHOP => bishop_attacks(square, occupied),
            ROOK => rook_attacks(square, occupied),
            QUEEN => queen_attacks(square, occupied),
            _ => 0,
        };
        reach & occupied & !self.both(KING)
    }
}

/// How a side sees the board.
#[derive(Clone, Copy)]
pub struct View {
    /// To be xored to every square and every piece code.
    turn: u8,
    recolor: u8,
}

impl View {
    /// `turn` is xored to every square.
    #[inline(always)]
    pub fn new(side: u8, turn: u8) -> View {
        View { turn, recolor: side * THEIRS }
    }
}

/// Which inputs went out and which came in.
pub struct Changes {
    pub gone: Stack<u32, 384>,
    pub new: Stack<u32, 384>,
}

impl Changes {
    #[inline(always)]
    pub fn none() -> Self {
        Changes { gone: Stack::new(), new: Stack::new() }
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.gone.clear();
        self.new.clear();
    }
}

/// A piece attacking another one, on the real board.
#[derive(Clone, Copy)]
pub struct Threat {
    attacker: u8,
    victim: u8,
    from: u8,
    to: u8,
}

/// Threats and pawns that differ between two boards. Every view turns them
/// into inputs of its own.
pub struct Relations {
    gone: Stack<Threat, 256>,
    new: Stack<Threat, 256>,
    pawns_moved: bool,
}

#[inline(always)]
fn add_threats(list: &mut Stack<Threat, 256>, board: &Board, from: u8, mut victims: Bitboard) {
    let attacker = board.codes[from as usize];
    while victims != 0 {
        let to = pop_lsb(&mut victims);
        list.push(Threat { attacker, victim: board.codes[to as usize], from, to });
    }
}

impl Relations {
    #[inline(always)]
    pub fn none() -> Self {
        Relations { gone: Stack::new(), new: Stack::new(), pawns_moved: false }
    }

    /// Finds out what differs between the boards.
    pub fn compare(&mut self, before: &Board, after: &Board) {
        self.pawns_moved = before.pieces[0][PAWN] != after.pieces[0][PAWN] || before.pieces[1][PAWN] != after.pieces[1][PAWN];
        let (gone, new) = (&mut self.gone, &mut self.new);
        gone.clear();
        new.clear();
        let changed = before.changed(after);
        let (occupied_before, occupied_after) = (before.occupied(), after.occupied());
        let (straight, diagonal) = (before.both(ROOK) | before.both(QUEEN), before.both(BISHOP) | before.both(QUEEN));

        let mut sliders = 0;
        let mut squares = changed;
        while squares != 0 {
            let square = pop_lsb(&mut squares);
            sliders |= rook_attacks(square, occupied_before) & straight | bishop_attacks(square, occupied_before) & diagonal;
            // knights and pawns elsewhere attack the square before and after
            let mut steppers = (knight_attacks(square) & before.both(KNIGHT)
                | pawn_attacks(false, square) & before.pieces[0][PAWN]
                | pawn_attacks(true, square) & before.pieces[1][PAWN])
                & !changed;
            let (old, now) = (before.codes[square as usize], after.codes[square as usize]);
            let was_piece = old & 7 != 0 && old & 7 != KING as u8 + 1;
            let is_piece = now & 7 != 0 && now & 7 != KING as u8 + 1;
            while steppers != 0 {
                let from = pop_lsb(&mut steppers);
                let attacker = before.codes[from as usize];
                gone.push_if(was_piece, Threat { attacker, victim: old, from, to: square });
                new.push_if(is_piece, Threat { attacker, victim: now, from, to: square });
            }
            if was_piece {
                add_threats(gone, before, square, before.victims(old, square, occupied_before));
            }
            if is_piece {
                add_threats(new, after, square, after.victims(now, square, occupied_after));
            }
        }
        // Lines only open or close for sliders that reached a changed square:
        // whatever stood nearest on such a line must have moved.
        sliders &= !changed;
        while sliders != 0 {
            let from = pop_lsb(&mut sliders);
            let code = before.codes[from as usize];
            let old = before.victims(code, from, occupied_before);
            let now = after.victims(code, from, occupied_after);
            add_threats(gone, before, from, old & (!now | changed));
            add_threats(new, after, from, now & (!old | changed));
        }
    }

    /// The inputs as seen by a side; the pawn pairs come after the threats.
    #[inline]
    pub fn inputs(&self, before: &Board, after: &Board, view: View, changes: &mut Changes) {
        changes.clear();
        for (threats, inputs) in [(&self.gone, &mut changes.gone), (&self.new, &mut changes.new)] {
            for threat in threats.as_slice() {
                let input = threat_input(threat, view);
                inputs.push_if(input != NONE, input);
            }
        }
        if self.pawns_moved {
            pair_inputs(before, after, view, &mut changes.gone);
            pair_inputs(after, before, view, &mut changes.new);
        }
    }
}

const NONE: u32 = u32::MAX;

struct ThreatTables {
    /// First input of a block, by attacker, victim and whether the attack goes
    /// down the board: two pieces of one type attack each other, and only one
    /// of the two directions is an input.
    block: [[[u32; 2]; 16]; 16],
    /// Where a square's attacks begin within the block.
    start: [[u16; 64]; 16],
    /// Attacks on an empty board.
    reach: [[Bitboard; 64]; 16],
}

static TABLES: ThreatTables = build_tables();

const fn build_tables() -> ThreatTables {
    let mut t = ThreatTables { block: [[[NONE; 2]; 16]; 16], start: [[0; 64]; 16], reach: [[0; 64]; 16] };
    let rays = &RAY_TABLES.rays;
    let mut next = 0;
    let mut attacker = 0;
    while attacker < 2 * 5 {
        let (side, piece) = (attacker / 5, attacker % 5);
        let code = side * THEIRS as usize + piece + 1;
        let mut count = 0;
        let mut from = 0;
        while from < 64 {
            let straight = rays[DIR_N][from] | rays[DIR_S][from] | rays[DIR_E][from] | rays[DIR_W][from];
            let diagonal = rays[DIR_NE][from] | rays[DIR_NW][from] | rays[DIR_SE][from] | rays[DIR_SW][from];
            let reach = match piece {
                PAWN if from < 8 || from >= 56 => 0,
                PAWN => RAY_TABLES.pawn_attacks[side][from],
                KNIGHT => RAY_TABLES.knight[from],
                BISHOP => diagonal,
                ROOK => straight,
                _ => straight | diagonal,
            };
            t.reach[code][from] = reach;
            t.start[code][from] = count as u16;
            count += reach.count_ones();
            from += 1;
        }
        let victims: &[usize] = match piece {
            PAWN => &[KNIGHT, ROOK],
            BISHOP | ROOK => &[PAWN, KNIGHT, BISHOP, ROOK],
            _ => &[PAWN, KNIGHT, BISHOP, ROOK, QUEEN],
        };
        let mut i = 0;
        while i < 2 * victims.len() {
            let victim = victims[i % victims.len()];
            let victim_code = i / victims.len() * THEIRS as usize + victim + 1;
            t.block[code][victim_code] = [if victim == piece { NONE } else { next }, next];
            next += count;
            i += 1;
        }
        attacker += 1;
    }
    assert!(next as usize == THREAT_INPUTS);
    t
}

#[inline(always)]
fn threat_input(threat: &Threat, view: View) -> u32 {
    let attacker = ((threat.attacker ^ view.recolor) & 15) as usize;
    let victim = ((threat.victim ^ view.recolor) & 15) as usize;
    let from = ((threat.from ^ view.turn) & 63) as usize;
    let to = (threat.to ^ view.turn) & 63;
    let block = TABLES.block[attacker][victim][(from > to as usize) as usize];
    if block == NONE {
        return NONE;
    }
    let before = TABLES.reach[attacker][from] & (bit(to) - 1);
    block + TABLES.start[attacker][from] as u32 + before.count_ones()
}

/// Squares on the file of a square and the files next to it.
static NEIGHBOUR_FILES: [Bitboard; 8] = {
    let mut files = [0; 8];
    let mut f = 0;
    while f < 8 {
        files[f] = FILE_A << f;
        if f > 0 {
            files[f] |= FILE_A << (f - 1);
        }
        if f < 7 {
            files[f] |= FILE_A << (f + 1);
        }
        f += 1;
    }
    files
};

/// Pawn pairs on `board` that aren't on `other`.
fn pair_inputs(board: &Board, other: &Board, view: View, inputs: &mut Stack<u32, 384>) {
    let [white, black] = [board.pieces[0][PAWN], board.pieces[1][PAWN]];
    let mut partners = white | black;
    let mut own = [white & !other.pieces[0][PAWN], black & !other.pieces[1][PAWN]];
    for color in 0..2 {
        while own[color] != 0 {
            let square = pop_lsb(&mut own[color]);
            // each pair once
            partners &= !bit(square);
            let number = pawn_number(color, square, view);
            let near = partners & NEIGHBOUR_FILES[file_of(square) as usize];
            for (partner_color, pawns) in [white, black].into_iter().enumerate() {
                let mut pawns = pawns & near;
                while pawns != 0 {
                    let partner = pawn_number(partner_color, pop_lsb(&mut pawns), view);
                    let (high, low) = (number.max(partner), number.min(partner));
                    inputs.push(THREAT_INPUTS as u32 + high * (high - 1) / 2 + low);
                }
            }
        }
    }
}

#[inline(always)]
fn pawn_number(color: usize, square: u8, view: View) -> u32 {
    let theirs = color as u8 * THEIRS != view.recolor;
    48 * theirs as u32 + (square ^ view.turn) as u32 - 8
}

const _: () = assert!(piece_code(Color::Black, PieceType::Pawn) == THEIRS | 1);
