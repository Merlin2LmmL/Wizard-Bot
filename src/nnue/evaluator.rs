//! The sums for the current position and those it came from.
//!
//! Moves are only counted. When a position is evaluated, its attacks are worked
//! out and it is compared with the last evaluated position on the way to it:
//! where a piece or its state differs, a row is taken out of the sums or put in.

use super::squares::Squares;
use super::{Attacks, Evaluation, Network, View, STACKS};
use crate::bitboard::pop_lsb;
use crate::memory::{fetch_soon, Stack};
use crate::nnue::aligned::Aligned;
use crate::nnue::inputs::{self, Board, Relations};
use crate::nnue::simd::*;
use crate::position::Position;
use std::sync::Arc;

/// An evaluated position.
struct Entry {
    /// Moves made up to there.
    height: usize,
    squares: Squares,
    /// Only set for networks with inputs about pairs of pieces.
    board: Board,
    attacks: Attacks,
    views: [View; 2],
    sums: [Aligned<i16>; 2],
}

/// The sums of a position seen earlier, to start from when a king has changed
/// its side of the board.
struct Earlier {
    squares: Squares,
    board: Board,
    sums: Aligned<i16>,
}

pub struct Evaluator {
    net: Arc<Network>,
    height: usize,
    entries: Vec<Entry>,
    used: usize,
    /// By side, zone and wing of the king.
    earlier: Vec<Earlier>,
}

impl Clone for Evaluator {
    /// The copy starts over with the current position.
    fn clone(&self) -> Self {
        Evaluator::new(self.net.clone())
    }
}

/// Rows to put in and rows to take out, as many of one as of the other.
struct Rows {
    put: Stack<*const i8, 448>,
    take: Stack<*const i8, 448>,
}

struct Changes {
    gone: Stack<(u8, u8), 65>,
    new: Stack<(u8, u8), 65>,
}

impl Changes {
    /// Pieces with their states and squares that are on one board only.
    #[inline(always)]
    fn between(before: &Squares, after: &Squares) -> Self {
        let mut changes = Changes { gone: Stack::new(), new: Stack::new() };
        let mut changed = before.changed(after);
        while changed != 0 {
            let square = pop_lsb(&mut changed);
            let (old, new) = (before.get(square), after.get(square));
            changes.gone.push_if(old != 0, (old, square));
            changes.new.push_if(new != 0, (new, square));
        }
        changes
    }

}

impl Rows {
    /// Those that change for one side.
    #[inline(always)]
    fn add_pieces(&mut self, net: &Network, view: View, changes: &Changes) {
        for (list, pieces) in [(&mut self.put, &changes.new), (&mut self.take, &changes.gone)] {
            for &(piece, square) in pieces.as_slice() {
                list.push(net.row(view, piece, square));
            }
        }
    }

    /// Those about pairs of pieces.
    #[inline(always)]
    fn add_relations(&mut self, net: &Network, view: View, relations: &Relations, before: &Board, after: &Board) {
        let mut changes = inputs::Changes::none();
        relations.inputs(before, after, inputs::View::new(view.side, view.turn), &mut changes);
        for (list, numbers) in [(&mut self.put, &changes.new), (&mut self.take, &changes.gone)] {
            for &number in numbers.as_slice() {
                let row = net.relation_row(number as usize);
                // the rows lie all over the memory and are needed in a moment
                for line in 0..4 {
                    fetch_soon(row.wrapping_add(64 * line));
                }
                list.push(row);
            }
        }
    }

    #[inline(always)]
    fn fill_up(&mut self, net: &Network) {
        let (put, take) = (self.put.as_slice().len(), self.take.as_slice().len());
        for _ in put..take {
            self.put.push(net.nothing());
        }
        for _ in take..put {
            self.take.push(net.nothing());
        }
    }
}

/// `to` becomes `from` with the rows of one list added and those of the other
/// subtracted.
///
/// SAFETY: `from` and `to` are `width` shorts and `STACKS` ints, the rows are
/// some of this network, and all are aligned to 64 bytes. `BYTES` says what
/// the rows consist of.
#[inline(always)]
unsafe fn apply<const BYTES: bool>(from: *const i16, to: *mut i16, rows: &Rows, width: usize) {
    let pairs = || rows.put.as_slice().iter().zip(rows.take.as_slice()).map(|(&new, &gone)| [new, gone]);
    let difference = |[new, gone]: [*const i8; 2], at: usize| {
        if BYTES {
            subtract_byte_rows(new.add(at), gone.add(at))
        } else {
            [2 * at, 2 * (at + SHORTS)].map(|at| sub_shorts(load(new.add(at)), load(gone.add(at))))
        }
    };
    for start in (0..width).step_by(BLOCK * SHORTS) {
        let mut block: [Vector; BLOCK] = std::array::from_fn(|i| load(from.add(start + i * SHORTS)));
        for pair in pairs() {
            if BYTES {
                for row in pair {
                    for line in (0..BLOCK * SHORTS).step_by(64) {
                        fetch_soon(row.wrapping_add(start + 2 * BLOCK * SHORTS + line));
                    }
                }
            }
            for i in (0..BLOCK).step_by(2) {
                let [first, second] = difference(pair, start + i * SHORTS);
                block[i] = add_shorts(block[i], first);
                block[i + 1] = add_shorts(block[i + 1], second);
            }
        }
        for (i, v) in block.into_iter().enumerate() {
            store(to.add(start + i * SHORTS), v);
        }
    }
    let mut sum = *(from.add(width) as *const [i32; STACKS]);
    for pair in pairs() {
        let [new, gone] = pair.map(|row| &*(row.add(if BYTES { width } else { 2 * width }) as *const [i32; STACKS]));
        for i in 0..STACKS {
            sum[i] += new[i] - gone[i];
        }
    }
    *(to.add(width) as *mut [i32; STACKS]) = sum;
}

impl Evaluator {
    pub fn new(net: Arc<Network>) -> Self {
        Evaluator { net, height: 0, entries: Vec::new(), used: 0, earlier: Vec::new() }
    }

    pub fn network(&self) -> &Arc<Network> {
        &self.net
    }

    /// A move was made.
    #[inline(always)]
    pub fn push(&mut self) {
        self.height = self.height.wrapping_add(1);
    }

    /// A move was taken back.
    #[inline(always)]
    pub fn pop(&mut self) {
        if self.is_up_to_date() {
            self.used -= 1;
        }
        self.height = self.height.wrapping_sub(1);
    }

    #[inline(always)]
    fn is_up_to_date(&self) -> bool {
        self.used > 0 && self.entries[self.used - 1].height == self.height
    }

    pub fn evaluate(&mut self, pos: &Position) -> Evaluation {
        let width = self.net.width;
        if !self.is_up_to_date() {
            self.advance(pos, width);
        }
        let Entry { sums: [white, black], attacks, .. } = &self.entries[self.used - 1];
        let us = pos.side_to_move.idx();
        let sums = [white.as_ptr(), black.as_ptr()];
        // SAFETY: the sums were made for this network.
        let [value, draw, doubt] = unsafe { self.net.answers([sums[us], sums[1 - us]], pos.occ_all.count_ones(), width) };
        Evaluation { value, draw, doubt, attacks: *attacks }
    }

    /// Works out the sums for the current position.
    #[inline(always)]
    fn advance(&mut self, pos: &Position, width: usize) {
        let net = &*self.net;
        let apply = if net.bytes { apply::<true> } else { apply::<false> };
        // with one state for all it doesn't matter who attacks whom
        let attacks = if net.states > 1 { pos.attacks() } else { Attacks::default() };
        let ([white, black], [by_white, by_black]) = (pos.occ, attacks.all);
        let by_pawn = if net.by_pawn { white & attacks.pawns[1] | black & attacks.pawns[0] } else { 0 };
        let squares = Squares::new(&pos.codes, white & by_white | black & by_black, white & by_black | black & by_white, by_pawn);
        let views = [0, 1].map(|side| net.view(side, pos));

        if self.used == self.entries.len() {
            let sums = [0; 2].map(|_| Aligned::zeroed(net.stride()));
            self.entries.push(Entry { height: 0, squares, board: Board::EMPTY, attacks, views, sums });
        }
        let (before, after) = self.entries.split_at_mut(self.used);
        let entry = &mut after[0];
        entry.height = self.height;
        entry.squares = squares;
        entry.attacks = attacks;
        entry.views = views;
        self.used += 1;
        if net.relations {
            entry.board = Board::new(&pos.pieces, &pos.codes, pos.king_square);
        }

        let last = before.last();
        let changes = last.map(|last| Changes::between(&last.squares, &squares));
        let mut relations = Relations::none();
        if let (Some(last), true) = (last, net.relations) {
            relations.compare(&last.board, &entry.board);
        }
        for side in 0..2 {
            let view = views[side];
            let sums = &mut entry.sums[side];
            match (last, &changes) {
                (Some(last), Some(changes)) if last.views[side] == view => {
                    let mut rows = Rows { put: Stack::new(), take: Stack::new() };
                    rows.add_pieces(net, view, changes);
                    if net.relations {
                        rows.add_relations(net, view, &relations, &last.board, &entry.board);
                    }
                    rows.fill_up(net);
                    // SAFETY: rows and sums are all as long and aligned as
                    // this network needs them.
                    unsafe { apply(last.sums[side].as_ptr(), sums.as_mut_ptr(), &rows, width) };
                }
                _ => {
                    if self.earlier.is_empty() {
                        self.earlier = empty_boards(net);
                    }
                    let wing = (view.turn & 7 != 0) as usize;
                    let earlier = &mut self.earlier[(side * net.zone_count + view.zone as usize) * 2 + wing];
                    let mut rows = Rows { put: Stack::new(), take: Stack::new() };
                    rows.add_pieces(net, view, &Changes::between(&earlier.squares, &squares));
                    if net.relations {
                        let mut relations = Relations::none();
                        relations.compare(&earlier.board, &entry.board);
                        rows.add_relations(net, view, &relations, &earlier.board, &entry.board);
                        earlier.board = entry.board;
                    }
                    rows.fill_up(net);
                    // SAFETY: as above.
                    unsafe { apply(earlier.sums.as_ptr(), earlier.sums.as_mut_ptr(), &rows, width) };
                    earlier.squares = squares;
                    sums.copy_from_slice(&earlier.sums);
                }
            }
        }
    }
}

#[cold]
fn empty_boards(net: &Network) -> Vec<Earlier> {
    let empty = || {
        let mut sums = Aligned::zeroed(net.stride());
        sums.copy_from_slice(&net.start);
        Earlier { squares: Squares::EMPTY, board: Board::EMPTY, sums }
    };
    (0..4 * net.zone_count).map(|_| empty()).collect()
}
