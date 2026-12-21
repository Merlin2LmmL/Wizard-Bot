//! Lazily updated accumulator stack.
//!
//! make_move only records which pieces appeared and disappeared; the
//! accumulator is computed when a position is actually evaluated, starting
//! from the nearest computed ancestor. A perspective whose own king moved is
//! rebuilt from a per-king-square cache, which only has to apply the
//! difference to the last position seen with the king on that square.

use crate::nnue::accum::{self, Accumulator};
use crate::nnue::features;
use crate::nnue::transformer::FeatureTransformer;

#[derive(Clone, Copy, Default)]
pub struct Change {
    pub color: u8,
    pub piece: u8,
    pub square: u8,
}

#[derive(Clone)]
struct Entry {
    acc: [Accumulator; 2],
    computed: [bool; 2],
    king_moved: [bool; 2],
    adds: [Change; 2],
    subs: [Change; 2],
    n_adds: u8,
    n_subs: u8,
}

impl Entry {
    fn new() -> Self {
        Entry {
            acc: [Accumulator::new_zeroed(), Accumulator::new_zeroed()],
            computed: [false; 2],
            king_moved: [false; 2],
            adds: [Change::default(); 2],
            subs: [Change::default(); 2],
            n_adds: 0,
            n_subs: 0,
        }
    }
}

#[derive(Clone)]
struct Cached {
    acc: Accumulator,
    pieces: [[u64; 6]; 2],
}

#[derive(Clone)]
pub struct NnueStack {
    entries: Vec<Box<Entry>>,
    top: usize,
    cache: Vec<Option<Box<Cached>>>, // [perspective * 64 + king square]
}

#[inline]
fn feature(perspective: usize, c: Change, king_sq: u8) -> u32 {
    // nnue piece codes: white 1..=6, black 9..=14
    let pc = c.piece + 1 + 8 * c.color;
    features::make_index(perspective as u32, c.square as u32, pc as _, king_sq as u32)
}

impl NnueStack {
    pub fn new() -> Self {
        NnueStack { entries: vec![Box::new(Entry::new())], top: 0, cache: vec![None; 128] }
    }

    pub fn push(&mut self) {
        self.top += 1;
        if self.top == self.entries.len() {
            self.entries.push(Box::new(Entry::new()));
        }
        let e = &mut self.entries[self.top];
        e.computed = [false; 2];
        e.king_moved = [false; 2];
        e.n_adds = 0;
        e.n_subs = 0;
    }

    pub fn pop(&mut self) {
        self.top -= 1;
    }

    pub fn add(&mut self, color: usize, piece: usize, square: u8) {
        let e = &mut self.entries[self.top];
        e.adds[e.n_adds as usize] = Change { color: color as u8, piece: piece as u8, square };
        e.n_adds += 1;
    }

    pub fn sub(&mut self, color: usize, piece: usize, square: u8) {
        let e = &mut self.entries[self.top];
        e.subs[e.n_subs as usize] = Change { color: color as u8, piece: piece as u8, square };
        e.n_subs += 1;
    }

    pub fn king_moved(&mut self, color: usize) {
        self.entries[self.top].king_moved[color] = true;
    }

    /// Makes the top accumulator valid for the given board.
    pub fn update(&mut self, ft: &FeatureTransformer, pieces: &[[u64; 6]; 2], king_square: [u8; 2]) {
        for p in 0..2 {
            if self.entries[self.top].computed[p] {
                continue;
            }
            let mut i = self.top;
            while i > 0 && !self.entries[i].computed[p] && !self.entries[i].king_moved[p] {
                i -= 1;
            }
            if self.entries[i].computed[p] {
                for j in i + 1..=self.top {
                    let (done, rest) = self.entries.split_at_mut(j);
                    let prev = &done[j - 1].acc[p];
                    let e = &mut rest[0];
                    let ksq = king_square[p];
                    let mut adds = [0u32; 2];
                    let mut subs = [0u32; 2];
                    for k in 0..e.n_adds as usize {
                        adds[k] = feature(p, e.adds[k], ksq);
                    }
                    for k in 0..e.n_subs as usize {
                        subs[k] = feature(p, e.subs[k], ksq);
                    }
                    accum::apply_delta(prev, &mut e.acc[p], ft, &adds[..e.n_adds as usize], &subs[..e.n_subs as usize]);
                    e.computed[p] = true;
                }
            } else {
                self.refresh(ft, p, pieces, king_square[p]);
            }
        }
    }

    fn refresh(&mut self, ft: &FeatureTransformer, p: usize, pieces: &[[u64; 6]; 2], ksq: u8) {
        let cached = self.cache[p * 64 + ksq as usize]
            .get_or_insert_with(|| Box::new(Cached { acc: Accumulator::from_biases(ft), pieces: [[0; 6]; 2] }));
        let (mut adds, mut subs) = ([0u32; 32], [0u32; 32]);
        let (mut n_adds, mut n_subs) = (0, 0);
        for color in 0..2 {
            for piece in 0..6 {
                let now = pieces[color][piece];
                let mut changed = now ^ cached.pieces[color][piece];
                while changed != 0 {
                    let square = changed.trailing_zeros() as u8;
                    changed &= changed - 1;
                    let index = feature(p, Change { color: color as u8, piece: piece as u8, square }, ksq);
                    if now >> square & 1 != 0 {
                        adds[n_adds] = index;
                        n_adds += 1;
                    } else {
                        subs[n_subs] = index;
                        n_subs += 1;
                    }
                }
                cached.pieces[color][piece] = now;
            }
        }
        accum::apply_changes(&mut cached.acc, ft, &adds[..n_adds], &subs[..n_subs]);
        let e = &mut self.entries[self.top];
        e.acc[p].clone_from(&cached.acc);
        e.computed[p] = true;
    }

    pub fn current(&self) -> &[Accumulator; 2] {
        &self.entries[self.top].acc
    }
}
