//! The hash table shared by all threads.

use crate::eval::Doubt;
use crate::memory::big_table;
use std::sync::atomic::{AtomicU16, AtomicU64, AtomicU8, Ordering::Relaxed};

const SLOTS: usize = 6;

/// One cache line. Each slot's check is its key xored with what it holds, so
/// a slot torn by two threads writing at once doesn't match any more.
#[repr(C, align(64))]
struct Line {
    data: [AtomicU64; SLOTS],
    check: [AtomicU16; SLOTS],
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Bound {
    None = 0,
    /// The score is at most this.
    Upper = 1,
    /// The score is at least this.
    Lower = 2,
    Exact = 3,
}

impl Bound {
    /// Whether the bound says that a score lies on the same side of `limit`.
    #[inline(always)]
    pub fn settles(self, score: i32, limit: i32) -> bool {
        self as u8 & if score >= limit { Bound::Lower as u8 } else { Bound::Upper as u8 } != 0
    }
}

/// Stands for "no evaluation" (in check).
pub const NO_EVAL: i32 = i16::MIN as i32;

#[derive(Clone, Copy)]
pub struct Entry {
    /// The low 16 bits of the move, 0 for none.
    pub mv: u16,
    pub score: i32,
    pub eval: i32,
    pub depth: i32,
    pub bound: Bound,
    /// The position was once part of a principal variation.
    pub pv: bool,
    /// How sure the network was, see `eval::Doubt`.
    pub doubt: Doubt,
}

const AGES: u8 = 8;
const AGE_AT: u32 = 61;

impl Entry {
    fn pack(&self, age: u8) -> u64 {
        self.mv as u64
            | (self.score as i16 as u16 as u64) << 16
            | (self.eval as i16 as u16 as u64) << 32
            | (self.depth.min(127) as u64) << 48
            | (self.bound as u64) << 55
            | (self.pv as u64) << 57
            | (self.doubt as u64) << 58
            | (age as u64) << AGE_AT
    }

    fn unpack(data: u64) -> Entry {
        Entry {
            mv: data as u16,
            score: (data >> 16) as i16 as i32,
            eval: (data >> 32) as i16 as i32,
            depth: (data >> 48 & 127) as i32,
            bound: [Bound::None, Bound::Upper, Bound::Lower, Bound::Exact][(data >> 55 & 3) as usize],
            pv: data >> 57 & 1 != 0,
            doubt: (data >> 58 & 7) as Doubt,
        }
    }
}

pub struct Table {
    lines: Vec<Line>,
    age: AtomicU8,
}

#[inline(always)]
fn check_of(key: u64, data: u64) -> u16 {
    (key ^ data ^ data >> 16 ^ data >> 32 ^ data >> 48) as u16
}

impl Table {
    pub fn new(megabytes: usize) -> Self {
        let lines = big_table((megabytes << 20) / 64, || Line { data: Default::default(), check: Default::default() });
        Table { lines, age: AtomicU8::new(0) }
    }

    /// Entries of earlier searches count for less from now on.
    pub fn next_search(&self) {
        self.age.store((self.age.load(Relaxed) + 1) % AGES, Relaxed);
    }

    #[inline(always)]
    fn line(&self, key: u64) -> &Line {
        let i = (key as u128 * self.lines.len() as u128 >> 64) as usize;
        // SAFETY: a 64 bit fraction of the length is below it.
        unsafe { self.lines.get_unchecked(i) }
    }

    #[inline(always)]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: prefetching has no effect on memory.
        unsafe {
            use std::arch::x86_64::*;
            _mm_prefetch::<_MM_HINT_T0>(self.line(key) as *const Line as *const i8);
        }
    }

    #[inline]
    pub fn probe(&self, key: u64) -> Option<Entry> {
        let line = self.line(key);
        for i in 0..SLOTS {
            let data = line.data[i].load(Relaxed);
            if line.check[i].load(Relaxed) == check_of(key, data) && data != 0 {
                return Some(Entry::unpack(data));
            }
        }
        None
    }

    #[inline]
    pub fn store(&self, key: u64, mut entry: Entry) {
        let line = self.line(key);
        let age = self.age.load(Relaxed);
        let mut slot = 0;
        let mut lowest = i32::MAX;
        for i in 0..SLOTS {
            let data = line.data[i].load(Relaxed);
            if data == 0 {
                slot = i;
                break;
            }
            let old = Entry::unpack(data);
            let old_age = (data >> AGE_AT) as u8;
            if line.check[i].load(Relaxed) == check_of(key, data) {
                if entry.mv == 0 {
                    entry.mv = old.mv;
                }
                // a much deeper result is worth more than this one
                if entry.bound != Bound::Exact && old_age == age && old.depth > entry.depth + 3 {
                    entry = Entry { mv: entry.mv, ..old };
                }
                slot = i;
                break;
            }
            let searches_ago = (AGES + age - old_age) % AGES;
            let worth = old.depth - 4 * searches_ago as i32 + 2 * (old.bound == Bound::Exact) as i32;
            if worth < lowest {
                lowest = worth;
                slot = i;
            }
        }
        let data = entry.pack(age);
        line.data[slot].store(data, Relaxed);
        line.check[slot].store(check_of(key, data), Relaxed);
    }

    /// Share of the table used by the current search, in 1/1000.
    pub fn fullness(&self) -> usize {
        let age = self.age.load(Relaxed);
        let sample = &self.lines[..self.lines.len().min(1000)];
        let used = |line: &Line| line.data.iter().filter(|d| d.load(Relaxed) != 0 && (d.load(Relaxed) >> AGE_AT) as u8 == age).count();
        sample.iter().map(used).sum::<usize>() * 1000 / (sample.len() * SLOTS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_come_back_as_stored() {
        let table = Table::new(1);
        let mut key = 0x1234_5678_9ABC_DEF1u64;
        for i in 0..1000 {
            key = key.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ key >> 29;
            let entry = Entry { mv: i as u16 * 7, score: 100 - 3 * i, eval: i - 500, depth: i % 100, bound: Bound::Lower, pv: i % 3 == 0, doubt: (i % 8) as Doubt };
            table.store(key, entry);
            let found = table.probe(key).unwrap();
            assert_eq!((found.mv, found.score, found.eval, found.depth), (entry.mv, entry.score, entry.eval, entry.depth));
            assert_eq!((found.bound, found.pv, found.doubt), (entry.bound, entry.pv, entry.doubt));
            assert!(table.probe(key ^ 1).is_none());
        }
    }
}
