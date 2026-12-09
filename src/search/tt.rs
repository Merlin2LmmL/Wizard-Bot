use crate::position::Move;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

#[derive(Copy, Clone, PartialEq, Eq)]
pub enum Bound {
    Exact,
    Lower,
    Upper,
}

/// Decoded view of a table slot.
#[derive(Copy, Clone)]
pub struct TTEntry {
    pub key: u64,
    pub depth: i32,
    pub score: i32,
    pub bound: Bound,
    pub best_move: Move,
    pub generation: u8,
}

// A slot is two atomic u64 words: `data` packs the entry and `check` is
// key ^ data. A torn read (another thread wrote between our two loads)
// fails the `check ^ data == key` test and is treated as a miss, so no
// locks are needed.
//   data: move:22 | score:21 | depth:8 | bound:2 | generation:6
// Move::NULL (all ones) is stored as the 22-bit all-ones pattern.
#[repr(C)]
struct Slot {
    check: AtomicU64,
    data: AtomicU64,
}

const EMPTY_DATA: u64 = 0;

#[inline(always)]
fn pack(depth: i32, score: i32, bound: Bound, best_move: Move, gen: u8) -> u64 {
    let b = match bound {
        Bound::Exact => 0u64,
        Bound::Lower => 1,
        Bound::Upper => 2,
    };
    // depth is stored +1 so an all-zero word means "empty"
    ((best_move.0 as u64 & 0x3F_FFFF) << 37)
        | (((score.clamp(-(1 << 20) + 1, (1 << 20) - 1) + (1 << 20)) as u64 & 0x1F_FFFF) << 16)
        | (((depth + 1).clamp(1, 255) as u64) << 8)
        | (b << 6)
        | (gen as u64 & 0x3F)
}

#[inline(always)]
fn unpack(key: u64, d: u64) -> TTEntry {
    TTEntry {
        key,
        depth: ((d >> 8) & 0xFF) as i32 - 1,
        score: ((d >> 16) & 0x1F_FFFF) as i32 - (1 << 20),
        bound: match (d >> 6) & 3 {
            0 => Bound::Exact,
            1 => Bound::Lower,
            _ => Bound::Upper,
        },
        best_move: {
            let m = ((d >> 37) & 0x3F_FFFF) as u32;
            if m == 0x3F_FFFF { Move::NULL } else { Move(m) }
        },
        generation: (d & 0x3F) as u8,
    }
}

/// Slots per bucket: 4 x 16 bytes = one 64-byte cache line.
const TT_BUCKET_SIZE: usize = 4;

#[repr(align(64))]
struct Bucket([Slot; TT_BUCKET_SIZE]);

pub struct TranspositionTable {
    buckets: Vec<Bucket>,
    mask: usize,
    generation: AtomicU8,
}

impl TranspositionTable {
    pub fn new(mb: usize) -> Self {
        let bucket_bytes = std::mem::size_of::<Bucket>();
        let mut bucket_count = (mb * 1024 * 1024 / bucket_bytes).next_power_of_two();
        bucket_count = bucket_count.max(1 << 12);
        let mut buckets = Vec::with_capacity(bucket_count);
        buckets.resize_with(bucket_count, || {
            Bucket(std::array::from_fn(|_| Slot { check: AtomicU64::new(0), data: AtomicU64::new(EMPTY_DATA) }))
        });
        TranspositionTable {
            buckets,
            mask: bucket_count - 1,
            generation: AtomicU8::new(0),
        }
    }
    pub fn new_generation(&self) {
        // 6 bits are stored per entry
        let g = self.generation.load(Ordering::Relaxed);
        self.generation.store((g + 1) & 0x3F, Ordering::Relaxed);
    }
    #[inline]
    fn bucket_idx(&self, key: u64) -> usize {
        (key as usize) & self.mask
    }
    #[inline]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            _mm_prefetch(self.buckets.as_ptr().add(self.bucket_idx(key)) as *const i8, _MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }
    pub(crate) fn probe(&self, key: u64) -> Option<TTEntry> {
        let bucket = &self.buckets[self.bucket_idx(key)].0;
        for slot in bucket.iter() {
            let d = slot.data.load(Ordering::Relaxed);
            if d != EMPTY_DATA && slot.check.load(Ordering::Relaxed) ^ d == key {
                return Some(unpack(key, d));
            }
        }
        None
    }
    pub(crate) fn store(&self, key: u64, depth: i32, score: i32, bound: Bound, best_move: Move) {
        let bucket = &self.buckets[self.bucket_idx(key)].0;
        let gen = self.generation.load(Ordering::Relaxed);
        let new = pack(depth, score, bound, best_move, gen);

        let mut replace = 0;
        let mut worst_value = i32::MAX;
        for (i, slot) in bucket.iter().enumerate() {
            let d = slot.data.load(Ordering::Relaxed);
            if d == EMPTY_DATA {
                replace = i;
                break;
            }
            if slot.check.load(Ordering::Relaxed) ^ d == key {
                // Same position: keep a deeper entry from this search unless
                // the new result is exact.
                let old = unpack(key, d);
                if depth >= old.depth || bound == Bound::Exact || old.generation != gen {
                    slot.data.store(new, Ordering::Relaxed);
                    slot.check.store(key ^ new, Ordering::Relaxed);
                }
                return;
            }
            let old = unpack(0, d);
            let age = (gen.wrapping_sub(old.generation) & 0x3F) as i32;
            let value = old.depth - 8 * age;
            if value < worst_value {
                worst_value = value;
                replace = i;
            }
        }
        let slot = &bucket[replace];
        slot.data.store(new, Ordering::Relaxed);
        slot.check.store(key ^ new, Ordering::Relaxed);
    }
}

#[derive(Clone)]
pub struct SharedSearch {
    pub tt: Arc<TranspositionTable>,
    pub nodes_aggregate: Arc<AtomicU64>,
}

impl SharedSearch {
    pub fn new(mb: usize) -> Self {
        SharedSearch {
            tt: Arc::new(TranspositionTable::new(mb)),
            nodes_aggregate: Arc::new(AtomicU64::new(0)),
        }
    }
    #[inline]
    pub fn probe(&self, key: u64) -> Option<TTEntry> {
        self.tt.probe(key)
    }
    pub fn store(&self, key: u64, depth: i32, score: i32, bound: Bound, best_move: Move) {
        self.tt.store(key, depth, score, bound, best_move);
    }
    pub fn new_generation(&self) {
        self.tt.new_generation();
    }
}
