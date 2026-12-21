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
    pub depth: i32,
    pub score: i32,
    pub eval: i32,
    pub bound: Bound,
    /// Low 16 bits of the move (from, to, flag); 0 = no move.
    pub best_move: u16,
    pub generation: u8,
    /// The position was on a principal variation when stored.
    pub pv: bool,
}

// A slot is two atomic u64 words: `data` packs the entry and `check` is
// key ^ data. A torn read (another thread wrote between our two loads)
// fails the `check ^ data == key` test and is treated as a miss, so no
// locks are needed.
//   data: move:16 | score:16 | eval:16 | pv:1 | depth:7 | bound:2 | generation:6
#[repr(C)]
struct Slot {
    check: AtomicU64,
    data: AtomicU64,
}

const EMPTY_DATA: u64 = 0;

#[inline(always)]
fn pack(depth: i32, score: i32, eval: i32, bound: Bound, best_move: u16, pv: bool, gen: u8) -> u64 {
    let b = match bound {
        Bound::Exact => 0u64,
        Bound::Lower => 1,
        Bound::Upper => 2,
    };
    // depth is stored +1; an entry holding nothing but the eval has depth -1
    ((best_move as u64) << 48)
        | ((score as i16 as u16 as u64) << 32)
        | ((eval as i16 as u16 as u64) << 16)
        | ((pv as u64) << 15)
        | (((depth + 1).clamp(0, 127) as u64) << 8)
        | (b << 6)
        | (gen as u64 & 0x3F)
}

#[inline(always)]
fn unpack(d: u64) -> TTEntry {
    TTEntry {
        best_move: (d >> 48) as u16,
        score: (d >> 32) as u16 as i16 as i32,
        eval: (d >> 16) as u16 as i16 as i32,
        depth: ((d >> 8) & 0x7F) as i32 - 1,
        bound: match (d >> 6) & 3 {
            0 => Bound::Exact,
            1 => Bound::Lower,
            _ => Bound::Upper,
        },
        generation: (d & 0x3F) as u8,
        pv: (d >> 15) & 1 != 0,
    }
}

/// Slots per bucket: 4 x 16 bytes = one 64-byte cache line.
const TT_BUCKET_SIZE: usize = 4;

#[repr(align(64))]
struct Bucket([Slot; TT_BUCKET_SIZE]);

/// Asks the kernel to back the table with 2 MB pages: probes are random
/// accesses, so with 4 KB pages most of them also miss the TLB.
#[cfg(target_os = "linux")]
fn use_huge_pages(addr: usize, len: usize) {
    extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    const MADV_HUGEPAGE: i32 = 14;
    const HUGE: usize = 2 << 20;
    let start = (addr + HUGE - 1) & !(HUGE - 1);
    let end = (addr + len) & !(HUGE - 1);
    if end > start {
        unsafe { madvise(start as *mut std::ffi::c_void, end - start, MADV_HUGEPAGE) };
    }
}

#[cfg(not(target_os = "linux"))]
fn use_huge_pages(_addr: usize, _len: usize) {}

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
        use_huge_pages(buckets.as_mut_ptr() as usize, bucket_count * bucket_bytes);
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
                return Some(unpack(d));
            }
        }
        None
    }
    /// Takes a ply off an entry's depth.
    pub(crate) fn penalize(&self, key: u64) {
        for slot in self.buckets[self.bucket_idx(key)].0.iter() {
            let d = slot.data.load(Ordering::Relaxed);
            if d != EMPTY_DATA && slot.check.load(Ordering::Relaxed) ^ d == key {
                let e = unpack(d);
                if e.depth > 0 {
                    let new = pack(e.depth - 1, e.score, e.eval, e.bound, e.best_move, e.pv, e.generation);
                    slot.data.store(new, Ordering::Relaxed);
                    slot.check.store(key ^ new, Ordering::Relaxed);
                }
                return;
            }
        }
    }
    pub(crate) fn store(&self, key: u64, depth: i32, score: i32, eval: i32, bound: Bound, mut best_move: u16, pv: bool) {
        let bucket = &self.buckets[self.bucket_idx(key)].0;
        let gen = self.generation.load(Ordering::Relaxed);

        let mut replace = 0;
        let mut worst_value = i32::MAX;
        for (i, slot) in bucket.iter().enumerate() {
            let d = slot.data.load(Ordering::Relaxed);
            if d == EMPTY_DATA {
                replace = i;
                break;
            }
            let old = unpack(d);
            if slot.check.load(Ordering::Relaxed) ^ d == key {
                // Same position: don't let a much shallower bound replace a
                // deeper result from this search.
                if bound != Bound::Exact && old.generation == gen && depth + 3 < old.depth {
                    return;
                }
                if best_move == 0 {
                    best_move = old.best_move;
                }
                replace = i;
                break;
            }
            let age = (gen.wrapping_sub(old.generation) & 0x3F) as i32;
            let value = old.depth - 8 * age;
            if value < worst_value {
                worst_value = value;
                replace = i;
            }
        }
        let new = pack(depth, score, eval, bound, best_move, pv, gen);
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
    pub fn store(&self, key: u64, depth: i32, score: i32, eval: i32, bound: Bound, best_move: u16, pv: bool) {
        self.tt.store(key, depth, score, eval, bound, best_move, pv);
    }
    pub fn new_generation(&self) {
        self.tt.new_generation();
    }
}
