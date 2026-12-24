//! Containers for the hot paths: big tables on big pages, and short lists that
//! cost nothing to set up.

use std::mem::MaybeUninit;

/// Large tables are read at random: with 4 KB pages most of those reads also
/// miss the TLB, so ask the kernel to back them with 2 MB pages. Has to happen
/// before the memory is first written to.
#[cfg(all(target_os = "linux", not(target_arch = "wasm32")))]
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

#[cfg(not(all(target_os = "linux", not(target_arch = "wasm32"))))]
fn use_huge_pages(_addr: usize, _len: usize) {}

/// A table of `len` entries made by `fill`.
pub fn big_table<T>(len: usize, fill: impl FnMut() -> T) -> Vec<T> {
    let mut table = Vec::with_capacity(len);
    use_huge_pages(table.as_mut_ptr() as usize, len * std::mem::size_of::<T>());
    table.resize_with(len, fill);
    table
}

/// A value of which only what `set` writes means something. Made like this and
/// not from its parts, because the compiler clears those first.
///
/// SAFETY: everything else in it has to be `MaybeUninit`.
#[inline(always)]
pub unsafe fn partly<T>(set: impl FnOnce(*mut T)) -> T {
    let mut value = MaybeUninit::uninit();
    set(value.as_mut_ptr());
    value.assume_init()
}

/// A list of at most `N` entries that lives on the stack.
pub struct Stack<T: Copy, const N: usize> {
    entries: [MaybeUninit<T>; N],
    len: usize,
}

impl<T: Copy, const N: usize> Stack<T, N> {
    #[inline(always)]
    pub fn new() -> Self {
        // SAFETY: `len` says which entries mean something.
        unsafe { partly(|list: *mut Self| (*list).len = 0) }
    }
    #[inline(always)]
    pub fn clear(&mut self) {
        self.len = 0;
    }
    #[inline(always)]
    pub fn push(&mut self, entry: T) {
        self.entries[self.len] = MaybeUninit::new(entry);
        self.len += 1;
    }
    /// Without a branch that depends on `wanted`.
    #[inline(always)]
    pub fn push_if(&mut self, wanted: bool, entry: T) {
        self.entries[self.len] = MaybeUninit::new(entry);
        self.len += wanted as usize;
    }
    #[inline(always)]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: everything below len has been pushed.
        unsafe { std::slice::from_raw_parts(self.entries.as_ptr() as *const T, self.len) }
    }
}

/// Has the processor load the cache line at this address in the meantime.
#[inline(always)]
pub fn fetch_soon<T>(at: *const T) {
    // SAFETY: prefetching has no effect on memory, whatever the address.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        _mm_prefetch::<_MM_HINT_T0>(at as *const i8);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = at;
}
