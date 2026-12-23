//! Heap arrays that start on a cache line, so SIMD loads never straddle two.

use std::ops::{Deref, DerefMut};

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([u8; 64]);

/// Zeroed at first. Only for the plain integers the network consists of.
pub struct Aligned<T> {
    lines: Vec<Line>,
    len: usize,
    kind: std::marker::PhantomData<T>,
}

pub trait Int: Copy {}
impl Int for i8 {}
impl Int for i16 {}
impl Int for i32 {}

impl<T: Int> Aligned<T> {
    pub fn zeroed(len: usize) -> Self {
        let bytes = len * std::mem::size_of::<T>();
        Aligned { lines: crate::memory::big_table((bytes + 63) / 64, || Line([0; 64])), len, kind: std::marker::PhantomData }
    }
}

impl<T: Int> Deref for Aligned<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        // SAFETY: the lines hold at least `len` integers, any bits are valid
        // for those, and a line is aligned for all of them.
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr() as *const T, self.len) }
    }
}

impl<T: Int> DerefMut for Aligned<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr() as *mut T, self.len) }
    }
}
