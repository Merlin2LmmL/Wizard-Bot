//! C interface for the MicroPython shim.

use crate::api::{self, Limits};
use core::slice;

/// The search recurses deeper than MicroPython's C stack allows, so it gets
/// its own at the end of the caller's buffer.
const STACK: usize = 10 * 1024;

core::arch::global_asm!(
    ".section .text.wbm_on_stack",
    ".global wbm_on_stack",
    ".thumb_func",
    "wbm_on_stack:",
    "push {{r4, lr}}",
    "mov r4, sp",
    "mov sp, r0",
    "mov r0, r2",
    "blx r1",
    "mov sp, r4",
    "pop {{r4, pc}}",
);

extern "C" {
    fn wbm_on_stack(top: *mut u8, f: extern "C" fn(&mut Request), arg: &mut Request);
}

#[repr(C)]
pub struct Request {
    fen: *const u8,
    fen_len: usize,
    played: *const u8,
    played_len: usize,
    nodes: u32,
    ms: u32,
    noise: u32,
    seed: u32,
    flags: u32,
    arena: *mut u8,
    arena_len: usize,
    out: *mut u8,
    out_len: usize,
    result: i32,
}

unsafe fn text<'a>(p: *const u8, len: usize) -> &'a str {
    core::str::from_utf8(slice::from_raw_parts(p, len)).unwrap_or("")
}

extern "C" fn run(r: &mut Request) {
    unsafe {
        let limits = Limits {
            nodes: r.nodes,
            ms: r.ms,
            noise: r.noise,
            seed: r.seed,
            keep_tt: r.flags & 1 != 0,
            watch_buttons: r.flags & 2 != 0,
            info: r.flags & 4 != 0,
        };
        r.result = api::best(
            text(r.fen, r.fen_len),
            text(r.played, r.played_len),
            limits,
            slice::from_raw_parts_mut(r.arena, r.arena_len),
            slice::from_raw_parts_mut(r.out, r.out_len),
        );
    }
}

#[no_mangle]
pub unsafe extern "C" fn wbm_best(r: &mut Request) -> i32 {
    if r.arena_len <= STACK {
        return api::NO_MEMORY;
    }
    r.arena_len -= STACK;
    let top = (r.arena as usize + r.arena_len + STACK) & !7;
    wbm_on_stack(top as *mut u8, run, r);
    r.result
}

#[no_mangle]
pub unsafe extern "C" fn wbm_moves(fen: *const u8, len: usize, out: *mut u8, cap: usize) -> i32 {
    api::moves(text(fen, len), slice::from_raw_parts_mut(out, cap))
}

#[no_mangle]
pub unsafe extern "C" fn wbm_play(fen: *const u8, len: usize, uci: *const u8, uci_len: usize, out: *mut u8, cap: usize) -> i32 {
    api::play(text(fen, len), text(uci, uci_len), slice::from_raw_parts_mut(out, cap))
}

#[no_mangle]
pub unsafe extern "C" fn wbm_check(fen: *const u8, len: usize) -> i32 {
    api::in_check(text(fen, len))
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
