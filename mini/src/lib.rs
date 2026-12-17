#![cfg_attr(target_os = "none", no_std)]

pub mod api;
pub mod board;
pub mod eval;
#[cfg(target_os = "none")]
mod ffi;
pub mod movegen;
#[cfg(not(feature = "nnue"))]
mod pst;
pub mod search;
