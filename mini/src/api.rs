//! What the Python module and the tools call. Text goes into `out`, the
//! return value is its length or an error.

use crate::board::{Board, Move};
use crate::movegen::{legal_moves, MoveBuf};
use crate::search::Searcher;
pub use crate::search::Limits;

pub const BAD_INPUT: i32 = -1;
pub const NO_MEMORY: i32 = -2;

/// Space separated legal moves. 1400 bytes always suffice.
pub fn moves(fen: &str, out: &mut [u8]) -> i32 {
    let Some(mut b) = Board::from_fen(fen) else { return BAD_INPUT };
    let mut list = MoveBuf::new();
    legal_moves(&mut b, &mut list);
    let mut n = 0;
    for m in list.as_slice() {
        if n + 6 > out.len() {
            break;
        }
        if n > 0 {
            out[n] = b' ';
            n += 1;
        }
        n += m.write_uci(&mut out[n..]);
    }
    n as i32
}

/// The position after a move, as FEN.
pub fn play(fen: &str, uci: &str, out: &mut [u8]) -> i32 {
    let Some(mut b) = Board::from_fen(fen) else { return BAD_INPUT };
    let Some(m) = Move::from_uci(&mut b, uci) else { return BAD_INPUT };
    b.make(m);
    b.write_fen(out) as i32
}

pub fn in_check(fen: &str) -> i32 {
    match Board::from_fen(fen) {
        Some(b) => b.in_check() as i32,
        None => BAD_INPUT,
    }
}

/// The engine's move after `played` (UCI, space separated) from `fen`; empty if
/// the game is over.
pub fn best(fen: &str, played: &str, limits: Limits, arena: &mut [u8], out: &mut [u8]) -> i32 {
    let Some(board) = Board::from_fen(fen) else { return BAD_INPUT };
    let Some(mut searcher) = Searcher::new(arena, board, limits.keep_tt) else { return NO_MEMORY };
    for uci in played.split_ascii_whitespace() {
        searcher.push_history();
        let Some(m) = Move::from_uci(searcher.board, uci) else { return BAD_INPUT };
        searcher.board.make(m);
    }
    let found = searcher.think(limits);
    if found.best == Move::NONE {
        return 0;
    }
    let mut n = found.best.write_uci(out);
    if limits.info {
        for value in [found.score, found.depth] {
            out[n] = b' ';
            n += 1 + write_number(value, &mut out[n + 1..]);
        }
    }
    n as i32
}

fn write_number(value: i32, out: &mut [u8]) -> usize {
    let mut n = 0;
    if value < 0 {
        out[0] = b'-';
        n = 1;
    }
    let value = value.unsigned_abs();
    let mut unit = 1;
    while value / unit >= 10 {
        unit *= 10;
    }
    while unit > 0 {
        out[n] = b'0' + (value / unit % 10) as u8;
        n += 1;
        unit /= 10;
    }
    n
}
