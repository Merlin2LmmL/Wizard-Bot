//! Training data from games the engine plays against itself, as the plain
//! positions, so any kind of network can be trained on them.
//!
//! Record (32 bytes): u64 occupied squares, 32 half bytes with the pieces on
//! them in that order (piece type 0..=5, plus 8 for black; low half first),
//! i16 score of the search and i16 bare eval (both for the side to move, in
//! the network's units), i8 result for the side to move (-1/0/1), u8 side to
//! move (0 white), u16 half moves played.

use crate::movegen::{generate_legal_moves, is_in_check};
use crate::position::*;
use crate::search::{is_insufficient_material, Limits, Search, Signals};
use std::io::Write;

pub const RECORD_BYTES: usize = 32;

pub fn record(pos: &Position, score: i32, eval: i32, result: i8) -> [u8; RECORD_BYTES] {
    let mut out = [0; RECORD_BYTES];
    out[..8].copy_from_slice(&pos.occ_all.to_le_bytes());
    let mut n = 0;
    for square in 0..64 {
        if let Some((color, piece)) = pos.piece_at(square) {
            out[8 + n / 2] |= (piece as u8 | (color.idx() as u8) << 3) << (n % 2 * 4);
            n += 1;
        }
    }
    let short = |v: i32| (v.clamp(-32000, 32000) as i16).to_le_bytes();
    out[24..26].copy_from_slice(&short(score));
    out[26..28].copy_from_slice(&short(eval));
    out[28] = result as u8;
    out[29] = pos.side_to_move.idx() as u8;
    out[30..].copy_from_slice(&(pos.ply() as u16).to_le_bytes());
    out
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// The position of a record as a FEN, without what the record doesn't say.
pub fn board_of(record: &[u8]) -> String {
    let occupied = u64::from_le_bytes(record[..8].try_into().unwrap());
    let mut board = [None; 64];
    let squares = (0..64).filter(|s| occupied >> s & 1 != 0);
    for (n, square) in squares.enumerate() {
        let piece = record[8 + n / 2] >> (n % 2 * 4) & 15;
        let letter = b"pnbrqk"[(piece & 7) as usize] as char;
        board[square] = Some(if piece < 8 { letter.to_ascii_uppercase() } else { letter });
    }
    let rank = |r: usize| {
        let (mut text, mut empty) = (String::new(), 0);
        for square in board[r * 8..r * 8 + 8].iter().chain([&Some('/')]) {
            match square {
                None => empty += 1,
                Some(letter) => {
                    if empty > 0 {
                        text += &empty.to_string();
                        empty = 0;
                    }
                    text.push(*letter);
                }
            }
        }
        text
    };
    let ranks: String = (0..8).rev().map(rank).collect();
    format!("{} {} - - 0 1", ranks.trim_end_matches('/'), if record[29] == 0 { "w" } else { "b" })
}

/// Plays `games` games at a fixed depth (from 1000 up: that many nodes per
/// move) and appends every quiet position to `out`.
/// Returns the number of positions written.
pub fn generate<W: Write>(games: usize, depth: i32, seed: u64, out: &mut W) -> usize {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let limits = if depth >= 1000 { Limits::nodes(depth as u64) } else { Limits::depth(depth) };
    let mut written = 0;
    let mut search = Search::new(32, 1);
    for _ in 0..games {
        let mut pos = Position::startpos();
        // random opening so the games differ
        let random_plies = 8 + (rng.next() % 3) as usize;
        let mut ok = true;
        for _ in 0..random_plies {
            let mut list = MoveList::new();
            generate_legal_moves(&pos, &mut list);
            if list.count == 0 {
                ok = false;
                break;
            }
            let m = list.as_slice()[(rng.next() % list.count as u64) as usize];
            pos.make_move(m);
        }
        if !ok {
            continue;
        }

        let mut kept: Vec<([u8; RECORD_BYTES], Color)> = Vec::new();
        let mut result_white: i8 = 0;
        let mut winning_streak = 0;
        let mut last_leader = 0;
        let mut first = true;
        for _ply in 0..400 {
            let mut list = MoveList::new();
            generate_legal_moves(&pos, &mut list);
            let in_check = is_in_check(&pos, pos.side_to_move);
            if list.count == 0 {
                if in_check {
                    result_white = if pos.side_to_move == Color::White { -1 } else { 1 };
                }
                break;
            }
            let repeats = pos.undo_stack.iter().filter(|u| u.prev_zobrist == pos.zobrist_key).count();
            if pos.halfmove_clock >= 100 || is_insufficient_material(&pos) || repeats >= 2 {
                break;
            }
            let outcome = search.run(&pos, &limits, &Signals::default(), |_| {});
            let (best, score) = (outcome.best, outcome.score);
            // random moves often lose at once; such games teach little
            if first && score.abs() > 700 {
                break;
            }
            first = false;
            // adjudicate clearly decided games
            let for_white = if pos.side_to_move == Color::White { score } else { -score };
            let leader = if for_white.abs() >= 2500 { for_white.signum() } else { 0 };
            winning_streak = if leader == last_leader { winning_streak + 1 } else { 1 };
            last_leader = leader;
            if leader != 0 && winning_streak >= 5 {
                result_white = leader as i8;
                break;
            }
            if !in_check && !best.flag().is_capture() && !best.flag().is_promotion() && score.abs() < 6500 {
                let eval = crate::eval::evaluate_raw(&mut pos);
                kept.push((record(&pos, score, eval, 0), pos.side_to_move));
            }
            pos.make_move(best);
        }
        for (record, side) in &mut kept {
            record[28] = if *side == Color::White { result_white } else { -result_white } as u8;
            out.write_all(record).unwrap();
            written += 1;
        }
    }
    written
}
