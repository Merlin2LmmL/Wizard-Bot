//! Self-play with the big engine; writes quiet positions with their scores.
//!
//! Record (72 bytes): 32 u16 pieces as (color * 6 + type) * 64 + square
//! (unused 0xFFFF), side to move, 0, i16 score and i8 result (both for the
//! side to move), 0 padding.
//!
//! usage: label <seed> <depth> <seconds> <output>

use std::io::{BufWriter, Write};
use std::sync::atomic::Ordering;
use std::time::Instant;
use wizardbot_engine::movegen::{generate_legal_moves, is_in_check};
use wizardbot_engine::position::{Color, MoveList, Position};
use wizardbot_engine::search::{self, iterative_deepening, SearchLimits, SearchState};

fn record(pos: &Position, score: i32, result: i8) -> [u8; 72] {
    let mut out = [0u8; 72];
    out[..64].fill(0xFF);
    let mut n = 0;
    for sq in 0..64u8 {
        if let Some((color, pt)) = pos.piece_at(sq) {
            let f = (color.idx() * 6 + pt as usize) as u16 * 64 + sq as u16;
            out[n * 2..n * 2 + 2].copy_from_slice(&f.to_le_bytes());
            n += 1;
        }
    }
    out[64] = pos.side_to_move.idx() as u8;
    out[66..68].copy_from_slice(&(score.clamp(-32000, 32000) as i16).to_le_bytes());
    out[68] = result as u8;
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut rng = args[1].parse::<u64>().unwrap().wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let depth: i32 = args[2].parse().unwrap();
    let seconds: u64 = args[3].parse().unwrap();
    let mut out = BufWriter::new(std::fs::File::create(&args[4]).unwrap());
    let mut rand = move |n: u64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng % n
    };

    search::THREADS.store(1, Ordering::Relaxed);
    search::HASH_MB.store(16, Ordering::Relaxed);
    let mut state = SearchState::new();
    let start = Instant::now();

    while start.elapsed().as_secs() < seconds {
        let mut pos = Position::startpos();
        // random openings, some long enough to leave the board lopsided
        let plies = 6 + rand(10);
        for _ in 0..plies {
            let mut list = MoveList::new();
            generate_legal_moves(&pos, &mut list);
            if list.count == 0 {
                break;
            }
            pos.make_move(list.as_slice()[rand(list.count as u64) as usize]);
        }

        let mut kept = Vec::new();
        let mut result_white = 0i8;
        let mut decided = 0;
        for _ in 0..300 {
            let mut list = MoveList::new();
            generate_legal_moves(&pos, &mut list);
            let in_check = is_in_check(&pos, pos.side_to_move);
            let white = pos.side_to_move == Color::White;
            if list.count == 0 {
                if in_check {
                    result_white = if white { -1 } else { 1 };
                }
                break;
            }
            let repeats = pos.undo_stack.iter().filter(|u| u.prev_zobrist == pos.zobrist_key).count();
            if pos.halfmove_clock >= 100 || search::is_insufficient_material(&pos) || repeats >= 2 {
                break;
            }
            state.local.stopped = false;
            let limits = SearchLimits { max_depth: depth, deadline_ms: f64::MAX };
            let token = search::GO_TOKEN.load(Ordering::SeqCst);
            let best = iterative_deepening(&mut pos, &mut state, limits, token, |_| {});
            let score = state.local.root_score;
            if best.is_null() {
                break;
            }
            decided = if score.abs() >= 2500 { decided + 1 } else { 0 };
            if decided >= 4 {
                result_white = if white == (score > 0) { 1 } else { -1 };
                break;
            }
            if !in_check && !best.flag().is_capture() && !best.flag().is_promotion() && score.abs() < 3000 {
                kept.push((pos.clone(), score));
            }
            pos.make_move(best);
        }
        for (p, score) in &kept {
            let result = if p.side_to_move == Color::White { result_white } else { -result_white };
            out.write_all(&record(p, *score, result)).unwrap();
        }
        out.flush().unwrap();
    }
}
