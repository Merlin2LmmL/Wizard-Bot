//! Makes unbalanced openings for test matches: a few random moves on top of
//! the positions of a balanced book, kept when one side ends up clearly better
//! but not winning. Fewer draws, so a test needs fewer games.
//!
//! usage: mkbook <book.epd> <count> <seed>

use std::collections::HashSet;
use wizardbot_engine::movegen::generate_legal_moves;
use wizardbot_engine::position::*;
use wizardbot_engine::uci::{handle_uci_line, EngineState};

const LOW: i32 = 80;
const HIGH: i32 = 150;

fn to_fen(pos: &Position) -> String {
    let mut fen = String::new();
    for rank in (0..8).rev() {
        let mut empty = 0;
        for file in 0..8 {
            match pos.piece_at(rank * 8 + file) {
                Some((c, pt)) => {
                    if empty > 0 {
                        fen += &empty.to_string();
                        empty = 0;
                    }
                    let ch = b"pnbrqk"[pt as usize] as char;
                    fen.push(if c == Color::White { ch.to_ascii_uppercase() } else { ch });
                }
                None => empty += 1,
            }
        }
        if empty > 0 {
            fen += &empty.to_string();
        }
        if rank > 0 {
            fen.push('/');
        }
    }
    fen += if pos.side_to_move == Color::White { " w " } else { " b " };
    let rights: String = "KQkq".chars().zip([CR_WK, CR_WQ, CR_BK, CR_BQ]).filter(|&(_, bit)| pos.castling_rights & bit != 0).map(|(c, _)| c).collect();
    fen += if rights.is_empty() { "-" } else { &rights };
    match pos.ep_square {
        Some(s) => fen + &format!(" {}{}", (b'a' + s % 8) as char, s / 8 + 1),
        None => fen + " -",
    }
}

/// Score in centipawns of a short search, None for mates and book positions.
fn judge(engine: &mut EngineState, fen: &str, nodes: u32) -> Option<i32> {
    let mut score = None;
    for command in ["ucinewgame".to_string(), format!("position fen {fen} 0 20"), format!("go nodes {nodes}")] {
        handle_uci_line(engine, &command, |line| {
            let mut words = line.split(' ').skip_while(|&w| w != "score");
            match (words.next(), words.next(), words.next()) {
                (Some(_), Some("cp"), Some(v)) => score = v.parse().ok(),
                (Some(_), Some("mate"), _) => score = None,
                _ => {}
            }
        });
    }
    score
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let starts: Vec<String> = std::fs::read_to_string(&args[1])
        .expect("cannot read the book")
        .lines()
        .map(|l| l.split(' ').take(4).collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect();
    let count: usize = args[2].parse().expect("count");
    let mut seed = args[3].parse::<u64>().expect("seed").wrapping_mul(0x9E3779B97F4A7C15) | 1;
    let mut below = move |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };

    let mut engine = wizardbot_engine::native_init();
    handle_uci_line(&mut engine, "setoption name Threads value 1", |_| {});
    handle_uci_line(&mut engine, "setoption name Hash value 16", |_| {});

    let mut seen = HashSet::new();
    let mut kept = 0;
    while kept < count {
        let mut pos = Position::from_fen(&format!("{} 0 1", starts[below(starts.len())])).unwrap();
        for _ in 0..2 + below(3) {
            let mut list = MoveList::new();
            generate_legal_moves(&pos, &mut list);
            if list.count == 0 {
                break;
            }
            pos.make_move(list.as_slice()[below(list.count as usize)]);
        }
        let fen = to_fen(&pos);
        if !seen.insert(fen.clone()) {
            continue;
        }
        // a cheap look sorts out most, a longer one confirms
        let unbalanced = |s: Option<i32>, slack: i32| s.is_some_and(|s| (LOW - slack..=HIGH + slack).contains(&s.abs()));
        if unbalanced(judge(&mut engine, &fen, 8_000), 30) && unbalanced(judge(&mut engine, &fen, 150_000), 0) {
            println!("{fen}");
            kept += 1;
        }
    }
}
