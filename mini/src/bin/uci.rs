//! Just enough UCI to play test games on a PC.
//! Arguments: --nodes N (instead of the GUI's), --noise CP

use std::io::BufRead;
use wbm_engine::board::{Board, Move};
use wbm_engine::search::{Limits, Searcher};

const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| args.iter().position(|a| a == name).and_then(|i| args[i + 1].parse::<u32>().ok());
    let (nodes, noise) = (arg("--nodes"), arg("--noise").unwrap_or(0));
    let mut fen = START.to_string();
    let mut played: Vec<String> = Vec::new();
    let mut seed = std::process::id();
    // the same memory the engine has on the controller
    let mut arena = vec![0u8; 38 * 1024];

    for line in std::io::stdin().lock().lines().map_while(Result::ok) {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.first().copied() {
            Some("uci") => {
                println!("id name WizardBot Mini");
                for (name, param) in wbm_engine::params::ALL {
                    println!("option name {name} type spin default {} min -9999 max 9999", param.get());
                }
                println!("uciok");
            }
            Some("setoption") if words.len() == 5 => {
                if let (Some((_, param)), Ok(v)) = (wbm_engine::params::ALL.iter().find(|p| p.0 == words[2]), words[4].parse()) {
                    param.set(v);
                }
            }
            Some("isready") => println!("readyok"),
            Some("position") => {
                let at = words.iter().position(|&w| w == "moves").unwrap_or(words.len());
                fen = if words[1] == "startpos" { START.to_string() } else { words[2..at].join(" ") };
                played = words.iter().skip(at + 1).map(|s| s.to_string()).collect();
            }
            Some("eval") => {
                let b = Board::from_fen(&fen).unwrap();
                println!("eval {}", b.eval.value(b.side));
            }
            Some("go") => {
                let value = |name: &str| words.iter().position(|&w| w == name).and_then(|i| words[i + 1].parse::<u32>().ok());
                seed = seed.wrapping_add(0x9E37_79B9);
                let limits = Limits {
                    nodes: nodes.or(value("nodes")).unwrap_or(u32::MAX),
                    ms: value("movetime").unwrap_or(0),
                    noise,
                    seed,
                    ..Limits::nodes(0)
                };
                let mut s = Searcher::new(&mut arena, Board::from_fen(&fen).unwrap(), false).unwrap();
                for uci in &played {
                    s.push_history();
                    let m = Move::from_uci(s.board, uci).unwrap();
                    s.board.make(m);
                }
                let out = s.think(limits);
                let mut text = [0u8; 5];
                let len = out.best.write_uci(&mut text);
                println!("info depth {} score cp {} nodes {}", out.depth, out.score, out.nodes);
                println!("bestmove {}", std::str::from_utf8(&text[..len]).unwrap());
            }
            Some("quit") => break,
            _ => {}
        }
    }
}
