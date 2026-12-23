//! Evaluations per second alone: walks the first moves and replies of some
//! positions like a search would, once with and once without evaluating.
//! Usage: evalspeed [network file]...

use std::sync::Arc;
use std::time::Instant;
use wizardbot_engine::eval::evaluate_raw;
use wizardbot_engine::movegen::generate_legal_moves;
use wizardbot_engine::nnue::Network;
use wizardbot_engine::position::*;

const FENS: [&str; 5] = [
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP2BPPP/R1BQ1RK1 w - - 4 9",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "6k1/5pp1/1r5p/2p1p3/2P1P3/1P4P1/5PKP/3R4 b - - 0 31",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
];

/// Returns the number of positions and something that depends on all values.
fn walk(pos: &mut Position, depth: u32, evaluate: bool) -> (u64, i64) {
    let (mut count, mut sum) = (1, if evaluate { evaluate_raw(pos) as i64 } else { 0 });
    if depth > 0 {
        let mut moves = MoveList::new();
        generate_legal_moves(pos, &mut moves);
        for &m in moves.as_slice() {
            pos.make_move(m);
            let (n, s) = walk(pos, depth - 1, evaluate);
            pos.unmake_move(m);
            count += n;
            sum += s;
        }
    }
    (count, sum)
}

/// The time for each stretch is the best of several rounds, so that other
/// programs on the machine matter little.
fn measure(name: &str, net: Option<Arc<Network>>) {
    const ROUNDS: usize = 15;
    let mut games = FENS.map(|fen| {
        let mut pos = Position::from_fen(fen).unwrap();
        pos.use_net(net.clone());
        evaluate_raw(&mut pos);
        pos
    });
    let mut best: Vec<[f64; 2]> = Vec::new();
    let mut result = (0, 0);
    for _ in 0..ROUNDS {
        for evaluate in [false, true] {
            result = (0, 0);
            let mut stretch = 0;
            for pos in &mut games {
                let mut moves = MoveList::new();
                generate_legal_moves(pos, &mut moves);
                for &m in moves.as_slice() {
                    let start = Instant::now();
                    pos.make_move(m);
                    let (n, s) = walk(pos, 2, evaluate);
                    pos.unmake_move(m);
                    let time = start.elapsed().as_secs_f64();
                    result = (result.0 + n, result.1 + s);
                    if stretch == best.len() {
                        best.push([f64::MAX; 2]);
                    }
                    let known = &mut best[stretch][evaluate as usize];
                    *known = known.min(time);
                    stretch += 1;
                }
            }
        }
    }
    let each = best.iter().map(|[without, with]| with - without).sum::<f64>() / result.0 as f64;
    println!("{name}: {} positions, {:.0} ns per evaluation, {:.2} million per second (check {})", result.0, each * 1e9, 1e-6 / each, result.1);
}

fn main() {
    measure("built-in", None);
    for path in std::env::args().skip(1) {
        let net = Network::load(&std::fs::read(&path).unwrap()).unwrap();
        measure(&path, Some(Arc::new(net)));
    }
}
