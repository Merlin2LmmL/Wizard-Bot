// Turns positions of earlier games into many new ones, one to three random
// moves away, and lets a short search say what they are worth. The result of
// these records is 2, for unknown.
// With 0 new ones each it is every quiet move from the position instead, and
// the ply says which position they came from. With a doubt from 1 to 7 most
// positions the network is surer about are left out. With a depth it is all
// positions inside the search that were searched that deep.
// usage: label <records> <output> <first record> <records> <new ones each> <nodes> <seed> [own network] [doubt] [depth]
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::Arc;
use wizardbot_engine::datagen::{board_of, record, RECORD_BYTES};
use wizardbot_engine::eval::evaluate_with_doubt;
use wizardbot_engine::movegen::{generate_legal_moves, is_in_check};
use wizardbot_engine::nnue::Network;
use wizardbot_engine::position::{MoveList, Position};
use wizardbot_engine::search::{is_quiet, Limits, Search, Signals};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let number = |i: usize| args[i].parse::<u64>().unwrap();
    let (first, count, variants, nodes, seed) = (number(3), number(4), number(5), number(6), number(7));
    let net = args.get(8).map(|path| Arc::new(Network::load(&std::fs::read(path).unwrap()).unwrap()));
    let mut file = std::fs::File::open(&args[1]).unwrap();
    file.seek(SeekFrom::Start(first * RECORD_BYTES as u64)).unwrap();
    let mut data = Vec::new();
    file.take(count * RECORD_BYTES as u64).read_to_end(&mut data).unwrap();

    let mut dice = (first + 1).wrapping_mul(0xD134_2543_DE82_EF95) ^ seed.wrapping_mul(0xA076_1D64_78BD_642F) | 1;
    let mut roll = |n: usize| {
        dice ^= dice << 13;
        dice ^= dice >> 7;
        dice ^= dice << 17;
        (dice % n as u64) as usize
    };
    let doubtful: u8 = args.get(9).map_or(0, |v| v.parse().unwrap());
    let mut out = BufWriter::new(std::fs::File::create(&args[2]).unwrap());
    let mut search = Search::new(4, 1);
    let limits = Limits::nodes(nodes);
    let deep: Option<i32> = args.get(10).map(|v| v.parse().unwrap());
    if let Some(depth) = deep {
        search.harvest(depth);
    }
    let (start, mut written) = (std::time::Instant::now(), 0);
    for (family, r) in data.chunks_exact(RECORD_BYTES).enumerate() {
        let from = Position::from_fen(&board_of(r)).unwrap();
        if variants == 0 {
            let mut list = MoveList::new();
            generate_legal_moves(&from, &mut list);
            for m in list.as_slice() {
                let mut pos = from.clone();
                pos.use_net(net.clone());
                pos.make_move(*m);
                if m.flag().is_capture() || m.flag().is_promotion() || is_in_check(&pos, pos.side_to_move) {
                    continue;
                }
                let score = search.run(&pos, &limits, &Signals::default(), |_| {}).score.clamp(-6000, 6000);
                let eval = wizardbot_engine::eval::evaluate_raw(&mut pos).clamp(-6000, 6000);
                let mut line = record(&pos, score, eval, 2);
                line[30..32].copy_from_slice(&(family as u16).to_le_bytes());
                out.write_all(&line).unwrap();
                written += 1;
            }
        }
        for _ in 0..variants {
            let mut pos = from.clone();
            pos.use_net(net.clone());
            for _ in 0..=roll(3) {
                let mut list = MoveList::new();
                generate_legal_moves(&pos, &mut list);
                if list.count == 0 {
                    break;
                }
                pos.make_move(list.as_slice()[roll(list.count)]);
            }
            if is_in_check(&pos, pos.side_to_move) {
                continue;
            }
            if !is_quiet(&pos) {
                continue;
            }
            if doubtful > 0 && roll(8) > 0 && evaluate_with_doubt(&mut pos).1 < doubtful {
                continue;
            }
            let outcome = search.run(&pos, &limits, &Signals::default(), |_| {});
            if deep.is_some() {
                for r in search.harvested() {
                    out.write_all(&r).unwrap();
                    written += 1;
                }
                continue;
            }
            if outcome.best.is_null() || outcome.score.abs() >= 4000 {
                continue;
            }
            // A random move is often a mistake, so whoever moves next is better
            // off than positions from games would have it. Two moves later the
            // mistake has been answered.
            let mut score = outcome.score;
            for m in [Some(outcome.best), outcome.reply].into_iter().flatten() {
                pos.make_move(m);
                score = -score;
                if is_in_check(&pos, pos.side_to_move) || !is_quiet(&pos) {
                    continue;
                }
                let eval = wizardbot_engine::eval::evaluate_raw(&mut pos);
                out.write_all(&record(&pos, score, eval, 2)).unwrap();
                written += 1;
            }
        }
    }
    eprintln!("{written} positions, {:.0} per second", written as f64 / start.elapsed().as_secs_f64());
}
