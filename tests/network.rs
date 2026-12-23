//! Our own network against a plain calculation from its description, on made up
//! networks of all sizes. With OWNNET=file and PROBE=file (lines
//! "FEN;value;draw;doubt") the numbers of a real one are checked, too.

use std::collections::HashMap;
use std::sync::Arc;
use wizardbot_engine::bitboard::*;
use wizardbot_engine::movegen::*;
use wizardbot_engine::nnue::{Evaluation, Network};
use wizardbot_engine::position::*;

const FENS: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 4",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "8/8/k7/3qQ3/8/8/8/4K3 w - - 0 1",
];

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 20) % n as u64) as usize
    }
    fn within(&mut self, limit: i32) -> i32 {
        self.below(2 * limit as usize + 1) as i32 - limit
    }
}

const HIDDEN: usize = 32;
const STACKS: usize = 8;

/// By side and type of the attacker and of its victim, from and to.
type Attacks = HashMap<([usize; 2], [usize; 2], usize, usize), usize>;

const ATTACKS: usize = 59808;
const PAWN_PAIRS: usize = 96 * 95 / 2;

/// A network as plain lists of numbers.
struct Plain {
    states: usize,
    zones: usize,
    /// Numbers of attacks, if the network has inputs about pairs of pieces.
    attacks: Option<Attacks>,
    width: usize,
    scale: i32,
    bias: Vec<i16>,
    columns: Vec<i16>,
    direct: Vec<i32>,
    layers: Vec<[(Vec<i32>, Vec<i8>); 3]>,
}

impl Plain {
    fn random(states: usize, zones: usize, pairs: bool, width: usize, rng: &mut Rng) -> Plain {
        let inputs = states * zones * 768 + if pairs { ATTACKS + PAWN_PAIRS } else { 0 };
        let mut layer = |outputs: usize, inputs: usize, limit: i32| {
            let bias = (0..outputs).map(|_| rng.within(3000)).collect();
            (bias, (0..outputs * inputs).map(|_| rng.within(limit) as i8).collect())
        };
        let layers = (0..STACKS).map(|_| [layer(HIDDEN, width, 12), layer(HIDDEN, 2 * HIDDEN, 127), layer(3, 4 * HIDDEN, 127)]).collect();
        Plain {
            states,
            zones,
            attacks: pairs.then(number_attacks),
            width,
            scale: 340,
            bias: (0..width).map(|_| rng.within(150) as i16).collect(),
            columns: (0..inputs * width).map(|_| rng.within(60) as i16).collect(),
            direct: (0..inputs * STACKS).map(|_| rng.within(4000)).collect(),
            layers,
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let mut out = if self.attacks.is_none() { b"WIZARD01" } else { b"WIZARD02" }.to_vec();
        for n in [self.states, self.zones, self.width, HIDDEN, STACKS] {
            out.extend((n as u32).to_le_bytes());
        }
        out.extend(self.scale.to_le_bytes());
        out.extend(self.bias.iter().chain(&self.columns).flat_map(|v| v.to_le_bytes()));
        out.extend(self.direct.iter().flat_map(|v| v.to_le_bytes()));
        for (bias, weights) in self.layers.iter().flatten() {
            out.extend(bias.iter().flat_map(|v| v.to_le_bytes()));
            out.extend(weights.iter().map(|&v| v as u8));
        }
        out
    }

    fn zone(&self, king: usize) -> usize {
        let (rank, file) = (king / 8, king % 8 - 4);
        match self.zones {
            1 => 0,
            4 => [file / 2, 2, 2, 3, 3, 3, 3, 3][rank],
            8 => [file, 4 + file / 2, 6, 6, 7, 7, 7, 7][rank],
            _ => rank * 4 + file,
        }
    }

    fn inputs(&self, pos: &Position, view: Color) -> Vec<usize> {
        let mut turn = if view == Color::Black { 56 } else { 0 };
        if pos.king_square[view.idx()] % 8 < 4 {
            turn ^= 7;
        }
        let zone = self.zone((pos.king_square[view.idx()] ^ turn) as usize);
        let mut inputs = Vec::new();
        for square in 0..64 {
            let Some((color, piece)) = pos.piece_at(square) else { continue };
            let enemies = attackers_of(pos, color.opponent(), square, pos.occ_all);
            let pawns = enemies & pos.pieces[color.opponent().idx()][PieceType::Pawn as usize];
            let friends = attackers_of(pos, color, square, pos.occ_all);
            let attacked = (enemies != 0) as usize + (self.states == 6 && pawns != 0) as usize;
            let state = if self.states == 1 { 0 } else { 2 * attacked + (friends != 0) as usize };
            let kind = 2 * piece as usize + (color != view) as usize;
            inputs.push(((zone * self.states + state) * 12 + kind) * 64 + (square ^ turn) as usize);
        }
        self.pairs(pos, view, turn, &mut inputs);
        inputs
    }

    fn pairs(&self, pos: &Position, view: Color, turn: u8, inputs: &mut Vec<usize>) {
        let Some(attacks) = &self.attacks else { return };
        let first = self.states * self.zones * 768;
        let pieces: Vec<([usize; 2], u8)> = (0..64)
            .filter_map(|s| pos.piece_at(s).map(|(color, piece)| ([(color != view) as usize, piece as usize], s)))
            .collect();
        for &(a, from) in &pieces {
            let color = if a[0] == 0 { view } else { view.opponent() };
            for &(b, to) in &pieces {
                let (x, y) = ((from ^ turn) as usize, (to ^ turn) as usize);
                if attackers_of(pos, color, to, pos.occ_all) >> from & 1 == 1 {
                    inputs.extend(attacks.get(&(a, b, x, y)).map(|n| first + n));
                }
                if a[1] == 0 && b[1] == 0 && from > to && (x % 8).abs_diff(y % 8) <= 1 {
                    let (x, y) = (48 * a[0] + x - 8, 48 * b[0] + y - 8);
                    inputs.push(first + ATTACKS + x.max(y) * (x.max(y) - 1) / 2 + x.min(y));
                }
            }
        }
    }

    fn evaluate(&self, pos: &Position) -> [i32; 3] {
        let stack = (pos.occ_all.count_ones() as usize - 1) / 4;
        let mut x = Vec::new();
        let mut direct = Vec::new();
        for view in [pos.side_to_move, pos.side_to_move.opponent()] {
            let inputs = self.inputs(pos, view);
            let sum = |j: usize| inputs.iter().fold(self.bias[j], |s, i| s.wrapping_add(self.columns[i * self.width + j])).clamp(0, 255) as i32;
            x.extend((0..self.width / 2).map(|j| sum(j) * sum(j + self.width / 2) >> 9));
            direct.push(inputs.iter().map(|i| self.direct[i * STACKS + stack]).sum::<i32>());
        }
        let layer = |(bias, weights): &(Vec<i32>, Vec<i8>), x: &[i32]| -> Vec<i32> {
            bias.iter().zip(weights.chunks(x.len())).map(|(b, w)| b + w.iter().zip(x).map(|(&w, x)| w as i32 * x).sum::<i32>()).collect()
        };
        let curve = |h: Vec<i32>| -> Vec<i32> {
            let squares = h.iter().map(|&h| (h as i64 * h as i64 >> 19).min(127) as i32);
            h.iter().map(|h| (h >> 6).clamp(0, 127)).chain(squares).collect()
        };
        let [first, second, last] = &self.layers[stack];
        let a = curve(layer(first, &x));
        let g = curve(layer(second, &a));
        let out = layer(last, &[a, g].concat());
        let value = out[0] as i64 + (direct[0] - direct[1]).div_euclid(2) as i64;
        [(value * self.scale as i64 / 8128) as i32, out[1], out[2]]
    }
}

/// Attacks that are inputs, in the order of their numbers. What follows from
/// another one is left out: a rook that attacks a rook is attacked by it.
fn number_attacks() -> Attacks {
    let victims: [&[usize]; 5] = [&[1, 3], &[0, 1, 2, 3, 4], &[0, 1, 2, 3], &[0, 1, 2, 3], &[0, 1, 2, 3, 4]];
    let mut numbers = HashMap::new();
    let mut next = 0;
    for side in 0..2 {
        for piece in 0..5 {
            let mut ways = Vec::new();
            for from in 0..64usize {
                for to in 0..64usize {
                    let (up, across) = ((to / 8) as i32 - (from / 8) as i32, (to % 8) as i32 - (from % 8) as i32);
                    let steps = (up.abs().min(across.abs()), up.abs().max(across.abs()));
                    let (slant, line) = (from != to && steps.0 == steps.1, from != to && steps.0 == 0);
                    let fits = match piece {
                        0 => steps == (1, 1) && up == 1 - 2 * side as i32 && (1..7).contains(&(from / 8)),
                        1 => steps == (1, 2),
                        2 => slant,
                        3 => line,
                        _ => slant || line,
                    };
                    if fits {
                        ways.push((from, to));
                    }
                }
            }
            for victim_side in 0..2 {
                for &victim in victims[piece] {
                    for (i, &(from, to)) in ways.iter().enumerate() {
                        if victim != piece || from > to {
                            numbers.insert(([side, piece], [victim_side, victim], from, to), next + i);
                        }
                    }
                    next += ways.len();
                }
            }
        }
    }
    assert_eq!(next, ATTACKS);
    numbers
}

fn numbers(e: Evaluation) -> [i32; 3] {
    [e.value, e.draw, e.doubt]
}

fn legal(pos: &Position) -> Vec<Move> {
    let mut moves = MoveList::new();
    generate_legal_moves(pos, &mut moves);
    moves.as_slice().to_vec()
}

/// Plays random moves, with some taken back and some passes, and evaluates now
/// and then.
fn wander(net: &Arc<Network>, rng: &mut Rng, plies: usize, seen: &mut [usize; 5], check: &mut impl FnMut(&mut Position)) {
    for fen in FENS {
        let mut pos = Position::from_fen(fen).unwrap();
        pos.use_net(Some(net.clone()));
        let mut made: Vec<Option<Move>> = Vec::new();
        for _ in 0..plies {
            let moves = legal(&pos);
            let checked = is_in_check(&pos, pos.side_to_move);
            match rng.below(10) {
                0..=2 if !made.is_empty() => match made.pop().unwrap() {
                    Some(m) => pos.unmake_move(m),
                    None => pos.unmake_null_move(),
                },
                3 if !checked && made.last() != Some(&None) => {
                    pos.make_null_move();
                    made.push(None);
                    seen[4] += 1;
                }
                _ if moves.is_empty() => break,
                _ => {
                    // the rare kinds more often than chance would have them
                    let rare: Vec<Move> = moves.iter().copied().filter(|m| m.flag().is_promotion() || matches!(m.flag(), MoveFlag::KingCastle | MoveFlag::QueenCastle | MoveFlag::EpCapture)).collect();
                    let from = if !rare.is_empty() && rng.below(3) == 0 { &rare } else { &moves };
                    let m = from[rng.below(from.len())];
                    match m.flag() {
                        MoveFlag::KingCastle => seen[0] += 1,
                        MoveFlag::QueenCastle => seen[1] += 1,
                        MoveFlag::EpCapture => seen[2] += 1,
                        f if f.is_promotion() => seen[3] += 1,
                        _ => {}
                    }
                    pos.make_move(m);
                    made.push(Some(m));
                }
            }
            if rng.below(3) > 0 {
                check(&mut pos);
            }
        }
        while let Some(m) = made.pop() {
            match m {
                Some(m) => pos.unmake_move(m),
                None => pos.unmake_null_move(),
            }
            check(&mut pos);
        }
    }
}

#[test]
fn random_networks_calculate_as_described() {
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let shapes = [(4, 1, false, 512), (6, 1, false, 1024), (4, 4, false, 1536), (4, 1, false, 2048), (6, 8, false, 512), (4, 32, false, 512), (4, 1, true, 1024), (4, 8, true, 512), (1, 8, true, 512), (1, 1, false, 512)];
    for (states, zones, pairs, width) in shapes {
        let plain = Plain::random(states, zones, pairs, width, &mut rng);
        let net = Arc::new(Network::load(&plain.bytes()).unwrap());
        let mut seen = [0; 5];
        wander(&net, &mut rng, 60, &mut seen, &mut |pos| {
            assert_eq!(numbers(pos.evaluation()), plain.evaluate(pos), "{states} {zones} {width} {}", pos.book_key());
        });
    }
}

#[test]
fn incremental_sums_match_fresh_ones() {
    let mut rng = Rng(0xD1B54A32D192ED03);
    let net = Arc::new(Network::load(&Plain::random(6, 4, true, 512, &mut rng).bytes()).unwrap());
    let mut seen = [0; 5];
    let mut positions = 0;
    for _ in 0..60 {
        wander(&net, &mut rng, 120, &mut seen, &mut |pos| {
            let kept = pos.evaluation();
            let mut fresh = pos.clone();
            fresh.use_net(Some(net.clone()));
            assert_eq!(numbers(kept), numbers(fresh.evaluation()), "{}", pos.book_key());
            assert_eq!(kept.attacks.all, [Color::White, Color::Black].map(|side| attacked_by(pos, side)), "{}", pos.book_key());
            for side in [Color::White, Color::Black] {
                let mut pawns = pos.pieces[side.idx()][PieceType::Pawn as usize];
                let mut attacks = 0;
                while pawns != 0 {
                    attacks |= pawn_attacks(side == Color::White, pop_lsb(&mut pawns));
                }
                assert_eq!(kept.attacks.pawns[side.idx()], attacks);
            }
            positions += 1;
        });
    }
    println!("{positions} positions; castling short {}, long {}, en passant {}, promotions {}, passes {}", seen[0], seen[1], seen[2], seen[3], seen[4]);
    assert!(seen.iter().all(|&n| n > 20), "{seen:?}");
}

#[test]
fn a_real_network_gives_its_reference_numbers() {
    let (Ok(net), Ok(probe)) = (std::env::var("OWNNET"), std::env::var("PROBE")) else { return };
    let net = Arc::new(Network::load(&std::fs::read(net).unwrap()).unwrap());
    let probe = std::fs::read_to_string(probe).unwrap();
    let (mut lines, mut wrong) = (0, 0);
    for line in probe.lines() {
        let (fen, rest) = line.split_once(';').unwrap();
        let expected: Vec<i32> = rest.split(';').map(|n| n.parse().unwrap()).collect();
        let mut pos = Position::from_fen(fen).unwrap();
        pos.use_net(Some(net.clone()));
        let got = numbers(pos.evaluation());
        lines += 1;
        if got[..] != expected {
            wrong += 1;
            println!("{fen}: {got:?} instead of {expected:?}");
        }
    }
    println!("{} of {lines} lines match", lines - wrong);
    assert_eq!(wrong, 0);
}
