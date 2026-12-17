//! Random games that check the incrementally updated parts of the engine
//! against a slow recomputation from scratch.

use wizardbot_engine::eval::evaluate;
use wizardbot_engine::movegen::*;
use wizardbot_engine::position::*;

const FENS: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
];

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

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
        Some(s) => fen += &format!(" {}{}", (b'a' + s % 8) as char, s / 8 + 1),
        None => fen += " -",
    }
    fen + &format!(" {} 1", pos.halfmove_clock)
}

/// What `side` can still win on `to`, where a piece worth `victim` stands.
/// Either side may stop capturing whenever that is better.
fn exchange(pos: &Position, to: u8, side: Color, occ: u64, victim: i32) -> i32 {
    let attackers = attackers_of(pos, side, to, occ) & occ;
    for pt in [PieceType::Pawn, PieceType::Knight, PieceType::Bishop, PieceType::Rook, PieceType::Queen, PieceType::King] {
        let bb = attackers & pos.pieces[side.idx()][pt as usize];
        if bb == 0 {
            continue;
        }
        let left = occ & !(bb & bb.wrapping_neg());
        if pt == PieceType::King && attackers_of(pos, side.opponent(), to, left) & left != 0 {
            return 0;
        }
        return (victim - exchange(pos, to, side.opponent(), left, piece_value(pt))).max(0);
    }
    0
}

fn brute_see(pos: &Position, m: Move) -> i32 {
    let occ = pos.occ_all & !(1u64 << m.from_sq());
    piece_value(m.captured()) - exchange(pos, m.to_sq(), pos.side_to_move.opponent(), occ, piece_value(m.piece()))
}

fn check_moves(pos: &mut Position, moves: &[Move]) {
    let ctx = compute_checking_squares(pos, pos.side_to_move);
    for &m in moves {
        let predicted = gives_check(pos, m, &ctx);
        if m.flag().is_capture() && m.flag() != MoveFlag::EpCapture && !m.flag().is_promotion() {
            for t in [-900, -330, -100, -50, 0, 1, 100, 300, 500, 900] {
                assert_eq!(see_ge(pos, m, t), brute_see(pos, m) >= t, "see_ge {} {} {}", to_fen(pos), m.to_uci(), t);
            }
        }
        pos.make_move(m);
        assert_eq!(predicted, is_in_check(pos, pos.side_to_move), "gives_check {} after {}", to_fen(pos), m.to_uci());
        pos.unmake_move(m);
    }
    if !is_in_check(pos, pos.side_to_move) {
        let mut noisy = MoveList::new();
        generate_legal_captures(pos, &mut noisy);
        let mut got: Vec<u32> = noisy.as_slice().iter().map(|m| m.0).collect();
        let mut want: Vec<u32> = moves.iter().filter(|m| m.flag().is_capture() || m.flag().is_promotion() && m.flag().promo_piece() == PieceType::Queen).map(|m| m.0).collect();
        got.sort();
        want.sort();
        assert_eq!(got, want, "captures {}", to_fen(pos));
    }
}

fn walk(pos: &mut Position, rng: &mut Rng, depth: u32, visited: &mut u32) {
    *visited += 1;
    let fen = to_fen(pos);
    let mut fresh = Position::from_fen(&fen).unwrap();
    assert_eq!(pos.zobrist_key, fresh.zobrist_key, "zobrist {fen}");
    // evaluate only now and then, so the lazy accumulator has moves to catch up on
    if rng.below(3) == 0 {
        assert_eq!(evaluate(pos), evaluate(&mut fresh), "eval {fen}");
    }
    let mut list = MoveList::new();
    generate_legal_moves(pos, &mut list);
    let moves = list.as_slice().to_vec();
    if moves.is_empty() || depth == 0 {
        return;
    }
    check_moves(pos, &moves);
    // a few children, so that siblings reuse the same parent
    for _ in 0..if depth % 8 == 0 { 3 } else { 1 } {
        let m = moves[rng.below(moves.len())];
        let key = pos.zobrist_key;
        pos.make_move(m);
        walk(pos, rng, depth - 1, visited);
        pos.unmake_move(m);
        assert_eq!(key, pos.zobrist_key);
        if rng.below(4) == 0 {
            assert_eq!(evaluate(pos), evaluate(&mut Position::from_fen(&to_fen(pos)).unwrap()), "eval after unmake {}", to_fen(pos));
        }
    }
    if !is_in_check(pos, pos.side_to_move) && rng.below(5) == 0 {
        let ep = pos.make_null_move();
        let mut fresh = Position::from_fen(&to_fen(pos)).unwrap();
        assert_eq!(evaluate(pos), evaluate(&mut fresh), "eval after null move {}", to_fen(pos));
        assert_eq!(pos.zobrist_key, fresh.zobrist_key, "zobrist after null move {}", to_fen(pos));
        pos.unmake_null_move(ep);
    }
}

#[test]
fn incremental_state_matches_recomputation() {
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let mut visited = 0;
    for _ in 0..150 {
        for fen in FENS {
            let mut pos = Position::from_fen(fen).unwrap();
            walk(&mut pos, &mut rng, 40, &mut visited);
        }
    }
    println!("{visited} positions");
}
