use wbm_engine::board::Board;
use wbm_engine::movegen::{legal_moves, MoveBuf};

fn perft(b: &mut Board, depth: u32) -> u64 {
    let mut list = MoveBuf::new();
    legal_moves(b, &mut list);
    if depth == 1 {
        return list.len as u64;
    }
    let mut n = 0;
    for &m in list.as_slice() {
        let u = b.make(m);
        n += perft(b, depth - 1);
        b.unmake(m, u);
    }
    n
}

fn check(fen: &str, depth: u32, nodes: u64) {
    let mut b = Board::from_fen(fen).unwrap();
    let key = b.key;
    assert_eq!(perft(&mut b, depth), nodes, "{fen}");
    assert_eq!(b.key, key);
}

#[test]
fn startpos() {
    check("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 4, 197281);
}

#[test]
fn kiwipete() {
    check("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862);
}

#[test]
fn rook_endgame() {
    check("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238);
}

#[test]
fn promotions() {
    check("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, 62379);
}

#[test]
fn fen_roundtrip_and_bad_input() {
    let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq e3 7 1";
    let b = Board::from_fen(fen).unwrap();
    let mut buf = [0u8; 100];
    let n = b.write_fen(&mut buf);
    let out = std::str::from_utf8(&buf[..n]).unwrap();
    assert_eq!(out.rsplit_once(' ').unwrap().0, fen.rsplit_once(' ').unwrap().0);
    for bad in ["", "8/8 w - -", "9/8/8/8/8/8/8/8 w - -", "ppppppppp/8/8/8/8/8/8/8 w - -", "8/8/8/8/8/8/8/8 w - -"] {
        assert!(Board::from_fen(bad).is_none(), "{bad}");
    }
}
