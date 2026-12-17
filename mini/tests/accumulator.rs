use wbm_engine::board::Board;
use wbm_engine::movegen::{legal_moves, MoveBuf};

// incremental evaluation must equal a fresh one (with and without a net)
fn walk(b: &mut Board, depth: u32) {
    let mut buf = [0u8; 100];
    let n = b.write_fen(&mut buf);
    let fresh = Board::from_fen(std::str::from_utf8(&buf[..n]).unwrap()).unwrap();
    assert_eq!(b.eval.value(b.side), fresh.eval.value(fresh.side));
    if depth == 0 {
        return;
    }
    let mut list = MoveBuf::new();
    legal_moves(b, &mut list);
    for &m in list.as_slice() {
        let u = b.make(m);
        walk(b, depth - 1);
        b.unmake(m, u);
    }
}

#[test]
fn incremental_matches_refresh() {
    for fen in [
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    ] {
        walk(&mut Board::from_fen(fen).unwrap(), 2);
    }
}
