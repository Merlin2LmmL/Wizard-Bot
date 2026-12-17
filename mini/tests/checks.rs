use wbm_engine::board::Board;
use wbm_engine::movegen::{gave_check, left_in_check, legal_moves, pseudo_moves, attacked, MoveBuf};

// the shortcuts must agree with a full attack test everywhere
fn walk(b: &mut Board, depth: u32) {
    let in_check = b.in_check();
    let mut pseudo = MoveBuf::new();
    let n = pseudo_moves(b, &mut pseudo.moves, false);
    for &m in &pseudo.moves[..n] {
        let us = b.side;
        let u = b.make(m);
        let illegal = attacked(b, b.king[us as usize], us ^ 1);
        assert_eq!(left_in_check(b, m, in_check), illegal);
        if !illegal {
            assert_eq!(gave_check(b, m), b.in_check(), "{:?}", m);
        }
        b.unmake(m, u);
    }
    if depth > 1 {
        let mut list = MoveBuf::new();
        legal_moves(b, &mut list);
        for &m in list.as_slice() {
            let u = b.make(m);
            walk(b, depth - 1);
            b.unmake(m, u);
        }
    }
}

#[test]
fn shortcuts_match_full_test() {
    for fen in [
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "5k2/8/8/8/8/8/8/4K2R w K - 0 1",
    ] {
        walk(&mut Board::from_fen(fen).unwrap(), 3);
    }
}
