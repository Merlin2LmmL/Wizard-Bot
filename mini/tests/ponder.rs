use wbm_engine::api::{self, Limits};

const FENS: [&str; 5] = [
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP2BPPP/R1BQ1RK1 w - - 4 9",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "6k1/5pp1/1r5p/2p1p3/2P1P3/1P4P1/5PKP/3R4 b - - 0 31",
    "r3r1k1/pp3pbp/1qp3p1/2B5/2BP2b1/Q1n2N2/P4PPP/3R1K1R b - - 0 18",
];

fn info(fen: &str, arena: &mut [u8], keep_tt: bool) -> (String, i32, i32) {
    let mut out = [0u8; 64];
    let limits = Limits { keep_tt, info: true, ..Limits::nodes(20_000) };
    let n = api::best(fen, "", limits, arena, &mut out);
    let text = std::str::from_utf8(&out[..n as usize]).unwrap().to_string();
    let mut parts = text.split(' ');
    let mv = parts.next().unwrap().to_string();
    (mv, parts.next().unwrap().parse().unwrap(), parts.next().unwrap().parse().unwrap())
}

#[test]
fn reports_score_and_reuses_the_table() {
    // one position can go either way, so compare the sum of a few
    let (mut before, mut after) = (0, 0);
    for fen in FENS {
        let mut arena = vec![0u8; 38 * 1024];
        let (mv, _, first) = info(fen, &mut arena, false);
        assert_eq!(mv.len(), 4);
        for _ in 0..3 {
            info(fen, &mut arena, true);
        }
        before += first;
        after += info(fen, &mut arena, true).2;
    }
    println!("depth {after} after pondering, {before} before");
    assert!(after > before, "depth {after} after pondering, {before} before");
}
