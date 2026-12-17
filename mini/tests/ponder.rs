use wbm_engine::api::{self, Limits};

const FEN: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

fn info(arena: &mut [u8], keep_tt: bool) -> (String, i32, i32) {
    let mut out = [0u8; 64];
    let limits = Limits { keep_tt, info: true, ..Limits::nodes(20_000) };
    let n = api::best(FEN, "", limits, arena, &mut out);
    let text = std::str::from_utf8(&out[..n as usize]).unwrap().to_string();
    let mut parts = text.split(' ');
    let mv = parts.next().unwrap().to_string();
    (mv, parts.next().unwrap().parse().unwrap(), parts.next().unwrap().parse().unwrap())
}

#[test]
fn reports_score_and_reuses_the_table() {
    let mut arena = vec![0u8; 38 * 1024];
    let (mv, _, first) = info(&mut arena, false);
    assert_eq!(mv.len(), 4);
    for _ in 0..3 {
        info(&mut arena, true);
    }
    let (_, _, later) = info(&mut arena, true);
    assert!(later > first, "depth {later} after pondering, {first} before");
}
