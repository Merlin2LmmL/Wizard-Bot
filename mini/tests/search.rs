use wbm_engine::api;

fn best(fen: &str, moves: &str, nodes: u32) -> String {
    let mut arena = vec![0u8; 64 * 1024];
    let mut out = [0u8; 100];
    let n = api::best(fen, moves, api::Limits::nodes(nodes), &mut arena, &mut out);
    assert!(n >= 0, "error {n}");
    String::from_utf8(out[..n as usize].to_vec()).unwrap()
}

#[test]
fn mate_in_one() {
    assert_eq!(best("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "", 5000), "a1a8");
}

#[test]
fn takes_hanging_queen() {
    assert_eq!(best("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1", "", 5000), "d2d5");
}

#[test]
fn no_move_when_mated() {
    assert_eq!(best("R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1", "", 5000), "");
}

#[test]
fn winning_side_avoids_threefold() {
    // Qd1-d2 would repeat the position for the third time
    let m = best("7k/8/8/8/8/8/8/3QK3 w - - 0 1", "d1d2 h8g8 d2d1 g8h8 d1d2 h8g8 d2d1 g8h8", 20000);
    assert_ne!(m, "d1d2");
}

#[test]
fn small_arena_is_reported() {
    let mut arena = [0u8; 100];
    let mut out = [0u8; 8];
    assert_eq!(api::best("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "", api::Limits::nodes(10), &mut arena, &mut out), api::NO_MEMORY);
}

#[test]
fn moves_play_and_special_rules() {
    let mut out = [0u8; 1024];
    let n = api::moves("4k3/8/8/3pP3/8/8/8/4K2R w K d6 0 1", &mut out);
    let list = std::str::from_utf8(&out[..n as usize]).unwrap();
    for m in ["e5d6", "e1g1"] {
        assert!(list.split(' ').any(|x| x == m), "{m} missing in {list}");
    }
    let n = api::play("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8n", &mut out);
    assert!(std::str::from_utf8(&out[..n as usize]).unwrap().starts_with("N3k3/8/"));
    assert_eq!(api::play("4k3/8/8/8/8/8/8/4K3 w - - 0 1", "e1e5", &mut out), api::BAD_INPUT);
}
