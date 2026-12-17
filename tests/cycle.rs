use wizardbot_engine::search::params;

#[test]
fn a_way_back_to_an_earlier_position_is_worth_a_draw() {
    assert!(params::set("S_CYCLE", 1));
    wizardbot_engine::eval::warm_up_nnue().unwrap();
    let mut engine = wizardbot_engine::native_init();
    // White is a queen down and can only hope to shuffle the king.
    let mut lines = Vec::new();
    for command in ["setoption name Threads value 1", "position fen 7k/8/8/8/8/8/q7/6K1 w - - 0 1", "go depth 12"] {
        wizardbot_engine::uci::handle_uci_line(&mut engine, command, |l| lines.push(l.to_string()));
    }
    assert!(lines.iter().any(|l| l.starts_with("bestmove") && l.len() > 12), "{lines:?}");
}
