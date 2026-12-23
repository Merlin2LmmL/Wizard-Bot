//! Repetitions, in the game and in the search.

use wizardbot_engine::movegen::generate_legal_moves;
use wizardbot_engine::position::*;
use wizardbot_engine::search::{Limits, Search, Signals};

fn play(pos: &mut Position, moves: &str) {
    for uci in moves.split_whitespace() {
        let mut list = MoveList::new();
        generate_legal_moves(pos, &mut list);
        let m = *list.as_slice().iter().find(|m| m.to_uci() == uci).unwrap_or_else(|| panic!("{uci} is not legal"));
        pos.make_move(m);
    }
}

#[test]
fn repetitions_are_found() {
    let mut pos = Position::from_fen("6k1/5ppp/8/8/8/8/r4PPP/1R4K1 w - - 0 1").unwrap();
    play(&mut pos, "b1b3 a2a8 b3b1");
    // going back to a2 gives the first position again
    assert!(pos.can_repeat(4));
    assert!(!pos.can_repeat(3), "the first position is before the root");
    play(&mut pos, "a8a2");
    assert!(pos.repeats(5));
    assert!(!pos.repeats(4), "only once before in the game");
    play(&mut pos, "b1b3 a2a8 b3b1 a8a2");
    assert!(pos.repeats(0), "the third time in the game");
}

#[test]
fn a_fen_gives_the_same_key_as_the_moves() {
    let mut pos = Position::startpos();
    play(&mut pos, "e2e4");
    let fen = Position::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1").unwrap();
    assert_eq!(fen.zobrist_key, pos.zobrist_key, "nothing can take on e3");
    play(&mut pos, "a7a6 e4e5 d7d5");
    let fen = Position::from_fen("rnbqkbnr/1pp1pppp/p7/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3").unwrap();
    assert_eq!(fen.zobrist_key, pos.zobrist_key);
}

#[test]
fn a_pawn_move_ends_all_repetitions() {
    let mut pos = Position::from_fen("6k1/5ppp/8/8/8/8/r4PPP/1R4K1 w - - 0 1").unwrap();
    play(&mut pos, "b1b3 a2a8 b3b1 h7h6");
    assert!(!pos.can_repeat(10) && !pos.repeats(10));
    play(&mut pos, "b1b3 g8h7 b3b1");
    assert!(pos.can_repeat(10), "back to the position after the pawn move");
    play(&mut pos, "h7g8");
    assert!(pos.repeats(10));
}

#[test]
fn a_perpetual_saves_the_game() {
    // White is two rooks down, but the king can only step to h8 and back
    let pos = Position::from_fen("5rk1/5p1p/8/4Q3/8/r7/q5PP/7K w - - 0 1").unwrap();
    let outcome = Search::new(16, 1).run(&pos, &Limits::depth(12), &Signals::default(), |_| {});
    assert_eq!(outcome.score, 0, "{}", outcome.best.to_uci());
    assert_eq!(outcome.best.to_uci(), "e5g5");
}
