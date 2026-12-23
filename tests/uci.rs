//! The engine as a GUI sees it: talks to the built binary.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

const BINARY: &str = env!("CARGO_BIN_EXE_uci_binary");
const PATIENCE: Duration = Duration::from_secs(20);

struct Engine {
    process: Child,
    input: Option<ChildStdin>,
    output: Receiver<String>,
}

impl Engine {
    fn start() -> Engine {
        let mut process = Command::new(BINARY).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        let input = process.stdin.take();
        let lines = BufReader::new(process.stdout.take().unwrap()).lines();
        let (tx, output) = channel();
        std::thread::spawn(move || lines.map_while(Result::ok).try_for_each(|line| tx.send(line)));
        let mut engine = Engine { process, input, output };
        engine.ask("setoption name Hash value 8\nisready", "readyok");
        engine
    }

    fn send(&mut self, text: &str) {
        writeln!(self.input.as_mut().unwrap(), "{text}").unwrap();
    }

    /// The lines up to the one that starts with `last`.
    fn read(&self, last: &str) -> Vec<String> {
        let mut lines = Vec::new();
        loop {
            let line = self.output.recv_timeout(PATIENCE).unwrap_or_else(|e| panic!("{e} instead of {last}, after {lines:?}"));
            lines.push(line);
            if lines[lines.len() - 1].starts_with(last) {
                return lines;
            }
        }
    }

    fn ask(&mut self, text: &str, last: &str) -> Vec<String> {
        self.send(text);
        self.read(last)
    }

    /// The best move, after checking that the last info line is about it.
    fn best(&mut self, text: &str) -> String {
        let lines = self.ask(text, "bestmove");
        let best = lines[lines.len() - 1].split(' ').nth(1).unwrap().to_string();
        assert_eq!(best, word_after(&lines, "pv"), "{lines:?}");
        best
    }

    fn is_silent(&self, milliseconds: u64) -> bool {
        let deadline = Instant::now() + Duration::from_millis(milliseconds);
        loop {
            match self.output.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                Ok(line) if line.starts_with("bestmove") => return false,
                Ok(_) => {}
                Err(e) => return e == RecvTimeoutError::Timeout,
            }
        }
    }

    fn ends(&mut self) -> bool {
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(5) {
            if let Some(status) = self.process.try_wait().unwrap() {
                return status.success();
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        false
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

/// What follows `key` in the last info line.
fn word_after(lines: &[String], key: &str) -> String {
    let info = lines.iter().rev().find(|l| l.starts_with("info depth")).expect("no info line");
    info.split(' ').skip_while(|&w| w != key).nth(1).unwrap_or_default().to_string()
}

fn number_after(lines: &[String], key: &str) -> i64 {
    word_after(lines, key).parse().unwrap()
}

#[test]
fn introduces_itself() {
    let lines = Engine::start().ask("uci", "uciok");
    for line in [
        "id name WizardBot 11.1",
        "id author Merlin2LmmL",
        "option name Threads type spin default 1 min 0 max 512",
        "option name Move Overhead type spin default 20 min 0 max 5000",
        "option name Ponder type check default false",
        "option name OwnBook type check default false",
    ] {
        assert!(lines.iter().any(|l| l == line), "{line}");
    }
    assert!(lines.iter().any(|l| l.starts_with("option name Hash type spin")));
}

#[test]
fn bench_counts_the_same_nodes_every_time() {
    let nodes = |line: &str| line.strip_suffix(" nps").and_then(|l| l.split_once(" nodes ")).unwrap().0.parse::<u64>().unwrap();
    let output = Command::new(BINARY).args(["bench", "5"]).output().unwrap();
    let expected = nodes(String::from_utf8(output.stdout).unwrap().lines().last().unwrap());
    let mut engine = Engine::start();
    engine.best("setoption name Threads value 2\nposition startpos moves e2e4\ngo depth 5");
    for _ in 0..2 {
        engine.send("bench 5");
        let line = engine.output.recv_timeout(PATIENCE).unwrap();
        assert_eq!(nodes(&line), expected);
    }
}

#[test]
fn survives_odd_input() {
    let mut engine = Engine::start();
    for line in [
        "",
        "   ",
        "xyzzy",
        "go away",
        "stop",
        "stop",
        "ponderhit",
        "setoption",
        "setoption name",
        "setoption name Hash",
        "setoption name Hash value",
        "setoption name Hash value lots",
        "setoption name Hash value -5",
        "setoption name Threads value -1",
        "setoption name Threads value 1",
        "setoption value 3 name Hash",
        "setoption name No Such Thing value 7",
        "setoption name Move Overhead value 999999",
        "position",
        "position fen",
        "position fen rubbish",
        "position fen 8/8/8/8/8/8/8/8 w - - 0 1",
        "position fen rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQQBNR w kq - 0 1",
        "position moves e2e4",
        "position startpos moves",
        "position startpos moves e2e5",
        "position startpos moves e7e8q 0000 -",
        "go depth",
        "go depth x",
        "go wtime btime 100 winc",
        "go nodes nodes 100",
        "go movetime -100",
        "go wtime -100 btime -100 winc -5 binc -5 movestogo 0",
    ] {
        // whatever these start is ended right away
        engine.send(line);
        engine.send("stop");
    }
    engine.input.as_mut().unwrap().write_all(b"\xff\xfe position\n").unwrap();
    engine.send("setoption name Hash value 8");
    engine.send("  position   startpos  moves   e2e4 ");
    engine.ask("isready", "readyok");
    while !engine.is_silent(200) {}
    assert_eq!(engine.best(" go   depth  3   searchmoves  e7e5"), "e7e5");
}

#[test]
fn takes_moves_up_to_an_illegal_one() {
    let mut engine = Engine::start();
    // black is to move after e2e4
    assert_eq!(engine.best("position startpos moves e2e4 e2e4 e7e5\ngo depth 2 searchmoves g8f6"), "g8f6");
    engine.send("ucinewgame");
    assert_eq!(engine.best("position fen 7k/P7/8/8/8/8/8/K7 w - - 0 1 moves a7a8q\ngo depth 2 searchmoves h8a8 h8h7"), "h8h7");
}

#[test]
fn keeps_the_limits() {
    let mut engine = Engine::start();
    engine.send("position startpos");
    let lines = engine.ask("go depth 6", "bestmove");
    assert_eq!(number_after(&lines, "depth"), 6);
    let lines = engine.ask("go nodes 20000", "bestmove");
    assert_eq!(number_after(&lines, "nodes"), 20000);
    for limit in ["go movetime 200", "go mate 3 movetime 200", "go wtime 250 btime 9 movestogo 1", "go infinite movetime 5\nstop"] {
        let start = Instant::now();
        engine.best(limit);
        assert!(start.elapsed() < Duration::from_secs(1), "{limit} took {:?}", start.elapsed());
    }
    assert_eq!(engine.best("go depth 4 searchmoves a2a3"), "a2a3");
}

#[test]
fn keeps_its_position_if_the_new_one_makes_no_sense() {
    let mut engine = Engine::start();
    engine.send("position fen 7k/8/8/8/8/8/8/R6K w - - 0 1");
    for fen in ["8/8/8/8/8/8/8/8 w - - 0 1", "k7/8/8/8/8/8/8/KK6 w - - 0 1", "7k/8/8/8/8/8/8/K6R w - - 0 1", "7k/8/8 w - - 0 1"] {
        assert_eq!(engine.best(&format!("position fen {fen}\ngo depth 3 searchmoves a1a7")), "a1a7", "{fen}");
    }
}

#[test]
fn says_so_when_the_game_is_over() {
    let mut engine = Engine::start();
    for (fen, score) in [("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", "mate 0"), ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "cp 0")] {
        let lines = engine.ask(&format!("position fen {fen}\ngo movetime 100"), "bestmove");
        assert_eq!(lines[lines.len() - 1], "bestmove (none)");
        assert!(lines[0].contains(score));
    }
}

#[test]
fn listens_while_it_searches() {
    let mut engine = Engine::start();
    for threads in [1, 3] {
        engine.send(&format!("setoption name Threads value {threads}\nposition startpos\ngo infinite"));
        engine.ask("isready", "readyok");
        // meant for later, and harmless now
        engine.send("setoption name Hash value 1\nsetoption name Threads value 2\nposition startpos moves e2e4\nucinewgame");
        engine.ask("isready", "readyok");
        assert!(engine.is_silent(150));
        let start = Instant::now();
        let best = engine.best("stop");
        assert!(start.elapsed() < Duration::from_secs(1), "stopped after {:?}", start.elapsed());
        assert!(best.contains('3') || best.contains('4'), "{best} is not for white");
        engine.ask("isready", "readyok");
    }
}

#[test]
fn quits_during_a_search() {
    for go in ["go infinite", "go depth 100", "go ponder wtime 1000 btime 1000", "bench 100"] {
        let mut engine = Engine::start();
        engine.send(&format!("position startpos\n{go}\nisready"));
        engine.read("readyok");
        engine.send("quit");
        assert!(engine.ends(), "{go}");
    }
    // the GUI is gone
    for go in ["go infinite", "go ponder wtime 1000 btime 1000"] {
        let mut engine = Engine::start();
        engine.send(&format!("position startpos\n{go}"));
        engine.input = None;
        assert!(engine.ends(), "{go}");
    }
    // but what was asked for still gets an answer
    let mut engine = Engine::start();
    engine.send("position startpos\ngo depth 6");
    engine.input = None;
    assert_eq!(number_after(&engine.read("bestmove"), "depth"), 6);
}

#[test]
fn ponders_until_told() {
    let mut engine = Engine::start();
    engine.send("setoption name Ponder value true\nposition startpos moves e2e4 e7e5");
    for end in ["ponderhit", "stop"] {
        engine.send("go ponder wtime 2000 btime 2000 winc 0 binc 0");
        assert!(engine.is_silent(400));
        // the time for this move has long been spent
        let start = Instant::now();
        engine.best(end);
        assert!(start.elapsed() < Duration::from_secs(1), "{end} took {:?}", start.elapsed());
    }
}

#[test]
fn plays_from_the_book_only_if_told() {
    let mut engine = Engine::start();
    let from_book = |lines: Vec<String>| lines.iter().any(|l| l == "info string book move");
    assert!(!from_book(engine.ask("position startpos\ngo depth 1", "bestmove")));
    assert!(from_book(engine.ask("setoption name OwnBook value true\ngo depth 1", "bestmove")));
    assert_eq!(engine.best("go depth 1 searchmoves a2a3"), "a2a3");
    assert!(!from_book(engine.ask("setoption name OwnBook value false\ngo depth 1", "bestmove")));
}

#[test]
fn threads_and_hash_change_between_moves() {
    let mut engine = Engine::start();
    engine.send("position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    for (threads, hash) in [(4, 16), (2, 1), (7, 32), (1, 1), (0, 4), (3, 4)] {
        engine.send(&format!("setoption name Threads value {threads}\nsetoption name Hash value {hash}"));
        let lines = engine.ask("go nodes 50000", "bestmove");
        let nodes = number_after(&lines, "nodes");
        // every thread looks up at least once in 1024 nodes
        assert!((50_000..50_000 + 1024 * 64).contains(&nodes), "{nodes} nodes with {threads} threads");
        engine.best("go depth 6");
    }
    // whoever sees the mate, it is played
    assert_eq!(engine.best("position fen 6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1\ngo depth 8"), "a1a8");
}
