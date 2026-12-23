use crate::book;
use crate::nnue::Network;
use crate::position::*;
use crate::search::{now_ms, params, Limits, Search, Signals, TimeControl, DEFAULT_OVERHEAD, MAX_DEPTH};
use std::sync::atomic::Ordering::SeqCst;
use std::sync::Arc;

/// In megabytes.
const DEFAULT_HASH: usize = 128;
const MAX_HASH: i32 = 32768;
const MAX_THREADS: i32 = 512;
/// The page has no other book, and nobody there to turn it on.
const DEFAULT_BOOK: bool = cfg!(target_arch = "wasm32");

const BENCH_DEPTH: i32 = 12;
const BENCH: [&str; 16] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP3PPP/R1BQKB1R w KQ - 2 6",
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP2BPPP/R1BQ1RK1 w - - 4 9",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "2rq1rk1/pb1n1ppp/1p2pn2/2bp4/8/1PN1PN2/PB2BPPP/2RQ1RK1 b - - 4 13",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    "r3r1k1/pp3pbp/1qp3p1/2B5/2BP2b1/Q1n2N2/P4PPP/3R1K1R b - - 0 18",
    "3r2k1/1p3ppp/p1n1b3/4p3/4P3/2P1B1P1/PP3P1P/3RN1K1 b - - 3 24",
    "6k1/5pp1/1r5p/2p1p3/2P1P3/1P4P1/5PKP/3R4 b - - 0 31",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "8/5pk1/6p1/3bP2p/1p1B1P1P/1P4P1/6K1/8 w - - 0 45",
    "8/8/1p1k4/p1p2p2/P1P2P2/1P1K4/8/8 w - - 0 50",
    "6k1/5p2/6p1/8/3Q4/6PK/5q2/8 b - - 1 60",
    "8/8/4k3/8/2R5/4K3/4P3/3r4 w - - 0 70",
];

pub struct EngineState {
    pub pos: Position,
    pub search: Search,
    /// For whoever reads the input while a search is running.
    pub signals: Arc<Signals>,
    /// Number of `go` commands so far.
    searches: u64,
    /// Whether to play from the built-in openings.
    own_book: bool,
    pub book_rng: book::BookRng,
    /// Square of the last move if it captured, for the limited-strength player.
    last_capture: Option<u8>,
    /// Evaluates in place of the built-in network if there is one.
    net: Option<Arc<Network>>,
    #[cfg(not(target_arch = "wasm32"))]
    pub human: crate::human::Human,
}

impl EngineState {
    pub fn new() -> Self {
        EngineState {
            pos: Position::startpos(),
            search: Search::new(DEFAULT_HASH, 1),
            signals: Arc::default(),
            searches: 0,
            own_book: DEFAULT_BOOK,
            book_rng: book::BookRng::new_seeded(&Position::startpos()),
            last_capture: None,
            net: None,
            #[cfg(not(target_arch = "wasm32"))]
            human: crate::human::Human::new(),
        }
    }

    fn set_position(&mut self, pos: Position) {
        self.pos = pos;
        self.pos.use_net(self.net.clone());
    }
}

pub fn handle_uci_line<F: FnMut(&str)>(state: &mut EngineState, line: &str, mut send: F) {
    let line = line.trim();
    if line.is_empty() {
        return;
    }
    let mut parts = line.split_whitespace();
    let cmd = match parts.next() {
        Some(c) => c,
        None => return,
    };

    match cmd {
        "uci" => {
            send("id name WizardBot 11.1");
            send("id author Merlin2LmmL");
            send(&format!("option name Hash type spin default {DEFAULT_HASH} min 1 max {MAX_HASH}"));
            // 0 takes all cores
            send(&format!("option name Threads type spin default 1 min 0 max {MAX_THREADS}"));
            send(&format!("option name Move Overhead type spin default {DEFAULT_OVERHEAD} min 0 max 5000"));
            send("option name Ponder type check default false");
            send(&format!("option name OwnBook type check default {DEFAULT_BOOK}"));
            send("option name Contempt type spin default 0 min 0 max 200");
            #[cfg(not(target_arch = "wasm32"))]
            {
                use crate::human::{MAX_ELO, MIN_ELO};
                send("option name UCI_LimitStrength type check default false");
                send(&format!("option name UCI_Elo type spin default 1500 min {MIN_ELO} max {MAX_ELO}"));
                send("option name HumanTiming type check default true");
                send("option name EvalFile type string default <empty>");
            }
            for p in params::ALL {
                send(&format!("option name {} type spin default {} min {} max {}", p.name, p.default, p.min, p.max));
            }
            send("uciok");
        }
        "evalfull" => {
            let v = crate::eval::evaluate_raw(&mut state.pos);
            send(&format!("evalfull {v}"));
        }
        "evalraw" => {
            send(&format!("evalraw {}", crate::eval::evaluate_raw(&mut state.pos)));
        }
        "evalparts" => {
            let own = state.pos.evaluation();
            send(&format!("evalparts {} {} {}", own.value, own.draw, own.doubt));
        }
        "isready" => {
            // loading the network now saves the time on the first move
            state.pos.evaluation();
            state.search.warm_up();
            send("readyok");
        }
        "ucinewgame" => {
            state.set_position(Position::startpos());
            state.search.new_game();
            #[cfg(not(target_arch = "wasm32"))]
            state.human.new_game();
        }
        "position" => {
            handle_position(state, &mut parts);
        }
        "go" => {
            state.searches += 1;
            let (signals, number) = (state.signals.clone(), state.searches);
            handle_go(state, &mut parts, |line| {
                // before the GUI knows and sends more
                if line.starts_with("bestmove") {
                    signals.ended.store(number, SeqCst);
                }
                send(line);
            });
        }
        "bench" => {
            state.searches += 1;
            bench(state, parts.next().and_then(|d| d.parse().ok()).unwrap_or(BENCH_DEPTH), send);
            state.signals.ended.store(state.searches, SeqCst);
        }
        "setoption" => {
            handle_setoption(state, line, send);
        }
        // `stop`, `ponderhit` and `quit` mean something to a running search
        // only, see `Signals`
        _ => {}
    }
}

/// Always the same nodes, unless something about the search has changed.
fn bench<F: FnMut(&str)>(state: &EngineState, depth: i32, mut send: F) {
    // not to count the time it takes to load
    Network::built_in();
    let mut search = Search::new(16, 1);
    let start = now_ms();
    let mut nodes = 0;
    for fen in BENCH {
        let limits = Limits { number: state.searches, ..Limits::depth(depth) };
        nodes += search.run(&Position::from_fen(fen).unwrap(), &limits, &state.signals, |_| {}).nodes;
    }
    send(&format!("{nodes} nodes {} nps", (nodes as f64 * 1000.0 / (now_ms() - start)) as u64));
}

/// `setoption name <Name> value <V>`
fn handle_setoption<F: FnMut(&str)>(state: &mut EngineState, line: &str, mut send: F) {
    let words: Vec<&str> = line.split_whitespace().collect();
    let (Some(start), Some(end)) = (words.iter().position(|&w| w == "name"), words.iter().position(|&w| w == "value")) else { return };
    let (name, Some(&value)) = (words[start + 1..end.max(start + 1)].join(" ").to_ascii_lowercase(), words.get(end + 1)) else { return };
    let on = value.eq_ignore_ascii_case("true");
    match name.as_str() {
        "ponder" => return state.search.ponder = on,
        "ownbook" => return state.own_book = on,
        #[cfg(not(target_arch = "wasm32"))]
        "uci_limitstrength" => return state.human.enabled = on,
        #[cfg(not(target_arch = "wasm32"))]
        "humantiming" => return state.human.timing = on,
        #[cfg(not(target_arch = "wasm32"))]
        "evalfile" => {
            // the path may have spaces
            let path = words[end + 1..].join(" ");
            state.net = None;
            if path != "<empty>" {
                match std::fs::read(&path).map_err(|e| e.to_string()).and_then(|bytes| Network::load(&bytes)) {
                    Ok(net) => state.net = Some(Arc::new(net)),
                    Err(e) => send(&format!("info string {path}: {e}, playing with the built-in network")),
                }
            }
            state.pos.use_net(state.net.clone());
            return;
        }
        _ => {}
    }
    let Ok(number) = value.parse::<i32>() else { return };
    match name.as_str() {
        "hash" => state.search.set_hash(number.clamp(1, MAX_HASH) as usize),
        "threads" => state.search.threads = number.clamp(0, MAX_THREADS) as usize,
        "move overhead" => state.search.overhead = number.clamp(0, 5000) as f64,
        "contempt" => state.search.contempt = number,
        #[cfg(not(target_arch = "wasm32"))]
        "uci_elo" => state.human.elo = number.clamp(crate::human::MIN_ELO, crate::human::MAX_ELO),
        _ => {
            params::set(&name, number);
        }
    }
}

/// `position startpos|fen <FEN> [moves <move>...]`. Moves count up to the first
/// that is not legal.
fn handle_position<'a, I: Iterator<Item = &'a str>>(state: &mut EngineState, parts: &mut I) {
    let kind = parts.next();
    let setup: Vec<&str> = parts.by_ref().take_while(|&word| word != "moves").collect();
    let pos = match kind {
        Some("startpos") => Position::startpos(),
        Some("fen") => match Position::from_fen(&setup.join(" ")) {
            Ok(pos) if is_playable(&pos) => pos,
            _ => return,
        },
        _ => return,
    };
    state.set_position(pos);
    state.last_capture = None;
    for uci in parts {
        let Some(m) = legal_move(&state.pos, uci) else { break };
        state.pos.make_move(m);
        state.last_capture = m.flag().is_capture().then(|| m.to_sq());
    }
}

/// One king each, the opponent's not to be captured, and not more pieces than a
/// game has: the search counts on that.
fn is_playable(pos: &Position) -> bool {
    let kings = pos.pieces.map(|p| p[PieceType::King as usize].count_ones());
    kings == [1, 1] && pos.occ_all.count_ones() <= 32 && !crate::movegen::is_in_check(pos, pos.side_to_move.opponent())
}

fn legal_move(pos: &Position, uci: &str) -> Option<Move> {
    let mut list = MoveList::new();
    crate::movegen::generate_legal_moves(pos, &mut list);
    list.as_slice().iter().copied().find(|m| m.to_uci() == uci)
}

fn handle_go<'a, I: Iterator<Item = &'a str>, F: FnMut(&str)>(state: &mut EngineState, parts: &mut I, mut send: F) {
    let start = now_ms();
    let number = state.searches;
    let mut parts = parts.peekable();
    let mut moves = Vec::new();
    let mut depth = None;
    let mut nodes = None;
    let mut movetime = None;
    let mut time = [None; 2];
    let mut increment = [0.0; 2];
    let mut moves_to_go = None;
    let mut infinite = false;
    let mut ponder = false;
    while let Some(word) = parts.next() {
        match word {
            "infinite" => infinite = true,
            "ponder" => ponder = true,
            "depth" | "nodes" | "movetime" | "wtime" | "btime" | "winc" | "binc" | "movestogo" => {
                let Some(value) = parts.peek().and_then(|v| v.parse::<f64>().ok()) else { continue };
                match word {
                    "depth" => depth = Some((value as i32).clamp(1, MAX_DEPTH)),
                    "nodes" => nodes = Some((value as u64).max(1)),
                    "movetime" => movetime = Some(value),
                    "wtime" => time[0] = Some(value),
                    "btime" => time[1] = Some(value),
                    "winc" => increment[0] = value,
                    "binc" => increment[1] = value,
                    _ => moves_to_go = Some(value).filter(|&n| n > 0.0),
                }
            }
            // the moves after `searchmoves`
            _ => moves.extend(legal_move(&state.pos, word)),
        }
    }
    let us = state.pos.side_to_move.idx();
    let (left, increment) = (time[us], increment[us]);

    #[cfg(not(target_arch = "wasm32"))]
    if state.human.enabled {
        let clock = crate::human::Clock { time_left: left, inc: increment, movetime };
        state.human.go(&state.pos, state.last_capture, &clock, ponder, &state.signals, number, &mut send);
        return;
    }

    // Opening book: bypass search entirely.
    if state.own_book && !infinite && !ponder && moves.is_empty() && book::should_probe_book(&state.pos) {
        if let Some(uci) = book::probe_book(&state.pos, &mut state.book_rng) {
            send("info string book move");
            send(&format!("bestmove {}", uci));
            return;
        }
    }

    const UNLIMITED_MS: f64 = 8000.0;
    let time = match (movetime, left) {
        _ if infinite => TimeControl::None,
        (Some(time), _) => TimeControl::PerMove(time),
        (_, Some(left)) => TimeControl::Clock { left, increment, moves_to_go },
        _ if depth.is_some() || nodes.is_some() || ponder => TimeControl::None,
        _ => TimeControl::PerMove(UNLIMITED_MS),
    };
    let limits = Limits { depth: depth.unwrap_or(MAX_DEPTH), nodes, time, moves, ponder, start, number };
    let outcome = state.search.run(&state.pos, &limits, &state.signals, &mut send);

    // The move may only go out once the GUI ends the search or the opponent
    // has played, even if there was nothing left to search.
    #[cfg(not(target_arch = "wasm32"))]
    {
        let signals = &state.signals;
        let told = || signals.stop.load(SeqCst) >= number || signals.quit.load(SeqCst) || ponder && signals.ponderhit.load(SeqCst) >= number;
        while (infinite || ponder) && !told() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    if outcome.best.is_null() {
        let mated = crate::movegen::is_in_check(&state.pos, state.pos.side_to_move);
        send(if mated { "info depth 0 score mate 0 pv (none)" } else { "info depth 0 score cp 0 pv (none)" });
        send("bestmove (none)");
        return;
    }
    let mut answer = format!("bestmove {}", outcome.best.to_uci());
    if let Some(reply) = outcome.reply {
        answer += &format!(" ponder {}", reply.to_uci());
    }
    send(&answer);
}
