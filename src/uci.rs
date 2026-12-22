use crate::position::*;
use crate::search::{MAX_DEPTH, CLOCK_START_BITS, HARD_DEADLINE_BITS, PONDER_HARD_MS, PONDER_SOFT_MS, iterative_deepening, SearchLimits, SearchState, GO_TOKEN, HASH_MB, SOFT_DEADLINE_BITS, STOP_FLAG, THREADS};
use crate::book;
use std::sync::atomic::Ordering;

/// wasm32-unknown-unknown has no OS clock: std::time::SystemTime::now() and
/// std::time::Instant::now() both panic outright there (not just return a
/// wrong value) with "time not implemented on this platform". js_sys::Date
/// is what actually reaches the browser clock via JS interop, so we route
/// through that on wasm32 and keep the normal std path everywhere else.
fn now_ms() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        js_sys::Date::now()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as f64
    }
}

pub struct EngineState {
    pub pos: Position,
    pub search: SearchState,
    pub book_rng: book::BookRng,
    /// Square of the last move if it captured, for the limited-strength player.
    last_capture: Option<u8>,
    #[cfg(not(target_arch = "wasm32"))]
    pub human: crate::human::Human,
}

impl EngineState {
    pub fn new() -> Self {
        EngineState {
            pos: Position::startpos(),
            search: SearchState::new(),
            book_rng: book::BookRng::new_seeded(&Position::startpos()),
            last_capture: None,
            #[cfg(not(target_arch = "wasm32"))]
            human: crate::human::Human::new(),
        }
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
            send("id name WizardBot");
            send("id author Merlin2LmmL");
            send("option name Hash type spin default 256 min 1 max 32768");
            send("option name Threads type spin default 0 min 0 max 512");
            send("option name Contempt type spin default 0 min 0 max 200");
            #[cfg(not(target_arch = "wasm32"))]
            {
                use crate::human::{MAX_ELO, MIN_ELO};
                send("option name UCI_LimitStrength type check default false");
                send(&format!("option name UCI_Elo type spin default 1500 min {MIN_ELO} max {MAX_ELO}"));
                send("option name HumanTiming type check default true");
            }
            for &(name, _, default, min, max) in crate::search::params::ALL {
                send(&format!("option name {name} type spin default {default} min {min} max {max}"));
            }
            send("uciok");
            #[cfg(target_arch = "wasm32")]
            let threading_str = "false";
            #[cfg(target_arch = "wasm32")]
            let cores_str = "wasm (no OS threads)";
            #[cfg(not(target_arch = "wasm32"))]
            let threading_str = &format!("{:?}", cfg!(feature = "parallel-search"));
            #[cfg(not(target_arch = "wasm32"))]
            let cores_str = &format!("{:?}", std::thread::available_parallelism());
            send(&format!("info string THREAD_DEBUG threading={} cores={:?}", threading_str, cores_str));
        }
        "evalfull" => {
            let nnue_pos = crate::eval::to_nnue(&state.pos);
            let v = crate::eval::nnue().map_or(0, |n| n.evaluate(&nnue_pos));
            send(&format!("evalfull {v}"));
        }
        "evalraw" => {
            send(&format!("evalraw {}", crate::eval::evaluate_raw(&mut state.pos)));
        }
        "isready" => {
            send("readyok");
        }
        "ucinewgame" => {
            GO_TOKEN.fetch_add(1, Ordering::SeqCst);
            state.pos = Position::startpos();
            state.search = SearchState::new();
            #[cfg(not(target_arch = "wasm32"))]
            state.human.new_game();
        }
        "position" => {
            GO_TOKEN.fetch_add(1, Ordering::SeqCst);
            handle_position(state, &mut parts);
        }
        "go" => {
            handle_go(state, &mut parts, send);
        }
        "stop" => {
            STOP_FLAG.store(true, Ordering::SeqCst);
            GO_TOKEN.fetch_add(1, Ordering::SeqCst);
        }
        "quit" => {
            // no-op, matches original
        }
        _ if cmd.starts_with("setoption") || line.starts_with("setoption") => {
            handle_setoption(state, line);
        }
        _ => {
            // unknown line: ignore
        }
    }
}

/// `setoption name <Name> value <V>`; only Hash and Threads are used.
fn handle_setoption(state: &mut EngineState, line: &str) {
    let words: Vec<&str> = line.split_whitespace().collect();
    #[cfg(not(target_arch = "wasm32"))]
    if let [_, "name", option, "value", v] = words.as_slice() {
        let human = &mut state.human;
        match option.to_ascii_lowercase().as_str() {
            "uci_limitstrength" => return human.enabled = *v == "true",
            "humantiming" => return human.timing = *v == "true",
            "uci_elo" => {
                if let Ok(elo) = v.parse::<i32>() {
                    human.elo = elo.clamp(crate::human::MIN_ELO, crate::human::MAX_ELO);
                }
                return;
            }
            _ => {}
        }
    }
    let name = words.iter().position(|&w| w == "name").map(|i| words[i + 1..].iter().take_while(|&&w| w != "value").copied().collect::<Vec<_>>().join(" "));
    let value = words.iter().position(|&w| w == "value").and_then(|i| words.get(i + 1)).and_then(|v| v.parse::<i32>().ok());
    match (name.as_deref().map(str::to_ascii_lowercase).as_deref(), value) {
        (Some("hash"), Some(mb)) => {
            HASH_MB.store(mb.max(1) as usize, Ordering::Relaxed);
            state.search = SearchState::new();
        }
        (Some("threads"), Some(n)) => THREADS.store(n.max(0) as usize, Ordering::Relaxed),
        (Some("contempt"), Some(c)) => crate::search::CONTEMPT.store(c, Ordering::Relaxed),
        (Some(name), Some(v)) => {
            crate::search::params::set(name, v);
        }
        _ => {}
    }
}

fn handle_position<'a, I: Iterator<Item = &'a str>>(state: &mut EngineState, parts: &mut I) {
    let mut tokens: Vec<&str> = parts.collect();
    if tokens.is_empty() {
        return;
    }
    let mut idx = 0;
    let new_pos = if tokens[idx] == "startpos" {
        idx += 1;
        Position::startpos()
    } else if tokens[idx] == "fen" {
        idx += 1;
        let mut fen_parts = Vec::new();
        while idx < tokens.len() && tokens[idx] != "moves" {
            fen_parts.push(tokens[idx]);
            idx += 1;
        }
        let fen = fen_parts.join(" ");
        match Position::from_fen(&fen) {
            Ok(p) => p,
            Err(_) => return,
        }
    } else {
        return;
    };

    state.pos = new_pos;
    state.last_capture = None;

    if idx < tokens.len() && tokens[idx] == "moves" {
        idx += 1;
        while idx < tokens.len() {
            let uci = tokens[idx];
            let mut list = MoveList::new();
            crate::movegen::generate_legal_moves(&state.pos, &mut list);
            let mut applied = false;
            for &m in list.as_slice() {
                if m.to_uci() == uci {
                    state.pos.make_move(m);
                    state.last_capture = m.flag().is_capture().then(|| m.to_sq());
                    applied = true;
                    break;
                }
            }
            if !applied {
                break;
            }
            idx += 1;
        }
    }
    let _ = tokens.drain(..0); // silence unused mut warning in some configs
}

fn handle_go<'a, I: Iterator<Item = &'a str>, F: FnMut(&str)>(state: &mut EngineState, parts: &mut I, mut send: F) {
    STOP_FLAG.store(false, Ordering::SeqCst);
    let token = GO_TOKEN.fetch_add(1, Ordering::SeqCst) + 1;
    state.search.shared.new_generation();

    let mut max_depth = MAX_DEPTH;
    let mut node_limit = 0u64;
    let mut movetime_ms: Option<f64> = None;
    let mut infinite = false;
    let mut ponder = false;
    let mut wtime_ms: Option<f64> = None;
    let mut btime_ms: Option<f64> = None;
    let mut winc_ms: Option<f64> = None;
    let mut binc_ms: Option<f64> = None;
    let mut movestogo: Option<f64> = None;

    let tokens: Vec<&str> = parts.collect();
    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            "depth" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<i32>().ok()) {
                    max_depth = v;
                }
                i += 2;
            }
            "nodes" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    node_limit = v;
                }
                i += 2;
            }
            "movetime" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                    movetime_ms = Some(v);
                }
                i += 2;
            }
            "infinite" => {
                infinite = true;
                i += 1;
            }
            "ponder" => {
                ponder = true;
                i += 1;
            }
            "wtime" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                    wtime_ms = Some(v);
                }
                i += 2;
            }
            "btime" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                    btime_ms = Some(v);
                }
                i += 2;
            }
            "winc" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                    winc_ms = Some(v);
                }
                i += 2;
            }
            "movestogo" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                    movestogo = Some(v);
                }
                i += 2;
            }
            "binc" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                    binc_ms = Some(v);
                }
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    if state.human.enabled {
        let white = state.pos.side_to_move == Color::White;
        let clock = crate::human::Clock {
            time_left: if white { wtime_ms } else { btime_ms },
            inc: if white { winc_ms } else { binc_ms }.unwrap_or(0.0),
            movetime: movetime_ms,
        };
        CLOCK_START_BITS.store(0, Ordering::SeqCst);
        state.human.go(&state.pos, state.last_capture, &clock, ponder, &mut send);
        return;
    }

    const HARD_CAP_MS: f64 = 20.0 * 60.0 * 1000.0;
    let now = now_ms();
    let (time_left, inc) = if state.pos.side_to_move == Color::White {
        (wtime_ms.unwrap_or(0.0), winc_ms.unwrap_or(0.0))
    } else {
        (btime_ms.unwrap_or(0.0), binc_ms.unwrap_or(0.0))
    };
    let mut soft_deadline_ms = 0.0;
    let deadline_ms = if infinite {
        now + HARD_CAP_MS
    } else if let Some(mt) = movetime_ms {
        now + mt.min(HARD_CAP_MS)
    } else if time_left > 0.0 {
        // Leave a safety margin for GUI/pipe latency and never plan to use
        // more than a fraction of the clock, so low-time moves can't flag.
        const OVERHEAD_MS: f64 = 30.0;
        use crate::search::params::{TM_FIT, TM_HARD, TM_INC, TM_LAT, TM_MOVES, TM_MOVES0, TM_OPP, TM_RAMP, TM_SOFT};
        // Without an increment the clock only shrinks, so plan for a longer
        // game, and keep back what every move costs in transmission delay.
        let planned = if inc > 0.0 { TM_MOVES.get() } else { TM_MOVES0.get() } as f64;
        let moves_left = movestogo.unwrap_or(planned).clamp(1.0, 50.0);
        let usable = (time_left - TM_LAT.get() as f64 * moves_left).max(time_left * 0.5);
        let mut base = usable / moves_left;
        if TM_OPP.get() != 0 {
            // A clock lead can be turned into thinking time and a deficit
            // asks for speed, within modest limits.
            let their_time = if state.pos.side_to_move == Color::White { btime_ms } else { wtime_ms };
            if let Some(theirs) = their_time.filter(|t| *t > 0.0) {
                let lead = (time_left / theirs).ln().clamp(-1.0, 1.0);
                base *= (1.0 + lead * TM_OPP.get() as f64 / 100.0).clamp(0.7, 1.5);
            }
        }
        base += inc * TM_INC.get() as f64 / 100.0;
        // the fitted rule stops well before its soft limit most of the time
        let (soft_factor, hard_factor) = if TM_FIT.get() != 0 { (2.6, 1.3) } else { (1.0, 1.0) };
        let hard = (base * TM_HARD.get() as f64 / 100.0 * hard_factor).min(time_left * 0.45) - OVERHEAD_MS;
        let hard = hard.max(5.0).min(HARD_CAP_MS);
        // Normally stop around here; the search stretches or shrinks this
        // depending on how settled the best move is.
        let mut soft = base * TM_SOFT.get() as f64 / 100.0 * soft_factor;
        if TM_RAMP.get() != 0 {
            // Save clock in the opening, where a deeper search changes the
            // move less often; what is saved gets spent later through the
            // larger time_left.
            let moves_played = state.pos.fullmove_number.saturating_sub(1) as f64;
            soft *= 1.0 - TM_RAMP.get() as f64 / 100.0 * (-moves_played / 25.0).exp();
        }
        soft_deadline_ms = now + soft.min(hard);
        now + hard
    } else if max_depth < MAX_DEPTH || node_limit > 0 {
        // Pure fixed-depth or fixed-node search: no clock.
        now + HARD_CAP_MS
    } else {
        now + 8000.0_f64.min(HARD_CAP_MS)
    };
    let mut deadline_ms = deadline_ms;
    CLOCK_START_BITS.store(0, Ordering::SeqCst);
    if ponder && time_left > 0.0 {
        // Think without a clock until `ponderhit` says the guess was right.
        PONDER_SOFT_MS.store((soft_deadline_ms - now).max(0.0).to_bits(), Ordering::SeqCst);
        PONDER_HARD_MS.store((deadline_ms - now).to_bits(), Ordering::SeqCst);
        soft_deadline_ms = 0.0;
        deadline_ms = now + HARD_CAP_MS;
    }
    SOFT_DEADLINE_BITS.store(soft_deadline_ms.to_bits(), Ordering::SeqCst);
    HARD_DEADLINE_BITS.store(deadline_ms.to_bits(), Ordering::SeqCst);

    // Opening book: bypass search entirely.
    if !infinite && !ponder && book::should_probe_book(&state.pos) {
        if let Some(uci) = book::probe_book(&state.pos, &mut state.book_rng) {
            send("info string book move");
            send(&format!("bestmove {}", uci));
            return;
        }
    }

    crate::search::NODE_LIMIT.store(node_limit, Ordering::Relaxed);
    let limits = SearchLimits { max_depth, deadline_ms };
    let best_move = iterative_deepening(&mut state.pos, &mut state.search, limits, token, |line| send(line));

    // The move may only go out once the GUI ends the search or the opponent
    // has played, even if there was nothing left to search.
    #[cfg(not(target_arch = "wasm32"))]
    while (infinite || ponder)
        && !STOP_FLAG.load(Ordering::Relaxed)
        && !crate::search::QUIT.load(Ordering::Relaxed)
        && !(ponder && CLOCK_START_BITS.load(Ordering::Relaxed) != 0)
    {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }

    if best_move.is_null() {
        // Terminal: no legal moves. Determine checkmate vs stalemate.
        let mut list = crate::position::MoveList::new();
        crate::movegen::generate_legal_moves(&state.pos, &mut list);
        let has_legal = list.count > 0;
        if !has_legal {
            let in_check = crate::movegen::is_in_check(&state.pos, state.pos.side_to_move);
            if in_check {
                // Checkmate: positive mate 0 per Stockfish convention (captured session reference)
                send("info depth 0 score mate 0 pv (none)");
            } else {
                // Stalemate
                send("info depth 0 score cp 0 pv (none)");
            }
        }
        send("bestmove (none)");
    } else {
        send(&format!("bestmove {}", best_move.to_uci()));
    }
}
