//! A weaker, human-like WizardBot. It looks only a few plies ahead, picks
//! among the reasonable moves the way a person tends to, sometimes overlooks
//! the reply, and spends its clock unevenly.
//!
//!   setoption name UCI_Elo value 600..2500   playing strength
//!   setoption name HumanTiming value false   answer at once

use std::io::{self, BufRead};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use wizardbot_engine::book;
use wizardbot_engine::movegen::{attackers_of, generate_legal_moves, is_in_check, see};
use wizardbot_engine::position::{Color, Move, MoveFlag, MoveList, PieceType, Position};
use wizardbot_engine::search::{
    iterative_deepening, SearchLimits, SearchState, GO_TOKEN, HARD_DEADLINE_BITS, HASH_MB, THREADS,
};
use wizardbot_engine::uci::{handle_uci_line, EngineState};

const MIN_ELO: i32 = 600;
const MAX_ELO: i32 = 2500;
const MATE: i32 = 30000;

/// (requested rating, rating the traits are tuned for), measured in games
/// against Stockfish's limited strength. Below 1500 is not measured.
const CALIBRATION: [(f64, f64); 5] =
    [(600.0, 600.0), (1500.0, 1310.0), (1850.0, 1800.0), (2245.0, 2100.0), (2500.0, 2320.0)];

struct Rng(u64);

impl Rng {
    fn new() -> Self {
        let seed = SystemTime::now().duration_since(UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
        Rng(seed | 1)
    }

    /// Uniform in [0, 1).
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let u = self.next().max(1e-12);
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * self.next()).cos()
    }

    fn pick(&mut self, weights: &[f64]) -> usize {
        let mut r = self.next() * weights.iter().sum::<f64>();
        for (i, w) in weights.iter().enumerate() {
            if r < *w {
                return i;
            }
            r -= w;
        }
        weights.len() - 1
    }
}

#[derive(Default)]
struct Clock {
    time_left: Option<f64>,
    inc: f64,
    movetime: Option<f64>,
}

struct Choice {
    mv: String,
    score: Option<i32>,
    depth: i32,
    /// Share of a normal move's thinking time this one deserves.
    effort: f64,
}

/// Leanings that stay the same for a whole game, so no two games feel alike.
struct Style {
    aggression: f64,
    trading: f64,
    flank: f64,
    favourite: [f64; 6],
}

impl Style {
    fn new(rng: &mut Rng) -> Self {
        let mut favourite = [0.0; 6];
        for f in &mut favourite {
            *f = 8.0 * rng.normal();
        }
        Style {
            aggression: 0.4 + 1.2 * rng.next(),
            trading: 2.0 * rng.next() - 0.5,
            flank: 2.0 * rng.next(),
            favourite,
        }
    }
}

struct Human {
    style: Style,
    elo: i32,
    timing: bool,
    rng: Rng,
    search: SearchState,
    /// Square the opponent just captured on, if the last move was a capture.
    recapture: Option<u8>,
}

impl Human {
    /// A trait's value at the current rating, given what it is for a
    /// beginner, a 1500 player and a 2500 player.
    fn level(&self, beginner: f64, club: f64, master: f64) -> f64 {
        let elo = self.tuned_elo();
        if elo < 1500.0 {
            beginner + (club - beginner) * (elo - MIN_ELO as f64) / (1500.0 - MIN_ELO as f64)
        } else {
            club + (master - club) * (elo - 1500.0) / 1000.0
        }
    }

    fn tuned_elo(&self) -> f64 {
        let elo = self.elo as f64;
        let i = CALIBRATION.iter().position(|&(asked, _)| elo <= asked).unwrap_or(4).max(1);
        let ((a0, t0), (a1, t1)) = (CALIBRATION[i - 1], CALIBRATION[i]);
        t0 + (t1 - t0) * (elo - a0) / (a1 - a0)
    }

    fn evaluate(&mut self, pos: &Position, depth: i32) -> i32 {
        let mut list = MoveList::new();
        generate_legal_moves(pos, &mut list);
        if list.as_slice().is_empty() {
            return if is_in_check(pos, pos.side_to_move) { -MATE } else { 0 };
        }
        if pos.halfmove_clock >= 100 {
            return 0;
        }
        let limits = SearchLimits { max_depth: depth, deadline_ms: f64::MAX };
        let mut score = 0;
        let token = GO_TOKEN.load(Ordering::SeqCst);
        iterative_deepening(&mut pos.clone(), &mut self.search, limits, token, |line: &str| {
            let mut words = line.split_whitespace();
            while let Some(word) = words.next() {
                if word == "score" {
                    let kind = words.next();
                    let value: i32 = words.next().and_then(|v| v.parse().ok()).unwrap_or(0);
                    score = match kind {
                        Some("mate") if value > 0 => MATE - value,
                        Some("mate") => -MATE - value,
                        _ => value,
                    };
                }
            }
        });
        score
    }

    /// What the move does for someone going by general principles, in
    /// centipawns. Not always right, which is the point.
    fn habits(&self, pos: &Position, m: Move) -> f64 {
        let (from, to) = (m.from_sq(), m.to_sq());
        let white = pos.side_to_move == Color::White;
        let rank = |s: u8| if white { s / 8 } else { 7 - s / 8 };
        let file = |s: u8| (s % 8) as usize;
        let forward = rank(to) as i32 - rank(from) as i32;
        let opening = pos.ply() < 20;
        let novice = self.level(1.0, 0.35, 0.0);
        let style = &self.style;

        let mut v = 4.0 * forward as f64 * style.aggression;
        match m.piece() {
            PieceType::Knight | PieceType::Bishop if opening => {
                if rank(from) == 0 {
                    v += 45.0;
                }
                if rank(to) == 0 {
                    v -= 50.0;
                }
            }
            PieceType::Pawn => {
                if opening && (file(from) == 3 || file(from) == 4) {
                    v += 35.0;
                }
                if file(from) == 0 || file(from) == 7 {
                    v += 25.0 * novice * style.flank - 10.0;
                }
                if opening && (file(from) == 5 || file(from) == 6) {
                    v -= 15.0;
                }
            }
            PieceType::Queen if opening => v += 40.0 * novice * style.aggression - 30.0,
            PieceType::Rook if opening => v -= 20.0,
            PieceType::King if !matches!(m.flag(), MoveFlag::KingCastle | MoveFlag::QueenCastle) => {
                if pos.ply() < 50 {
                    v -= 60.0;
                }
            }
            _ => {}
        }
        if matches!(m.flag(), MoveFlag::KingCastle | MoveFlag::QueenCastle) {
            v += 70.0;
        }
        if matches!(m.piece(), PieceType::Knight) && (file(to) == 0 || file(to) == 7) {
            v -= 25.0;
        }
        if m.flag().is_capture() {
            v += 25.0 * style.trading;
            if self.recapture == Some(to) {
                v += 30.0;
            }
        }
        let mut next = pos.clone();
        next.make_move(m);
        if is_in_check(&next, next.side_to_move) {
            v += 35.0 * novice * style.aggression;
        }
        v + style.favourite[m.piece() as usize % 6]
    }

    fn book_choice(&mut self, pos: &Position) -> Option<Choice> {
        // weaker players leave theory sooner
        if pos.ply() as f64 > self.level(5.0, 9.0, 16.0) {
            return None;
        }
        let moves = book::book_moves(pos);
        if moves.is_empty() {
            return None;
        }
        let sharpness = self.level(0.6, 1.0, 1.4);
        let weights: Vec<f64> = moves.iter().map(|&(_, n)| (n as f64).powf(sharpness)).collect();
        let mv = moves[self.rng.pick(&weights)].0.to_string();
        Some(Choice { mv, score: None, depth: 0, effort: 0.2 })
    }

    fn choose(&mut self, pos: &Position, pressure: f64) -> Option<Choice> {
        let mut list = MoveList::new();
        generate_legal_moves(pos, &mut list);
        let moves = list.as_slice().to_vec();
        if moves.len() <= 1 {
            let mv = moves.first()?.to_uci();
            return Some(Choice { mv, score: None, depth: 0, effort: 0.1 });
        }
        if let Some(choice) = self.book_choice(pos) {
            if moves.iter().any(|m| m.to_uci() == choice.mv) {
                return Some(choice);
            }
        }

        let mut depth = self.level(1.0, 4.0, 10.0).round() as i32;
        // Even good players calculate less when they don't see why they should,
        // or have no time to.
        if pressure > 1.0 {
            depth = depth.min(6);
        }
        if self.rng.next() < self.level(0.0, 0.10, 0.03) * pressure {
            depth = depth.min(2);
        }
        let before = material(pos);
        // Captures on offer right now are never missed; what gets missed are
        // threats and the tactics a move or two further on.
        let immediate: Vec<i32> = moves.iter().map(|&m| exchange_value(pos, m) - before).collect();
        let free_gain = *immediate.iter().max()?;
        // Occasionally an attack that is already on the board is forgotten.
        let forgotten = if self.rng.next() < self.level(0.13, 0.02, 0.002) * pressure {
            let attacked = attacked_pieces(pos);
            (!attacked.is_empty()).then(|| attacked[(self.rng.next() * attacked.len() as f64) as usize])
        } else {
            None
        };

        let mut scores = Vec::with_capacity(moves.len());
        let mut gains = Vec::with_capacity(moves.len());
        let mut values = Vec::with_capacity(moves.len());
        for (i, &m) in moves.iter().enumerate() {
            let mut next = pos.clone();
            next.make_move(m);
            scores.push(-self.evaluate(&next, (depth - 1).max(1)));

            let mut gain = immediate[i];
            if let Some(square) = forgotten.filter(|&s| s != m.from_sq() && free_gain < 200) {
                gain = gain_overlooking(&next, square) - before;
            } else if self.rng.next() < self.level(0.15, 0.85, 0.998) / pressure {
                gain = gain.min(two_move_value(&next) - before);
            }
            if self.rng.next() < self.level(0.75, 0.97, 1.0) && allows_mate(&next) {
                gain = -MATE;
            }
            gains.push(gain);
        }
        let best = *scores.iter().max()?;

        // The better the player, the more the engine's judgement of the
        // position counts and the less general habits and fancies do.
        let insight = self.level(0.08, 0.6, 1.0);
        let habit_weight = self.level(1.0, 0.35, 0.05);
        let whim_size = self.level(30.0, 14.0, 3.0);
        for (i, &m) in moves.iter().enumerate() {
            let positional = (scores[i] - best).max(-600) as f64;
            let whim = self.rng.normal() * whim_size;
            let habits = self.habits(pos, m) * habit_weight;
            values.push(gains[i] as f64 + insight * positional + habits + whim);
        }
        let top = values.iter().cloned().fold(f64::MIN, f64::max);
        let spread = self.level(28.0, 20.0, 7.0) * pressure;
        let weights: Vec<f64> = values.iter().map(|v| ((v - top) / spread).exp()).collect();

        let index = match scores.iter().position(|&s| s >= MATE - 2) {
            Some(mate) if self.rng.next() < self.level(0.85, 0.97, 1.0) => mate,
            _ => self.rng.pick(&weights),
        };

        // think longer when several moves compete, less when one stands out
        let close = scores.iter().filter(|&&s| best - s <= 60).count();
        let mut effort = match close {
            1 => 0.6,
            2..=4 => 1.4,
            _ => 1.0,
        };
        if self.recapture == Some(moves[index].to_sq()) && moves[index].flag().is_capture() {
            effort = 0.2;
        }
        Some(Choice { mv: moves[index].to_uci(), score: Some(scores[index]), depth, effort })
    }

    /// Time to sit on the move, in milliseconds.
    fn think_time(&mut self, pos: &Position, clock: &Clock, effort: f64) -> f64 {
        if let Some(movetime) = clock.movetime {
            return movetime * 0.9;
        }
        let Some(left) = clock.time_left else {
            return 800.0;
        };
        let move_number = pos.fullmove_number as f64;
        let budget = left / (45.0 - move_number).max(22.0) + clock.inc * 0.8;
        let opening = if move_number <= 6.0 { 0.3 } else { 1.0 };
        let mut time = budget * effort * opening * (0.55 * self.rng.normal()).exp();
        // the occasional long think over a middlegame position
        if effort > 0.5 && move_number > 8.0 && self.rng.next() < 0.06 {
            time *= 3.0;
        }
        let reaction = if left < 10_000.0 { 150.0 } else { 500.0 + 500.0 * self.rng.next() };
        time.max(reaction).min(left * 0.12 + clock.inc * 0.5).min(left * 0.5)
    }

    /// Returns false if the engine was told to quit while thinking.
    fn go(&mut self, pos: &Position, line: &str, input: &Receiver<String>) -> bool {
        let white = pos.side_to_move == Color::White;
        let mut clock = Clock::default();
        let mut words = line.split_whitespace();
        while let Some(word) = words.next() {
            let mut value = || words.next().and_then(|v| v.parse::<f64>().ok());
            match word {
                "wtime" if white => clock.time_left = value(),
                "btime" if !white => clock.time_left = value(),
                "winc" if white => clock.inc = value().unwrap_or(0.0),
                "binc" if !white => clock.inc = value().unwrap_or(0.0),
                "movetime" => clock.movetime = value(),
                _ => {}
            }
        }
        // no pondering: wait for the opponent to actually move
        if line.split_whitespace().any(|w| w == "ponder") {
            match input.recv() {
                Ok(reply) if reply != "quit" => {}
                _ => return false,
            }
        }

        let started = Instant::now();
        let pressure = match clock.time_left {
            Some(left) if left < 10_000.0 => 1.8,
            Some(left) if left < 30_000.0 => 1.3,
            _ => 1.0,
        };
        let Some(choice) = self.choose(pos, pressure) else {
            println!("bestmove 0000");
            return true;
        };
        let mut quit = false;
        if self.timing {
            let wait = Duration::from_millis(self.think_time(pos, &clock, choice.effort) as u64);
            match input.recv_timeout(wait.saturating_sub(started.elapsed())) {
                Ok(line) => quit = line == "quit",
                Err(RecvTimeoutError::Disconnected) => std::thread::sleep(wait.saturating_sub(started.elapsed())),
                Err(RecvTimeoutError::Timeout) => {}
            }
        }
        if let Some(score) = choice.score {
            let score = if score.abs() > MATE - 1000 {
                format!("mate {}", score.signum() * (MATE - score.abs()).max(1))
            } else {
                format!("cp {score}")
            };
            println!("info depth {} score {} time {} pv {}", choice.depth, score, started.elapsed().as_millis(), choice.mv);
        }
        println!("bestmove {}", choice.mv);
        !quit
    }
}

/// Square of the last move if it captured something.
fn capture_square(position_command: &str) -> Option<u8> {
    let (head, last) = position_command.trim_end().rsplit_once(' ')?;
    if !position_command.contains(" moves ") {
        return None;
    }
    let mut before = EngineState::new();
    handle_uci_line(&mut before, head.trim_end_matches(" moves"), |_| {});
    let last = last.as_bytes();
    let to = (last.get(2)? - b'a') + 8 * (last.get(3)? - b'1');
    before.pos.piece_at(to).map(|_| to)
}

fn material(pos: &Position) -> i32 {
    let mut total = 0;
    for square in 0..64 {
        if let Some((color, piece)) = pos.piece_at(square) {
            let value = match piece {
                PieceType::Pawn => 100,
                PieceType::Knight => 320,
                PieceType::Bishop => 330,
                PieceType::Rook => 500,
                PieceType::Queen => 900,
                _ => 0,
            };
            total += if color == pos.side_to_move { value } else { -value };
        }
    }
    total
}

/// Material for the side to move once the sensible captures have happened.
fn settle(pos: &mut Position, mut alpha: i32, beta: i32) -> i32 {
    let stand = material(pos);
    if stand >= beta {
        return stand;
    }
    alpha = alpha.max(stand);
    let mut list = MoveList::new();
    generate_legal_moves(pos, &mut list);
    for &m in list.as_slice() {
        if !(m.flag().is_capture() || m.flag().is_promotion()) || see(pos, m) < 0 {
            continue;
        }
        pos.make_move(m);
        let score = -settle(pos, -beta, -alpha);
        pos.unmake_move(m);
        if score >= beta {
            return score;
        }
        alpha = alpha.max(score);
    }
    alpha
}

/// Material for the mover after playing `m` and the exchanges it starts.
fn exchange_value(pos: &Position, m: Move) -> i32 {
    let mut next = pos.clone();
    next.make_move(m);
    -settle(&mut next, -MATE, MATE)
}

/// Own knights, bishops, rooks and pawns the opponent is attacking.
fn attacked_pieces(pos: &Position) -> Vec<u8> {
    let occupied = (0..64).filter(|&s| pos.piece_at(s).is_some()).fold(0u64, |b, s| b | 1 << s);
    let us = pos.side_to_move;
    (0..64)
        .filter(|&s| {
            matches!(pos.piece_at(s), Some((c, p)) if c == us && !matches!(p, PieceType::King | PieceType::Queen))
                && attackers_of(pos, us.opponent(), s, occupied) != 0
        })
        .collect()
}

/// Material for the mover, not noticing that the piece on `square` can be
/// taken. `pos` has the opponent to move.
fn gain_overlooking(pos: &Position, square: u8) -> i32 {
    let mut theirs = pos.clone();
    let mut list = MoveList::new();
    generate_legal_moves(&theirs, &mut list);
    let mut best = material(&theirs);
    for &m in list.as_slice() {
        if m.flag().is_capture() && m.to_sq() != square && see(&theirs, m) >= 0 {
            theirs.make_move(m);
            best = best.max(-settle(&mut theirs, -MATE, MATE));
            theirs.unmake_move(m);
        }
    }
    -best
}

/// Like `exchange_value`, but also sees what the opponent's next move can
/// set up: forks, skewers, discovered attacks. `pos` has the opponent to move.
fn two_move_value(pos: &Position) -> i32 {
    let mut theirs = pos.clone();
    let mut list = MoveList::new();
    generate_legal_moves(&theirs, &mut list);
    let mut best = MATE;
    for &reply in list.as_slice() {
        theirs.make_move(reply);
        let mut answers = MoveList::new();
        generate_legal_moves(&theirs, &mut answers);
        let mut answer = -MATE;
        for &a in answers.as_slice() {
            theirs.make_move(a);
            answer = answer.max(-settle(&mut theirs, -best, -answer));
            theirs.unmake_move(a);
            // already good enough that this reply is no worry
            if answer >= best {
                break;
            }
        }
        if answers.as_slice().is_empty() {
            answer = if is_in_check(&theirs, theirs.side_to_move) { -MATE } else { 0 };
        }
        theirs.unmake_move(reply);
        best = best.min(answer);
    }
    best
}

/// Whether the side to move can mate at once.
fn allows_mate(pos: &Position) -> bool {
    let mut next = pos.clone();
    let mut list = MoveList::new();
    generate_legal_moves(&next, &mut list);
    list.as_slice().iter().any(|&m| {
        next.make_move(m);
        let mut answers = MoveList::new();
        generate_legal_moves(&next, &mut answers);
        let mate = answers.as_slice().is_empty() && is_in_check(&next, next.side_to_move);
        next.unmake_move(m);
        mate
    })
}

fn main() {
    HASH_MB.store(16, Ordering::SeqCst);
    THREADS.store(1, Ordering::SeqCst);
    // the search is bounded by depth only; clock handling happens here
    HARD_DEADLINE_BITS.store(f64::MAX.to_bits(), Ordering::SeqCst);

    let (tx, input) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            if tx.send(line.trim().to_string()).is_err() {
                break;
            }
        }
    });

    let mut engine = EngineState::new();
    let mut rng = Rng::new();
    let style = Style::new(&mut rng);
    let mut human = Human { style, elo: 1400, timing: true, rng, search: SearchState::new(), recapture: None };
    while let Ok(line) = input.recv() {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.first().copied() {
            Some("uci") => {
                println!("id name WizardBot Human");
                println!("id author Merlin2LmmL");
                println!("option name UCI_Elo type spin default 1400 min {MIN_ELO} max {MAX_ELO}");
                println!("option name HumanTiming type check default true");
                println!("uciok");
            }
            Some("isready") => println!("readyok"),
            Some("setoption") => match words.as_slice() {
                [_, "name", "UCI_Elo", "value", v] => {
                    if let Ok(elo) = v.parse::<i32>() {
                        human.elo = elo.clamp(MIN_ELO, MAX_ELO);
                    }
                }
                [_, "name", "HumanTiming", "value", v] => human.timing = *v == "true",
                _ => {}
            },
            Some("ucinewgame") => {
                human.search = SearchState::new();
                human.recapture = None;
                human.style = Style::new(&mut human.rng);
                handle_uci_line(&mut engine, &line, |_| {});
            }
            Some("position") => {
                handle_uci_line(&mut engine, &line, |_| {});
                human.recapture = capture_square(&line);
            }
            Some("go") => {
                if !human.go(&engine.pos, &line, &input) {
                    break;
                }
            }
            Some("quit") => break,
            _ => {}
        }
    }
}
