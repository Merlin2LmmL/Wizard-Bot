//! A weaker, human-like WizardBot. It looks only a few plies ahead, picks
//! among the reasonable moves the way a person tends to, sometimes overlooks
//! the reply, and spends its clock unevenly.
//!
//!   setoption name UCI_Elo value 600..2400   playing strength
//!   setoption name HumanTiming value false   answer at once

use std::io::{self, BufRead};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use wizardbot_engine::book;
use wizardbot_engine::movegen::{generate_legal_moves, is_in_check, see};
use wizardbot_engine::position::{Color, Move, MoveFlag, MoveList, PieceType, Position};
use wizardbot_engine::search::{
    iterative_deepening, SearchLimits, SearchState, HARD_DEADLINE_BITS, HASH_MB, THREADS,
};
use wizardbot_engine::uci::{handle_uci_line, EngineState};

const MIN_ELO: i32 = 600;
const MAX_ELO: i32 = 2400;
const MATE: i32 = 30000;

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

struct Human {
    elo: i32,
    timing: bool,
    rng: Rng,
    search: SearchState,
    /// Square the opponent just captured on, if the last move was a capture.
    recapture: Option<u8>,
}

impl Human {
    /// 0 at the weakest setting, 1 at the strongest.
    fn skill(&self) -> f64 {
        (self.elo - MIN_ELO) as f64 / (MAX_ELO - MIN_ELO) as f64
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
        iterative_deepening(&mut pos.clone(), &mut self.search, limits, 0, |line: &str| {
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

    /// How natural a move looks before calculating anything.
    fn instinct(&self, pos: &Position, m: Move) -> f64 {
        let (from, to) = (m.from_sq(), m.to_sq());
        let forward = if pos.side_to_move == Color::White {
            (to / 8) as i32 - (from / 8) as i32
        } else {
            (from / 8) as i32 - (to / 8) as i32
        };
        let opening = pos.ply() < 20;
        let mut w: f64 = 1.0;
        if m.flag().is_capture() {
            w *= 1.8;
            if self.recapture == Some(to) {
                w *= 2.5;
            }
        }
        if m.flag().is_promotion() {
            w *= if m.flag().promo_piece() == PieceType::Queen { 3.0 } else { 0.1 };
        }
        let mut next = pos.clone();
        next.make_move(m);
        if is_in_check(&next, next.side_to_move) {
            w *= 1.5;
        }
        match forward {
            f if f > 0 => w *= 1.2,
            f if f < 0 => w *= 0.7,
            _ => {}
        }
        if matches!(m.flag(), MoveFlag::KingCastle | MoveFlag::QueenCastle) {
            w *= 2.5;
        } else if m.piece() == PieceType::King && opening {
            w *= 0.3;
        }
        if opening && matches!(m.piece(), PieceType::Knight | PieceType::Bishop) && from / 8 % 7 == 0 {
            w *= 1.6;
        }
        // moving something to where it can simply be taken is noticed early on
        if !m.flag().is_capture() && see(pos, m) < 0 {
            w *= 0.35;
        }
        w
    }

    fn book_choice(&mut self, pos: &Position) -> Option<Choice> {
        // weaker players leave theory sooner
        if pos.ply() as f64 > 5.0 + 10.0 * self.skill() {
            return None;
        }
        let moves = book::book_moves(pos);
        if moves.is_empty() {
            return None;
        }
        let sharpness = 0.6 + 0.8 * self.skill();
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

        let skill = self.skill();
        let depth = 1 + (skill * 7.0).round() as i32;
        let scores: Vec<i32> = moves
            .iter()
            .map(|&m| {
                let mut next = pos.clone();
                next.make_move(m);
                -self.evaluate(&next, (depth - 1).max(1))
            })
            .collect();
        let best = *scores.iter().max()?;
        let instinct_power = 1.0 - 0.6 * skill;
        let instincts: Vec<f64> = moves.iter().map(|&m| self.instinct(pos, m).powf(instinct_power)).collect();

        // Now and then the reply is simply not seen: the move gets chosen for
        // how it looks. Far more common for beginners and in a time scramble.
        let blunder_chance = (0.14 * (1.0 - skill).powf(2.0) + 0.006) * pressure;
        let index = if best < MATE - 100 && self.rng.next() < blunder_chance {
            let weights: Vec<f64> = instincts.iter().map(|w| w.powi(2)).collect();
            self.rng.pick(&weights)
        } else {
            // typical error size in centipawns, 160 at the bottom down to 10
            let spread = 160.0 * (10.0f64 / 160.0).powf(skill) * pressure;
            let weights: Vec<f64> = scores
                .iter()
                .zip(&instincts)
                .map(|(&s, &w)| {
                    let mut loss = (best - s).min(2000) as f64;
                    // a won or lost game is judged less precisely
                    loss /= 1.0 + (best.abs().min(1000) as f64) / 500.0;
                    w * (-loss / spread).exp()
                })
                .collect();
            // short mates get spotted
            match scores.iter().position(|&s| s >= MATE - 2) {
                Some(mate) if self.rng.next() < 0.6 + 0.4 * skill => mate,
                _ => self.rng.pick(&weights),
            }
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
    let mut human = Human { elo: 1400, timing: true, rng: Rng::new(), search: SearchState::new(), recapture: None };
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
