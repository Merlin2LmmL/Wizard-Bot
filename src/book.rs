use crate::position::{Color, Position};

include!(concat!(env!("OUT_DIR"), "/opening_book_data.rs"));

// Tiny xorshift64* PRNG seeded from the current time, so we don't need
// `getrandom` unless the caller prefers that route (Cargo.toml already
// pulls in `getrandom`'s js feature as a fallback/alternative; this local
// RNG avoids the extra JS boundary hop for the common case).
pub struct BookRng(u64);

impl BookRng {
    pub fn new_seeded(pos: &Position) -> Self {
        let key_str = pos.book_key();
        let mut seed: u64 = 1;
        for b in key_str.bytes() {
            seed = seed.wrapping_mul(31).wrapping_add(b as u64);
        }
        // mix in the clock, or every new process plays the same line
        seed ^= (crate::search::now_ms() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        seed |= 1;
        let mut rng = BookRng(seed);
        rng.next_u64();
        rng
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

/// Only consult while ply < 16.
pub fn should_probe_book(pos: &Position) -> bool {
    pos.ply() < 16
}

/// Score of `pos` for the side to move from a short search.
fn quick_score(pos: &Position) -> i32 {
    let mut temp_pos = pos.clone();
    let mut temp_state = crate::search::SearchState::new();
    let limits = crate::search::SearchLimits {
        max_depth: 11,
        deadline_ms: crate::search::now_ms() + 90.0,
    };
    let mut score = 0;
    let token = crate::search::GO_TOKEN.load(std::sync::atomic::Ordering::SeqCst);
    crate::search::iterative_deepening(&mut temp_pos, &mut temp_state, limits, token, |line: &str| {
        let mut words = line.split_whitespace();
        while let Some(word) = words.next() {
            if word == "score" {
                let kind = words.next();
                let value = words.next().and_then(|v| v.parse::<i32>().ok());
                match (kind, value) {
                    (Some("cp"), Some(v)) => score = v,
                    (Some("mate"), Some(v)) => score = if v > 0 { 30000 - v } else { -30000 - v },
                    _ => {}
                }
                break;
            }
        }
    });
    score
}

/// Book moves are named lines of every quality, gambits and dubious sidelines
/// included. Keep only the ones a short search rates close to the best reply.
fn vet_candidates<'a>(pos: &Position, candidates: &[(&'a str, u32)]) -> Vec<(&'a str, u32)> {
    const MAX_LOSS_CP: i32 = 25;
    let mut list = crate::position::MoveList::new();
    crate::movegen::generate_legal_moves(pos, &mut list);

    // Try the most played replies only, to keep the time spent per move small.
    let mut by_weight: Vec<&(&str, u32)> = candidates.iter().collect();
    by_weight.sort_by(|x, y| y.1.cmp(&x.1));
    let mut scored: Vec<((&str, u32), i32)> = Vec::new();
    for &&(uci, w) in by_weight.iter().take(4) {
        let Some(&m) = list.as_slice().iter().find(|m| m.to_uci() == uci) else {
            continue;
        };
        let mut next = pos.clone();
        next.make_move(m);
        scored.push(((uci, w), -quick_score(&next)));
    }
    let Some(best) = scored.iter().map(|s| s.1).max() else {
        return Vec::new();
    };
    // Also compare against what the engine would play without the book, so a
    // book that only offers bad moves is skipped altogether.
    let free = quick_score(pos);
    let floor = best.max(free) - MAX_LOSS_CP;
    scored.into_iter().filter(|s| s.1 >= floor).map(|s| s.0).collect()
}

pub fn probe_book(pos: &Position, rng: &mut BookRng) -> Option<String> {
    let key = pos.book_key();
    let all = OPENING_BOOK.get(key.as_str())?;
    if all.is_empty() {
        return None;
    }
    let vetted = vet_candidates(pos, all);
    let candidates = &vetted[..];

    // Single-candidate (or multi-candidate shallow-eval fallback):
    // existing weight-based RNG with 8% floor + fix B position-derived seed.
    let max_weight = candidates.iter().map(|(_, w)| *w).max().unwrap_or(0);
    if max_weight == 0 {
        return None;
    }
    let floor = (max_weight as f64 * 0.08).ceil() as u32;
    let survivors: Vec<&(&str, u32)> = candidates.iter().filter(|(_, w)| *w >= floor).collect();
    if survivors.is_empty() {
        return None;
    }
    let total: u64 = survivors.iter().map(|(_, w)| *w as u64).sum();
    if total == 0 {
        return None;
    }
    let mut r = rng.next_u64() % total;
    let mut chosen: Option<&str> = None;
    for (uci, w) in survivors {
        if r < *w as u64 {
            chosen = Some(uci);
            break;
        }
        r -= *w as u64;
    }
    let chosen = chosen?;

    // Validate against actual legal moves (from+to+promotion match).
    let mut list = crate::position::MoveList::new();
    crate::movegen::generate_legal_moves(pos, &mut list);
    for &m in list.as_slice() {
        if m.to_uci() == chosen {
            return Some(chosen.to_string());
        }
    }
    None
}

#[allow(dead_code)]
fn _color_unused(_c: Color) {}

/// Every book reply with the number of named lines that play it.
pub fn book_moves(pos: &Position) -> &'static [(&'static str, u32)] {
    if !should_probe_book(pos) {
        return &[];
    }
    let key = pos.book_key();
    OPENING_BOOK.get(key.as_str()).copied().unwrap_or(&[])
}

/// Public helper for recursive book filter in search: returns the list of
/// candidate UCI strings for the current position, or empty if out of range / no entry.
pub fn get_book_candidates(pos: &Position) -> Vec<&'static str> {
    if !should_probe_book(pos) {
        return vec![];
    }
    let key = pos.book_key();
    if let Some(slice) = OPENING_BOOK.get(key.as_str()) {
        if !slice.is_empty() {
            return slice.iter().map(|(u, _w)| *u).collect();
        }
    }
    vec![]
}
