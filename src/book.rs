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

pub fn probe_book(pos: &Position, rng: &mut BookRng) -> Option<String> {
    let key = pos.book_key();
    // tools/bookcheck.py has already thrown out every move that loses ground,
    // so any of them will do: pick by weight, leaving out the rarest ones.
    let candidates = OPENING_BOOK.get(key.as_str()).copied()?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn book_knows_the_position_after_a_double_push() {
        for (moves, expected) in [("e2e4", true), ("d2d4 d7d5", true), ("e2e4 e7e5 g1f3", true)] {
            let mut pos = Position::startpos();
            for uci in moves.split(' ') {
                let mut list = crate::position::MoveList::new();
                crate::movegen::generate_legal_moves(&pos, &mut list);
                let m = *list.as_slice().iter().find(|m| m.to_uci() == uci).unwrap();
                pos.make_move(m);
            }
            assert_eq!(!book_moves(&pos).is_empty(), expected, "after {moves}");
        }
    }

    #[test]
    fn book_moves_are_legal() {
        for (key, moves) in OPENING_BOOK.entries() {
            let pos = Position::from_fen(&format!("{key} 0 1")).unwrap();
            let mut list = crate::position::MoveList::new();
            crate::movegen::generate_legal_moves(&pos, &mut list);
            for (uci, _) in moves.iter() {
                assert!(list.as_slice().iter().any(|m| m.to_uci() == *uci), "{uci} in {key}");
            }
        }
    }
}
