//! Hands out the moves of a node, the most promising first, and generates them
//! only when they are due.

use super::history::{Context, History, UNIT};
use super::params::*;
use crate::memory::partly;
use crate::movegen::*;
use crate::position::*;
use std::mem::MaybeUninit;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stage {
    Table,
    FindNoisy,
    Noisy,
    FindQuiet,
    Quiet,
    Losing,
    FindEvasions,
    Evasions,
    Done,
}

#[derive(Clone, Copy)]
pub struct Scored {
    pub mv: Move,
    pub score: i32,
}

struct ScoredList {
    entries: [MaybeUninit<Scored>; MAX_MOVES],
    next: usize,
    len: usize,
}

impl ScoredList {
    fn new() -> Self {
        // SAFETY: `len` says which entries are there.
        unsafe {
            partly(|list: *mut Self| {
                (*list).next = 0;
                (*list).len = 0;
            })
        }
    }

    fn clear(&mut self) {
        (self.next, self.len) = (0, 0);
    }

    #[inline(always)]
    fn push(&mut self, mv: Move, score: i32) {
        self.entries[self.len] = MaybeUninit::new(Scored { mv, score });
        self.len += 1;
    }

    /// Takes out any entry.
    #[inline]
    fn pop(&mut self) -> Option<Scored> {
        if self.next == self.len {
            return None;
        }
        self.len -= 1;
        // SAFETY: as in pop_best.
        Some(unsafe { self.entries[self.len].assume_init() })
    }

    /// Takes out the entry with the highest score.
    #[inline]
    fn pop_best(&mut self) -> Option<Scored> {
        // SAFETY: everything below len has been pushed.
        let left = unsafe { std::slice::from_raw_parts_mut(self.entries.as_mut_ptr().add(self.next) as *mut Scored, self.len - self.next) };
        let mut best = *left.first()?;
        let mut at = 0;
        for (i, &entry) in left.iter().enumerate() {
            if entry.score > best.score {
                (best, at) = (entry, i);
            }
        }
        left[at] = left[0];
        self.next += 1;
        Some(best)
    }
}

pub struct Picker {
    stage: Stage,
    table_move: Move,
    in_check: bool,
    noisy_only: bool,
    /// Captures have to win at least this much to come before the quiet moves.
    threshold: i32,
    list: ScoredList,
    /// Captures that compete with the quiet moves.
    doubtful: MoveList,
    /// Captures that lose material, for the end.
    losing: MoveList,
    given_back: usize,
}

/// Whether a move counts as a capture: it changes the material right away.
#[inline(always)]
pub fn is_noisy(m: Move) -> bool {
    m.flag().is_capture() || m.flag() == MoveFlag::PromoQ
}

/// Order of captures: by what they win, then by what is known about them.
#[inline(always)]
fn noisy_value(history: &History, side: usize, m: Move) -> i32 {
    let mut won = piece_value(m.captured());
    if m.flag().is_promotion() {
        won += piece_value(m.flag().promo_piece());
    }
    won * 16 + history.capture_odds(side, m)
}

/// Whether a capture that loses nothing should come before all quiet moves:
/// by what is known about it, and rather if it wins something.
#[inline]
fn convincing(pos: &Position, history: &History, side: usize, m: Move) -> bool {
    let odds = history.capture_odds(side, m);
    odds >= CAPTURE_FIRST() || odds + CAPTURE_WINS() >= CAPTURE_FIRST() && see_ge(pos, m, 1)
}

impl Picker {
    /// With a threshold only captures that win at least as much, unless in
    /// check: then it is always every move.
    #[inline(always)]
    pub fn new(table_move: Move, in_check: bool, captures_from: Option<i32>) -> Self {
        let mut stage = if in_check { Stage::FindEvasions } else { Stage::FindNoisy };
        if !table_move.is_null() && (in_check || captures_from.is_none() || is_noisy(table_move)) {
            stage = Stage::Table;
        }
        Picker {
            stage,
            table_move,
            in_check,
            noisy_only: captures_from.is_some(),
            threshold: captures_from.unwrap_or(0),
            list: ScoredList::new(),
            doubtful: MoveList::new(),
            losing: MoveList::new(),
            given_back: 0,
        }
    }

    /// What a capture has to win to come early. A valuable victim or good odds
    /// make up for a small loss.
    #[inline(always)]
    fn needed(&self, history: &History, side: usize, m: Move) -> i32 {
        if self.noisy_only {
            return self.threshold;
        }
        let odds = if FIRST_ODDS() != 0 { history.capture_odds(side, m) * FIRST_ODDS() / UNIT } else { 0 };
        -(piece_value(m.captured()) * FIRST_LOSS() / 100 + odds)
    }

    /// The next move; with `skip_quiets` only captures and checks. Its score is the log-odds from the history for a quiet
    /// move, and only good for ordering otherwise.
    pub fn next(&mut self, pos: &Position, history: &History, context: &Context, skip_quiets: bool) -> Option<Scored> {
        loop {
            match self.stage {
                Stage::Table => {
                    self.stage = if self.in_check { Stage::FindEvasions } else { Stage::FindNoisy };
                    let m = self.table_move;
                    let score = if is_noisy(m) { history.capture_odds(context.side, m) } else { history.quiet_odds(context, m) };
                    return Some(Scored { mv: m, score });
                }
                Stage::FindNoisy => {
                    let mut moves = MoveList::new();
                    generate_legal_captures(pos, &mut moves);
                    for &m in moves.as_slice() {
                        if m != self.table_move {
                            self.list.push(m, noisy_value(history, context.side, m));
                        }
                    }
                    self.stage = Stage::Noisy;
                }
                Stage::Noisy => match self.list.pop_best() {
                    Some(best) if !see_ge(pos, best.mv, self.needed(history, context.side, best.mv)) => {
                        if !self.noisy_only {
                            self.losing.push(best.mv);
                        }
                    }
                    Some(best) if self.noisy_only || convincing(pos, history, context.side, best.mv) => return Some(best),
                    Some(best) => self.doubtful.push(best.mv),
                    None => self.stage = if self.noisy_only { Stage::Done } else { Stage::FindQuiet },
                },
                Stage::FindQuiet => {
                    self.list.clear();
                    // the odds of quiet moves are kept without what speaks against them
                    for &m in self.doubtful.as_slice() {
                        self.list.push(m, history.capture_odds(context.side, m) + ODDS_AGAINST());
                    }
                    let mut moves = MoveList::new();
                    generate_legal_quiets(pos, &mut moves);
                    for &m in moves.as_slice() {
                        if m != self.table_move && (!skip_quiets || context.gives_check(m)) {
                            self.list.push(m, history.quiet_odds(context, m));
                        }
                    }
                    self.stage = Stage::Quiet;
                }
                Stage::Quiet if skip_quiets => match self.list.pop() {
                    Some(next) if is_noisy(next.mv) || context.gives_check(next.mv) => return Some(next),
                    Some(_) => {}
                    None => self.stage = Stage::Losing,
                },
                Stage::Quiet => match self.list.pop_best() {
                    Some(best) => return Some(best),
                    None => self.stage = Stage::Losing,
                },
                Stage::Losing => {
                    let next = self.losing.as_slice().get(self.given_back).copied();
                    self.given_back += 1;
                    return next.map(|mv| Scored { mv, score: history.capture_odds(context.side, mv) });
                }
                Stage::FindEvasions => {
                    let mut moves = MoveList::new();
                    generate_legal_moves(pos, &mut moves);
                    for &m in moves.as_slice() {
                        if m != self.table_move {
                            let score = if is_noisy(m) { (1 << 24) + noisy_value(history, context.side, m) } else { history.quiet_odds(context, m) };
                            self.list.push(m, score);
                        }
                    }
                    self.stage = Stage::Evasions;
                }
                Stage::Evasions => match self.list.pop_best() {
                    Some(best) if skip_quiets && !is_noisy(best.mv) => self.stage = Stage::Done,
                    best => return best,
                },
                Stage::Done => return None,
            }
        }
    }
}
