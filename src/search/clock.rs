//! How long to think.

use super::params::*;

/// Milliseconds to keep back per move for what gets lost on the way to the GUI.
pub const DEFAULT_OVERHEAD: f64 = 20.0;

/// Milliseconds since 1970. On wasm32 the standard library has no clock, the
/// browser does.
#[cfg(target_arch = "wasm32")]
pub fn now_ms() -> f64 {
    js_sys::Date::now()
}

/// Milliseconds since 1970, but unmoved when somebody sets the system clock.
#[cfg(not(target_arch = "wasm32"))]
pub fn now_ms() -> f64 {
    use std::sync::OnceLock;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};
    static START: OnceLock<(Instant, f64)> = OnceLock::new();
    let (start, date) = START.get_or_init(|| (Instant::now(), SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64() * 1000.0));
    date + start.elapsed().as_secs_f64() * 1000.0
}

/// What the GUI says about time, in milliseconds.
#[derive(Clone, Copy, Debug)]
pub enum TimeControl {
    None,
    PerMove(f64),
    Clock { left: f64, increment: f64, moves_to_go: Option<f64> },
}

/// Time for one move, in milliseconds.
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    /// Enough for a normal move; no new iteration once it is used up.
    pub normal: f64,
    /// The search breaks off here.
    pub most: f64,
}

impl Budget {
    /// `overhead` is lost on every move without anybody thinking.
    pub fn new(control: TimeControl, ply: u32, ponder: bool, overhead: f64) -> Option<Budget> {
        match control {
            TimeControl::None => None,
            TimeControl::PerMove(time) => {
                // on short moves the reserve would eat up everything
                let time = time - overhead.min(time / 10.0);
                Some(Budget { normal: f64::MAX, most: time.max(1.0) })
            }
            TimeControl::Clock { left, increment, moves_to_go } => {
                let progress = (ply as f64 / 120.0).min(1.0);
                let moves = match moves_to_go {
                    Some(n) => n.clamp(1.0, TM_MOVES() as f64),
                    None if increment > 0.0 => TM_MOVES() as f64 + (TM_MOVES_END() - TM_MOVES()) as f64 * progress,
                    // nothing comes back, and the game may be a long one
                    None => TM_MOVES() as f64,
                };
                // What the increment doesn't pay of the overhead comes off the
                // clock on all the moves to come.
                let unpaid = (overhead - increment).max(0.0);
                let left = left.max(1.0);
                let free = (left - overhead - unpaid * moves).max(left / 8.0);
                let mut normal = free / moves + (increment - overhead).max(0.0) * TM_INC() as f64 / 100.0;
                if ponder {
                    normal *= 1.0 + TM_PONDER() as f64 / 100.0;
                }
                let ceiling = free * (TM_MAX_CLOCK() as f64 / 100.0).max(0.95 / moves);
                let normal = normal.min(ceiling);
                Some(Budget { normal, most: (normal * TM_MAX() as f64 / 100.0).min(ceiling) })
            }
        }
    }
}

/// Watches how settled the search is, to spend time where it matters.
pub struct Pace {
    /// Changes of the best move, recent iterations counting most.
    changes: f64,
    /// Running average of the score.
    average: Option<f64>,
    last_best: u32,
}

impl Pace {
    pub fn new() -> Self {
        Pace { changes: 0.0, average: None, last_best: 0 }
    }

    /// What to multiply the normal time with after an iteration that ended
    /// with this move and score and put `effort` of all nodes (0..1) into it.
    pub fn stretch(&mut self, best: u32, score: i32, effort: f64) -> f64 {
        self.changes = self.changes * 0.6 + (best != self.last_best && self.last_best != 0) as u8 as f64;
        self.last_best = best;
        let average = self.average.unwrap_or(score as f64);
        let drop = ((average - score as f64) / 100.0).clamp(-1.0, 3.0);
        self.average = Some(average + (score as f64 - average) * 0.4);

        let most = TM_EFFORT() as f64 / 100.0;
        let settled = most - (most - 0.5) * effort;
        settled * (1.0 + self.changes * TM_CHANGES() as f64 / 100.0) * (1.0 + drop * TM_DROP() as f64 / 100.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Game {
        base: f64,
        increment: f64,
        period: Option<u32>,
        overhead: f64,
        /// What really gets lost on a move.
        lag: f64,
    }

    impl Game {
        /// Plays with this much thinking and says how many moves the clock
        /// lasts, up to 300.
        fn moves(&self, think: impl Fn(usize, &Budget) -> f64) -> usize {
            let mut left = self.base;
            let mut to_go = self.period;
            for mv in 0..300 {
                let control = TimeControl::Clock { left, increment: self.increment, moves_to_go: to_go.map(|n| n as f64) };
                let budget = Budget::new(control, 2 * mv as u32, false, self.overhead).unwrap();
                assert!(budget.normal > 0.0 && budget.normal <= budget.most && budget.most < left, "{budget:?} with {left} left");
                // even the shortest search takes a moment
                left -= think(mv, &budget).clamp(0.3, budget.most.max(0.3)) + self.lag;
                if left <= 0.0 {
                    return mv;
                }
                left += self.increment;
                if let Some(n) = &mut to_go {
                    *n -= 1;
                    if *n == 0 {
                        *n = self.period.unwrap();
                        left += self.base;
                    }
                }
            }
            300
        }

        fn usual(&self) -> usize {
            const STRETCH: [f64; 6] = [0.6, 1.0, 1.4, 0.8, 2.5, 1.1];
            self.moves(|mv, budget| budget.normal * STRETCH[mv % 6])
        }

        /// With the longest think on every move.
        fn worst(&self) -> usize {
            self.moves(|_, budget| budget.most)
        }
    }

    fn game(base: f64, increment: f64, overhead: f64, lag: f64) -> Game {
        Game { base, increment, period: None, overhead, lag }
    }

    #[test]
    fn sudden_death_lasts_for_long_games() {
        for base in [60_000.0, 180_000.0] {
            // as much lost as was kept back, and what is usual on one machine
            assert!(game(base, 0.0, 20.0, 20.0).usual() >= 200);
            assert!(game(base, 0.0, 20.0, 20.0).worst() >= 80);
            assert!(game(base, 0.0, 20.0, 2.0).usual() == 300);
        }
        assert!(game(200.0, 0.0, 20.0, 1.0).usual() >= 120);
    }

    #[test]
    fn an_increment_lasts_forever() {
        for (base, increment, overhead, lag) in [
            (10_000.0, 100.0, 20.0, 20.0),
            (1000.0, 10.0, 20.0, 5.0),
            (1000.0, 10.0, 5.0, 5.0),
            (180_000.0, 2000.0, 1000.0, 1000.0),
            (60_000.0, 1000.0, 5000.0, 900.0),
        ] {
            let game = game(base, increment, overhead, lag);
            assert_eq!((game.usual(), game.worst()), (300, 300), "{base}+{increment}");
        }
    }

    #[test]
    fn every_period_is_reached() {
        for (overhead, lag) in [(20.0, 20.0), (1000.0, 1000.0), (5000.0, 500.0)] {
            let game = Game { period: Some(40), ..game(900_000.0, 0.0, overhead, lag) };
            assert_eq!(game.usual(), 300, "overhead {overhead}");
        }
        assert_eq!(Game { period: Some(40), ..game(900_000.0, 0.0, 20.0, 20.0) }.worst(), 300);
    }

    #[test]
    fn a_large_overhead_leaves_time_to_think() {
        let control = TimeControl::Clock { left: 60_000.0, increment: 0.0, moves_to_go: None };
        assert!(Budget::new(control, 0, false, 5000.0).unwrap().normal > 100.0);
        assert!(game(60_000.0, 0.0, 1000.0, 200.0).usual() >= 200);
        for left in [-100.0, 0.0, 3.0, 200.0] {
            let control = TimeControl::Clock { left, increment: 0.0, moves_to_go: Some(1.0) };
            let budget = Budget::new(control, 0, false, 5000.0).unwrap();
            assert!(budget.most > 0.0 && budget.most <= 200.0 / 8.0, "{budget:?} with {left} left");
        }
    }
}
