use crate::nnue::Evaluation;
use crate::position::Position;

/// Fits in the i16 score field of a transposition table entry.
pub const MATE_SCORE: i32 = 32_000;

/// How far off the network expects to be, in half octaves: `USUAL` is the
/// middle, two more mean twice the error.
pub type Doubt = u8;
pub const USUAL: Doubt = 3;

fn doubt_of(evaluation: &Evaluation) -> Doubt {
    // expected errors of 0.8, 1.1, 1.6, 2.3, 3.2, 4.5 and 6.4 % of a game
    const STEPS: [i32; 7] = [-39222, -36391, -33556, -30712, -27857, -24985, -22094];
    STEPS.iter().filter(|&&step| evaluation.doubt > step).count() as Doubt
}

/// What the network says from the side to move's view, 328 for a pawn, and how
/// sure it is.
#[inline]
pub fn evaluate_with_doubt(pos: &mut Position) -> (i32, Doubt) {
    let evaluation = pos.evaluation();
    (evaluation.value, doubt_of(&evaluation))
}

/// Only the value.
pub fn evaluate_raw(pos: &mut Position) -> i32 {
    pos.evaluation().value
}

/// Static evaluation in centipawns from the side to move's point of view.
pub fn evaluate(pos: &mut Position) -> i32 {
    evaluate_raw(pos) * 100 / 328
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn startpos_eval_is_near_zero() {
        let mut pos = Position::startpos();
        let e = evaluate(&mut pos);
        assert!(e.abs() < 100, "startpos eval too far from 0: {}", e);
    }
}
