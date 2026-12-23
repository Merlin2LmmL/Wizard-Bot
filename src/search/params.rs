//! The numbers of the search and the time management. Each is a UCI option of
//! the same name, so tools can tune it; the feature `fixed-params` turns those
//! of the search into constants.

use std::sync::atomic::{AtomicI32, Ordering};

pub struct Param {
    pub name: &'static str,
    pub default: i32,
    pub min: i32,
    pub max: i32,
    value: &'static AtomicI32,
}

macro_rules! params {
    (runtime { $($rname:ident = $rdefault:literal, $rmin:literal, $rmax:literal;)* }
     search { $($name:ident = $default:literal, $min:literal, $max:literal;)* }) => {
        mod values {
            use super::AtomicI32;
            $(pub static $rname: AtomicI32 = AtomicI32::new($rdefault);)*
            #[cfg(not(feature = "fixed-params"))]
            mod search {
                use super::AtomicI32;
                $(pub static $name: AtomicI32 = AtomicI32::new($default);)*
            }
            #[cfg(not(feature = "fixed-params"))]
            pub use search::*;
        }

        /// Everything that can be set.
        pub static ALL: &[Param] = &[
            $(Param { name: stringify!($rname), default: $rdefault, min: $rmin, max: $rmax, value: &values::$rname },)*
            $(#[cfg(not(feature = "fixed-params"))]
            Param { name: stringify!($name), default: $default, min: $min, max: $max, value: &values::$name },)*
        ];

        $(#[allow(non_snake_case)]
        #[inline(always)]
        pub fn $rname() -> i32 {
            values::$rname.load(Ordering::Relaxed)
        })*

        $(#[allow(non_snake_case)]
        #[inline(always)]
        pub fn $name() -> i32 {
            #[cfg(feature = "fixed-params")]
            return $default;
            #[cfg(not(feature = "fixed-params"))]
            values::$name.load(Ordering::Relaxed)
        })*
    };
}

/// Sets a parameter by name; false if there is none.
pub fn set(name: &str, value: i32) -> bool {
    let param = ALL.iter().find(|p| p.name.eq_ignore_ascii_case(name));
    if let Some(p) = param {
        p.value.store(value.clamp(p.min, p.max), Ordering::Relaxed);
    }
    param.is_some()
}

params! {
    runtime {
        // moves the remaining time should last for, at the start and in the end
        TM_MOVES = 46, 15, 100;
        TM_MOVES_END = 24, 8, 60;
        // percent more time for each step of doubt about the position
        TM_DOUBT = 0, 0, 30;
        // percent of the increment to spend
        TM_INC = 80, 0, 100;
        // most a move may take: percent of the normal time and of the clock
        TM_MAX = 500, 100, 1500;
        TM_MAX_CLOCK = 40, 5, 80;
        // how much the normal time stretches, in percent
        TM_EFFORT = 210, 100, 300;
        TM_CHANGES = 40, 0, 200;
        TM_DROP = 25, 0, 200;
        // percent more when the opponent's time is ours too
        TM_PONDER = 25, 0, 100;
    }
    search {
        // aspiration window
        ASP_BASE = 20, 4, 100;
        ASP_GROW = 68, 10, 200;

        // a static evaluation this far beyond the window settles a shallow node
        STAND_DEPTH = 5, 0, 20;
        STAND_BASE = 68, -100, 500;
        STAND_SLOPE = 52, 0, 300;
        // for the square of the depth, in tenths
        STAND_CURVE = 5, -50, 200;
        STAND_CUT = 102, 0, 400;
        STAND_TREND = 43, 0, 200;
        // for 100 units of correction
        STAND_DOUBT = 11, 0, 200;
        // with a quiet move in the table, and close to the expected line
        STAND_QUIET = 13, -200, 600;
        STAND_LINE = 8, -200, 600;
        // so many plies deeper it still counts if the captures agree
        STAND_LOOK = 0, 0, 16;
        STAND_ATTACKED = 0, 0, 300;
        LINE_STAYS = 0, 0, 1;
        // how far the doubt of our own network counts, in percent, and what it
        // adds for null moves and takes from the reduction for each step
        DOUBT_STAND = 70, -200, 200;
        DOUBT_FUT = 0, -200, 200;
        DOUBT_CORR = 0, -200, 200;
        DOUBT_QS = 0, -200, 200;
        DOUBT_NULL = 0, -400, 400;
        DOUBT_PROBE = 0, -200, 200;
        DOUBT_RAZOR = 0, -200, 200;
        DOUBT_RED = 0, -200, 600;
        DOUBT_SING = 0, -200, 200;
        DOUBT_SKIP = 0, -200, 200;
        DOUBT_FUTC = 0, -200, 200;
        // from this doubt on, and this near to beta, the end of a line gets one
        // more ply
        DOUBT_LEAF = 8, 4, 8;
        DOUBT_NEAR = 100, 0, 1000;
        // worth of each step of doubt for the side we play
        DOUBT_LIKE = 0, -60, 60;
        // how much of the part above beta is kept, in percent
        BLEND = 35, 0, 100;
        // the same for searched nodes: beta counts as much as so many tenths of
        // a ply
        SOFTEN = 10, 0, 60;
        RAZOR_DEPTH = 3, 0, 12;
        RAZOR_BASE = 480, 0, 1200;
        RAZOR_SLOPE = 156, 0, 800;
        RAZOR_CUT = 109, -500, 1000;

        // How deep a table entry has to be to settle a node: plies more for
        // scores above beta, less for those below. Up to the depth HASH_GUARD
        // only scores on the expected side count.
        HASH_HIGH = 0, -1, 2;
        HASH_LOW = 0, -2, 2;
        HASH_GUARD = 1, 0, 20;
        // off at the maximum
        HASH_FAR = 870, 50, 3000;

        NULL_DEPTH = 1, 1, 8;
        NULL_BASE = 407, 100, 800;
        NULL_SLOPE = 38, 0, 80;
        NULL_EVAL = 175, 50, 1000;
        NULL_MARGIN = 57, -200, 300;
        NULL_VERIFY = 14, 6, 40;
        // also where no move is expected to reach beta
        NULL_ALWAYS = 0, 0, 1;
        // evaluation it takes more there, and less per 100 units of trend
        NULL_ALL = -6, -300, 600;
        NULL_ATTACKED = 0, -100, 400;
        NULL_TREND = -3, -100, 200;
        // a ply less after a null move that failed by no more than this
        NULL_NEAR = 16, 0, 300;

        PROBE_DEPTH = 5, 3, 20;
        PROBE_MARGIN = 283, 50, 800;
        PROBE_REDUCTION = 2, 2, 8;
        // lower when things get better, higher where no cut is expected, and
        // plies less for a pile of 1000 units above it
        PROBE_TREND = 5, -100, 300;
        PROBE_ALL = -7, -200, 800;
        PROBE_MORE = 0, 0, 6;

        IIR_DEPTH = 3, 1, 20;
        // also with a move from a search so many plies shallower
        IIR_OLD = 7, 1, 20;
        IIR_TWICE = 30, 2, 30;

        // singular moves
        SING_DEPTH = 5, 4, 20;
        SING_TT = 4, 0, 8;
        SING_MARGIN = 23, 2, 100;
        SING_DOUBLE = 23, 0, 300;
        SING_TRIPLE = 481, 0, 1500;
        SING_LINE = 0, -20, 60;
        // plies less where the table move isn't the only good one
        SING_LESS = 1, 0, 4;
        SING_CUT = 1, 0, 4;
        SING_TRUST = 7, -200, 200;
        // In shallow nodes a ply more for the table move without a test, if the
        // evaluation is this far below alpha. Off at the maximum.
        SING_SHALLOW = 1034, 0, 2000;
        SING_WIDER = 0, 0, 1;
        // how much of the score above beta is kept when several moves are good
        MULTI_BLEND = 85, 0, 150;

        // Late moves are reduced by how unlikely it is that they turn out best.
        // The parts of the log-odds come from full searches of sampled moves;
        // everything is in 1/1024 plies, for a move number or depth e times as
        // high, a pawn more between evaluation and alpha and so on.
        RED_BASE = 589, -4000, 6000;
        RED_MOVES = 841, 0, 3000;
        RED_DEPTH = 552, 0, 3000;
        RED_BOTH = -60, -1000, 1000;
        RED_HISTORY = 445, 0, 3000;
        RED_GAP = 1357, 0, 4000;
        RED_GAP_MAX = 218, 0, 1500;
        RED_CUT = 61, -4000, 4000;
        RED_PV = 1340, -1000, 4000;
        RED_TREND = 579, -1000, 3000;
        RED_CHECK = 942, -1000, 4000;
        RED_CAPTURE = 1926, -4000, 4000;
        // for every move that raised alpha before
        RED_RAISED = 469, -1000, 4000;
        // the table move is a capture
        RED_TABLE_NOISY = 16, -1000, 4000;
        // for 100 units of correction
        RED_DOUBT = 169, -1000, 4000;
        // several children failed high already
        RED_CUTOFFS = 90, -1000, 4000;
        // the table knows the node from a search at least as deep
        RED_KNOWN = 11, -2000, 2000;
        // no move is expected to reach beta
        RED_ALL = 100, -2000, 4000;
        // a move is expected to reach beta, but the table knows none
        RED_BLIND = -68, -2000, 5000;
        // for 100 units between the table move and all others
        RED_SINGULAR = 37, -500, 2000;
        // for every ply the move before was reduced
        RED_PARENT = 59, -500, 1000;
        // the table move usually is the best one
        RED_TRUST = -44, -2000, 2000;
        // less with a wide window
        RED_WINDOW = 114, -1000, 4000;
        // the first move is reduced, too, if there is more than this against it;
        // off at the maximum
        RED_FIRST = 5504, 0, 8000;
        // once expected to matter, but the table says no move is good enough
        RED_LINE_LOW = -159, -1000, 4000;
        // the same if the table promises more than alpha, or knows it that deep
        RED_LINE_HIGH = 600, -1000, 4000;
        RED_LINE_DEEP = 0, -1000, 4000;
        // quiet moves that lose material
        RED_LOSES = 0, 0, 4000;
        // how much of what rounding took off is made up for in the next node
        RED_CARRY = 526, 0, 1024;
        // by how late the moves on the way here came
        RED_LATE = 0, -200, 400;
        RED_SCALE = 87, 0, 600;
        // One move was expected to reach beta. After the first one didn't, a
        // short look at the others has to do; more so if the table knew none.
        RED_HURRY = 272, -2000, 8000;
        RED_HURRY_BLIND = 47, -2000, 5000;
        // plies that a promising late move may go beyond the full depth
        RED_LONGER = 0, 0, 2;
        // a reduced search that beats the best score by more is repeated a ply
        // deeper, by less a ply shallower
        AGAIN_DEEPER = 92, 0, 2000;
        AGAIN_FAR = 5000, 0, 5000;
        AGAIN_SHALLOWER = 14, 0, 200;
        // after a reduction of so many plies a node is searched deeper if the
        // evaluation gained this much for the opponent, shallower if it lost
        HIND_PLIES = 3, 1, 8;
        HIND_DEEPER = 880, 0, 2000;
        HIND_SHALLOWER = 794, 0, 2000;

        // pruning of single moves by the depth left after the reduction
        SKIP_BASE = 4, 0, 30;
        SKIP_SLOPE = 101, 10, 500;
        // percent fewer moves for a side that isn't getting better
        SKIP_TREND = 3, 0, 90;
        // nothing is pruned in check
        EVADE_ALL = 1, 0, 1;
        // a quiet first move out of check gets one more ply
        EVADE_LONGER = 0, 0, 1;
        FUT_DEPTH = 9, 0, 20;
        FUT_BASE = 3, 0, 1000;
        FUT_SLOPE = 80, 10, 600;
        FUT_DOUBT = 0, -200, 300;
        // less hope for every move before, and if the table says it's no use
        FUT_COUNT = 8, 0, 100;
        FUT_KNOWN = 0, -200, 600;
        // for odds e times as high
        FUT_ODDS = 15, -100, 800;
        HIST_DEPTH = 4, 0, 12;
        HIST_BASE = 2858, -4000, 10000;
        HIST_PRUNE = 3162, 0, 10000;
        SEE_QUIET = 47, 0, 200;
        SEE_NOISY = 109, 0, 400;
        SEE_ODDS = 16, -100, 200;
        FUTC_BASE = 393, 0, 1500;
        FUTC_SLOPE = 215, 0, 800;

        QS_MARGIN = 261, 0, 1000;
        QS_SEE = -48, -300, 300;
        // quiet checks at the first ply of the quiescence search
        QS_CHECKS = 0, 0, 1;
        // captures tried before only those of the piece that just moved are left;
        // off at the maximum
        QS_MANY = 5, 1, 100;
        // share of what is missing to alpha that a capture has to win, in percent
        QS_NEED = 22, 0, 150;
        // how much of the part above beta is kept, in percent
        QS_BLEND = 100, 0, 100;

        // what is known about quiet moves before anything is learned: odds
        // against a move, less if a cheaper piece attacks the piece, more if it
        // goes where one attacks, less if it gives check
        ODDS_AGAINST = 2745, 0, 10000;
        ODDS_ESCAPE = 1269, 0, 8000;
        ODDS_HANGING = 7254, 0, 16000;
        ODDS_CHECK = 1466, 0, 8000;
        // for a pawn that the move wins in the evaluation on average, after it
        // got the tempo back
        ODDS_GAIN = 1438, -2000, 12000;
        ODDS_TEMPO = 25, -100, 200;
        // log-odds from which on a capture comes before all quiet moves, and
        // what winning material adds to them
        CAPTURE_FIRST = -16000, -16000, 4000;
        CAPTURE_WINS = 1000, 0, 8000;
        // how much a capture may lose and still come early: percent of the
        // victim, and hundredths of a pawn by its odds
        FIRST_LOSS = 0, 0, 100;
        FIRST_ODDS = 0, 0, 200;
        // learning rates of the move statistics
        LEARN_BASE = 224, 0, 1000;
        LEARN_DEPTH = 160, 0, 500;
        LEARN_MAX = 1101, 10, 4000;
        // also from quiet moves that failed before a capture was best, and from
        // moves that no reply was good enough against
        LEARN_ALL = 1, 0, 1;
        // how far every table learns for itself, and how steep it takes itself
        LEARN_ALONE = 0, 0, 1024;
        LEARN_SPREAD = 1024, 100, 8000;
        LEARN_REPLY = 1, 0, 1;
        LEARN_REFUTED = 0, 0, 2048;
        // a ply more weight for results this far above beta
        LEARN_CLEAR = 785, 0, 2000;
        // percent less for every move tried before
        LEARN_DECAY = 0, 0, 60;
        // plies more weight if the evaluation didn't see the good move coming
        LEARN_SURPRISE = 2, 0, 2;
        // weight of what the repeated search of a reduced move shows, in 1/1024
        LEARN_NOW = 33, 0, 2048;

        // How fast statistics settle: a step after n cases is divided by
        // 1 + n * LEARN_SETTLE / 1024, counting LEARN_SEEN cases at most.
        LEARN_SETTLE = 24, 0, 2048;
        LEARN_SEEN = 40, 1, 255;
        // Share of the usual step for statistics about both squares together with
        // the moves 4 and 6 plies back, the pawn structure, and the first plies
        // of this search, in 1/1024. Without it they are left out.
        LEARN_FAR = 157, 0, 2048;
        LEARN_STRUCTURE = 229, 0, 2048;
        LEARN_NEAR = 152, 0, 4096;

        // The evaluation counts less where the halves of the network disagree,
        // more with many pieces left, and the side that did well before gets a
        EVAL_MASS = 41, -300, 600;
        MOOD = 3, 0, 300;

        // corrections of the static evaluation
        CORR_RATE = 7, 0, 128;
        CORR_MAX = 145, 0, 512;
        CORR_CLIP = 350, 20, 1000;
        CORR_WEIGHT = 51, 0, 100;
        // also by the last two moves (1), the last and the one four plies ago
        // (2), the minor pieces (4)
        CORR_MORE = 0, 0, 7;
        FIFTY = 347, 110, 2000;

        // whether threads learn together
        SHARE_MOVES = 0, 0, 1;
        SHARE_CORR = 1, 0, 1;
        // whether helpers leave out depths that half of the threads have begun
        SPREAD = 1, 0, 1;

        S_CYCLE = 1, 0, 1;
    }
}
