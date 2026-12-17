//! Search constants that can be changed at runtime with `setoption`, so
//! they can be tuned by playing games instead of guessing.

use std::sync::atomic::{AtomicI32, Ordering};

pub struct Param(AtomicI32);

impl Param {
    #[inline(always)]
    pub fn get(&self) -> i32 {
        self.0.load(Ordering::Relaxed)
    }
}

macro_rules! params {
    ($($name:ident = $default:expr, $min:expr, $max:expr;)*) => {
        $(pub static $name: Param = Param(AtomicI32::new($default));)*

        /// name, parameter, default, min, max
        pub static ALL: &[(&str, &Param, i32, i32, i32)] = &[$((stringify!($name), &$name, $default, $min, $max),)*];
    };
}

params! {
    CUT_FIX = 1, 0, 1;
    S_IIR = 0, 0, 1;
    S_CHECK_DEPTH = 0, 0, 20;
    S_NEG2 = 0, 0, 1;
    S_STATS = 0, 0, 1;
    S_PRIOR_ALL = 0, 0, 1;
    S_LMR = 0, 0, 1;
    S_CAPSEE = 0, 0, 1;
    S_PROBCUT_DEPTH = 5, 3, 6;
    S_EVASIONS = 0, 0, 1;
    S_QSCHECKS = 0, 0, 1;
    S_CUT_R = 0, 0, 1024;
    S_RFP_DEPTH = 8, 4, 20;
    S_LMR_MIN = 3, 2, 4;
    S_SAVE_EVAL = 0, 0, 1;
    S_CYCLE = 0, 0, 1;
    CHECK_EXT = 0, 0, 1;
    FH_BLEND = 0, 0, 1;
    ALPHA_RED = 1, 0, 2;
    TM_MOVES = 20, 8, 50;
    TM_SOFT = 120, 25, 160;
    TM_HARD = 300, 150, 600;
    TM_INC = 75, 25, 100;
    HIST_BONUS_MUL = 191, 60, 400;
    HIST_BONUS_SUB = 72, 0, 300;
    HIST_BONUS_MAX = 1683, 600, 3000;
    RFP_MARGIN = 80, 30, 160;
    RAZOR_MARGIN = 227, 100, 500;
    NMP_BASE = 5, 2, 6;
    NMP_DEPTH_DIV = 3, 2, 5;
    NMP_EVAL_DIV = 211, 100, 400;
    NMP_MARGIN_MUL = 21, 5, 40;
    NMP_MARGIN_BASE = 128, 50, 300;
    LMP_BASE = 5, 1, 6;
    FUT_BASE = 113, 40, 250;
    FUT_MUL = 87, 30, 180;
    HIST_PRUNE = 3647, 1000, 8000;
    SEE_QUIET = 33, 10, 80;
    SEE_CAPTURE = 100, 40, 160;
    SING_MARGIN = 22, 1, 40;
    SING_DOUBLE = 25, 5, 80;
    LMR_BASE = 76, 20, 150;
    LMR_DIV = 249, 150, 400;
    LMR_HIST_DIV = 8034, 3000, 16000;
    ASP_DELTA = 16, 6, 40;
    QS_FUT = 145, 50, 300;
    CONT1_W = 15, 0, 48;
    CONT2_W = 17, 0, 48;
    CONT4_W = 16, 0, 48;
    PAWN_HIST_W = 14, 0, 48;
    TT_CAPTURE_R = 0, 0, 2;
    EVALHIST_MUL = 0, 0, 30;
    EVALHIST_MAX = 520, 100, 1500;
    DEEPER_ON = 1, 0, 1;
    PROBCUT_ON = 1, 0, 1;
    PROBCUT_MARGIN = 197, 100, 350;
    DEEPER_BASE = 46, 10, 120;
    CORR_PAWN_DIV = 19, 8, 48;
    CORR_PIECE_DIV = 23, 8, 64;
    X_LMR = 1, 0, 1;
    X_HIND = 1, 0, 1;
    X_SING = 1, 0, 1;
    X_BNFP = 1, 0, 1;
    X_NMPV = 1, 0, 1;
    X_PRIOR = 1, 0, 1;
    X_LDSE = 1, 0, 1;
    LMR_TT_LE_ALPHA = 106, 0, 400;
    LMR_TT_SHALLOW = 85, 0, 300;
    LMR_CUTOFFS = 316, 0, 600;
    LMR_IMPR = 77, 0, 300;
    LMR_CORR = 3, 0, 12;
    LMR_PARENT = 33, 0, 200;
    HIND_UP = 1, 1, 4;
    HIND_DOWN = 64, 0, 200;
    SING_TRIPLE = 78, 30, 200;
    SING_NEG_TT = 1, 0, 3;
    SING_NEG_CUT = 1, 0, 3;
    SING_MC_W = 7, 5, 10;
    SING_MIN_DEPTH = 7, 4, 9;
    LDSE_DEPTH = 8, 3, 9;
    LDSE_MARGIN = 27, 0, 100;
    BNFP_BASE = 31, 0, 150;
    BNFP_MUL = 90, 30, 200;
    NMPV_DEPTH = 12, 8, 24;
    PRIOR_W = 22, 0, 60;
    PRIOR_DELTA = 48, 0, 200;
    ORD_THREAT = 16, 0, 48;
    ORD_CHECK = 0, 0, 24000;
    CAP_ORD_W = 0, 0, 64;
    TTPV_LMR = 256, 0, 768;
    TTPV_RFP = 1, 0, 1;
    QS_LMP = 0, 0, 8;
    QS_CAPFUT = 0, 0, 1;
    CORR_CONT_DIV = 32, 0, 96;
    NMP_CUT = 0, 0, 1;
    ASP_FH_RED = 0, 0, 4;
    PROBCUT_SORT = 0, 0, 1;
    PV_HIST = 8, 0, 32;
    TT_HIST = 8, 0, 32;
    EVAL_MAT = 19, 0, 40;
    OPTIMISM = 0, 0, 200;
    THREAT_HIST = 1, 0, 1;
    QS_BLEND = 0, 0, 16;
    DRAW_JITTER = 1, 0, 1;
    CORR_PRUNE = 20, 0, 64;
    IMPR_PLY4 = 0, 0, 1;
    TM_RAMP = 50, 0, 90;
    TM_MOVES0 = 32, 10, 60;
    TM_LAT = 150, 0, 500;
    TM_OPP = 40, 0, 100;
    TM_EVEN = 40, 0, 100;
    TM_TREND = 20, 0, 60;
    TM_NODE_BASE = 150, 100, 400;
    TM_NODE_MUL = 100, 50, 300;
    TM_NODE_MIN = 60, 30, 100;
    TM_NODE_MAX = 140, 100, 300;
    TT_CUT_DEPTH = 0, 0, 1;
    TT_CUT_NODE = 0, 0, 10;
    RFP_WORSEN = 0, 0, 80;
    IMPR_BETA = 0, 0, 1;
    NMP_FAIL_RED = 0, 0, 150;
    NMP_TT_CAP = 0, 0, 1;
    PROBCUT_IMPR = 0, 0, 150;
    SMALL_PROBCUT = 0, 0, 800;
    FUT_HIST = 0, 0, 128;
    FUT_BEST = 0, 0, 1;
    CAP_FUT = 0, 0, 400;
    CAP_FUT_MUL = 160, 50, 300;
    SEE_CAP_HIST = 0, 0, 128;
    SING_TTPV = 0, 0, 20;
    LMR_CUT_NOTT = 0, 0, 768;
    LMR_ALPHA_EVAL = 0, 0, 32;
    LMR_ALL = 0, 0, 512;
    POST_LMR_HIST = 0, 0, 2000;
    QS_HIST = 0, 0, 400;
    LOW_PLY_W = 0, 0, 48;
    TM_BMC = 0, 0, 150;
}

/// Sets the parameter called `name` (any letter case); false if there is none.
pub fn set(name: &str, value: i32) -> bool {
    match ALL.iter().find(|p| p.0.eq_ignore_ascii_case(name)) {
        Some(&(_, param, _, min, max)) => {
            param.0.store(value.clamp(min, max), Ordering::Relaxed);
            true
        }
        None => false,
    }
}
