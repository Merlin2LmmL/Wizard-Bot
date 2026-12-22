//! Search constants that can be changed at runtime with `setoption`, so
//! they can be tuned by playing games instead of guessing.

#[cfg(not(feature = "fixed-params"))]
mod kind {
    use std::sync::atomic::{AtomicI32, Ordering};

    pub struct Param(AtomicI32);

    impl Param {
        pub const fn new(value: i32) -> Self {
            Param(AtomicI32::new(value))
        }
        #[inline(always)]
        pub fn get(&self) -> i32 {
            self.0.load(Ordering::Relaxed)
        }
        pub fn set(&self, value: i32) {
            self.0.store(value, Ordering::Relaxed);
        }
    }

    macro_rules! params {
        ($($name:ident = $default:expr, $min:expr, $max:expr;)*) => {
            $(pub static $name: Param = Param::new($default);)*

            /// name, parameter, default, min, max
            pub static ALL: &[(&str, &Param, i32, i32, i32)] = &[$((stringify!($name), &$name, $default, $min, $max),)*];
        };
    }
    pub(super) use params;
}

/// For playing: every parameter is a constant the compiler can fold, and
/// switches that are off cost nothing.
#[cfg(feature = "fixed-params")]
mod kind {
    pub struct Param(i32);

    impl Param {
        pub const fn new(value: i32) -> Self {
            Param(value)
        }
        #[inline(always)]
        pub const fn get(&self) -> i32 {
            self.0
        }
        pub fn set(&self, _: i32) {}
    }

    macro_rules! params {
        ($($name:ident = $default:expr, $min:expr, $max:expr;)*) => {
            $(#[allow(dead_code)] pub const $name: Param = Param::new($default);)*

            pub static ALL: &[(&str, &Param, i32, i32, i32)] = &[];
        };
    }
    pub(super) use params;
}

use kind::params;
pub use kind::Param;

params! {
    LATERAL = 0, -200, 200;
    CHAIN = 0, -200, 200;
    QS_SEE_HIST = 0, 0, 32;
    ASP_STABLE = 0, 0, 80;
    EVALDIFF_NEW = 0, 0, 1;
    CONT_DIM = 0, 0, 2;
    LMP_HIST = 4000, 0, 20000;
    SING_PV = 60, 0, 300;
    CUT_EXT = 0, 0, 1;
    FIRST_RED = 0, 0, 1200;
    BONUS_N = 0, 0, 64;
    MALUS_DECAY = 0, 0, 64;
    PRIOR_CAPT = 0, 0, 3000;
    CHECK_CONT = 0, 0, 1;
    ASP_KEEP = 0, 0, 1;
    ASP_AVG = 0, 0, 1;
    TIE = 0, 0, 1;
    SHUFFLE = 0, 0, 1;
    QS_SEEALPHA = 0, 0, 1;
    CAP_LMR = 0, 0, 400;
    LMR_WINDOW = 0, 0, 600;
    TTPV_MORE = 0, 0, 600;
    Q_BONUS_MUL = 0, 0, 1000;
    Q_BONUS_MAX = 2000, 200, 6000;
    RATE_MAIN = 16, 2, 80;
    RATE_C1 = 16, 2, 80;
    RATE_C2 = 16, 2, 80;
    RATE_C4 = 16, 2, 80;
    RATE_C3 = 16, 2, 80;
    RATE_C6 = 16, 2, 80;
    RATE_PAWN = 16, 2, 80;
    PRIOR_MAL = 100, 0, 300;
    ORD_ESCAPE = 0, 0, 80;
    ORD_INTO = 0, 0, 80;
    KILLER_ADD = 9800, 0, 40000;
    COUNTER_ADD = 9800, 0, 40000;
    MAIN_W = 16, 0, 64;
    THEIR_HANG = 80, 0, 300;
    ORD_SEE = 0, 0, 40000;
    FUT_FLAT = 1, 0, 1;
    FUTF_BASE = 130, 0, 300;
    FUTF_MUL = 12, 0, 80;
    LMP_EVAL = 0, 0, 400;
    RFP_FLAT = 0, 0, 1;
    RFPF_BASE = 60, 0, 200;
    RFPF_MUL = 12, 0, 60;
    RFPF_IMPR = 25, 0, 100;
    RFPF_THREAT = 15, 0, 100;
    RFPF_ALL = 25, 0, 100;
    LM = 0, 0, 1;
    LM_MIX = 256, 0, 256;
    LM_SLOPE = 150, 0, 500;
    LM_OFFSET = 0, -400, 600;
    LM_DEEP = 20, 0, 60;
    LM_PV = 150, 0, 600;
    LM_TTPV = 60, 0, 600;
    LM_CUT = 0, -300, 600;
    UNC_W = 0, 0, 64;
    LMR_FEW = 0, 0, 40;
    THREAT_RFP = 0, 0, 200;
    THREAT_NMP = 0, 0, 200;
    SEE_PIN = 0, 0, 1;
    QS_SEE = 0, 0, 200;
    HIST_KEEP = 100, 32, 128;
    LMR_CHECK = 1, 0, 1;
    LMR_FINE = 1, 0, 1;
    LMR_FINE_OFF = 0, -256, 256;
    RE_SKIP = 1, 0, 1;
    TT_FIRST = 1, 0, 1;
    QS_CONT = 0, 0, 1;
    PRIOR_CONT = 0, 0, 32;
    PRIOR_MALUS = 0, 0, 32;
    MALUS = 140, 20, 250;
    MALUS_CAP = 100, 20, 250;
    CONT3_W = 0, 0, 48;
    CONT6_W = 0, 0, 48;
    TT_BLEND = 0, 0, 1;
    CORR_MINOR_DIV = 0, 0, 96;
    CORR_CONT4_DIV = 0, 0, 96;
    BEST_TT = 0, 0, 1000;
    CUT_FIX = 1, 0, 2;
    S_IIR = 0, 0, 2;
    S_CHECK_DEPTH = 0, 0, 20;
    S_NEG2 = 1, 0, 1;
    S_STATS = 1, 0, 1;
    S_PRIOR_ALL = 1, 0, 1;
    S_LMR = 0, 0, 1;
    S_CAPSEE = 0, 0, 1;
    S_PROBCUT_DEPTH = 3, 3, 6;
    S_EVASIONS = 0, 0, 2;
    S_QSCHECKS = 0, 0, 1;
    S_CUT_R = 491, 0, 1024;
    S_RFP_DEPTH = 13, 4, 20;
    S_LMR_MIN = 3, 2, 4;
    S_SAVE_EVAL = 1, 0, 1;
    S_CYCLE = 0, 0, 1;
    S19_QSCYCLE = 0, 0, 1;
    S19_TTVERIFY = 0, 0, 1;
    S19_TTPEN = 0, 0, 1;
    S19_TTPRIOR = 0, 0, 4000;
    S19_CHECKEVAL = 0, 0, 1;
    HIND_MIN = 1, 1, 4;
    S19_RAZOR = 0, 0, 1;
    S19_RFP = 0, 0, 1;
    S19_NMP = 0, 0, 1;
    S19_PROBCUT = 0, 0, 1;
    S19_EVALDIFF = 10, 0, 64;
    S19_FUT = 0, 0, 1;
    S19_LMREXT = 0, 0, 2;
    S19_SINGDEEP = 0, 0, 1;
    S19_PVTT = 0, 0, 1;
    CHECK_EXT = 0, 0, 1;
    FH_BLEND = 0, 0, 1;
    ALPHA_RED = 1, 0, 3;
    TM_MOVES = 20, 8, 50;
    TM_SOFT = 120, 25, 160;
    TM_HARD = 300, 150, 600;
    TM_INC = 75, 25, 100;
    HIST_BONUS_MUL = 157, 60, 400;
    HIST_BONUS_SUB = 62, 0, 300;
    HIST_BONUS_MAX = 2021, 600, 3000;
    RFP_MARGIN = 85, 30, 160;
    RAZOR_MARGIN = 232, 100, 500;
    NMP_BASE = 5, 2, 6;
    NMP_DEPTH_DIV = 3, 2, 5;
    NMP_EVAL_DIV = 200, 100, 400;
    NMP_MARGIN_MUL = 25, 5, 40;
    NMP_MARGIN_BASE = 115, 50, 300;
    LMP_BASE = 4, 1, 6;
    FUT_BASE = 123, 40, 250;
    FUT_MUL = 99, 30, 180;
    HIST_PRUNE = 4398, 1000, 20000;
    SEE_QUIET = 26, 10, 80;
    SEE_CAPTURE = 89, 40, 160;
    SING_MARGIN = 10, 1, 40;
    SING_DOUBLE = 18, -60, 80;
    LMR_BASE = 84, 20, 150;
    LMR_DIV = 273, 150, 400;
    LMR_HIST_DIV = 10517, 3000, 40000;
    ASP_DELTA = 12, 6, 40;
    QS_FUT = 144, 50, 300;
    CONT1_W = 18, 0, 48;
    CONT2_W = 11, 0, 48;
    CONT4_W = 6, 0, 48;
    PAWN_HIST_W = 14, 0, 48;
    TT_CAPTURE_R = 0, 0, 2;
    EVALHIST_MUL = 8, 0, 30;
    EVALHIST_MAX = 432, 100, 1500;
    DEEPER_ON = 1, 0, 1;
    PROBCUT_ON = 1, 0, 1;
    PROBCUT_MARGIN = 190, 100, 350;
    DEEPER_BASE = 38, 10, 120;
    CORR_PAWN_DIV = 20, 2, 48;
    CORR_PIECE_DIV = 21, 2, 64;
    X_LMR = 1, 0, 1;
    X_HIND = 1, 0, 1;
    X_SING = 1, 0, 1;
    X_BNFP = 1, 0, 1;
    X_NMPV = 1, 0, 1;
    X_PRIOR = 1, 0, 1;
    X_LDSE = 1, 0, 1;
    LMR_TT_LE_ALPHA = 130, 0, 400;
    LMR_TT_SHALLOW = 41, 0, 300;
    LMR_CUTOFFS = 350, 0, 600;
    LMR_IMPR = 104, 0, 300;
    LMR_CORR = 6, 0, 12;
    LMR_PARENT = 86, 0, 200;
    HIND_UP = 1, 1, 4;
    HIND_DOWN = 16, 0, 200;
    SING_TRIPLE = 90, -60, 200;
    SING_NEG_TT = 3, 0, 3;
    SING_NEG_CUT = 3, 0, 3;
    SING_MC_W = 8, 5, 10;
    SING_MIN_DEPTH = 6, 4, 9;
    LDSE_DEPTH = 8, 3, 9;
    LDSE_MARGIN = 28, 0, 100;
    BNFP_BASE = 21, 0, 150;
    BNFP_MUL = 91, 30, 200;
    NMPV_DEPTH = 13, 8, 24;
    PRIOR_W = 35, 0, 200;
    PRIOR_DELTA = 60, 0, 200;
    ORD_THREAT = 13, 0, 48;
    ORD_CHECK = 11412, 0, 24000;
    CAP_ORD_W = 10, 0, 64;
    TTPV_LMR = 175, 0, 768;
    TTPV_RFP = 1, 0, 1;
    QS_LMP = 2, 0, 8;
    QS_CAPFUT = 1, 0, 1;
    CORR_CONT_DIV = 27, 0, 96;
    NMP_CUT = 0, 0, 1;
    ASP_FH_RED = 0, 0, 4;
    PROBCUT_SORT = 0, 0, 1;
    PV_HIST = 13, 0, 32;
    TT_HIST = 4, 0, 32;
    EVAL_MAT = 19, 0, 40;
    OPTIMISM = 17, 0, 200;
    THREAT_HIST = 1, 0, 1;
    QS_BLEND = 0, 0, 16;
    DRAW_JITTER = 1, 0, 1;
    CORR_PRUNE = 23, 0, 64;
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
    TT_CUT_DEPTH = 1, 0, 1;
    TT_CUT_NODE = 1, 0, 10;
    RFP_WORSEN = 4, 0, 80;
    IMPR_BETA = 1, 0, 1;
    NMP_FAIL_RED = 0, 0, 150;
    NMP_TT_CAP = 0, 0, 1;
    PROBCUT_IMPR = 13, 0, 150;
    SMALL_PROBCUT = 72, 0, 800;
    FUT_HIST = 0, 0, 128;
    FUT_BEST = 0, 0, 1;
    CAP_FUT = 33, 0, 400;
    CAP_FUT_MUL = 172, 50, 300;
    SEE_CAP_HIST = 25, 0, 128;
    SING_TTPV = 0, 0, 20;
    LMR_CUT_NOTT = 13, 0, 768;
    LMR_ALPHA_EVAL = 2, 0, 32;
    LMR_ALL = 74, 0, 512;
    POST_LMR_HIST = 369, 0, 2000;
    QS_HIST = 24, 0, 400;
    LOW_PLY_W = 10, 0, 48;
    TM_BMC = 0, 0, 150;
    TM_EFFORT = 0, 0, 1;
    TM_FIT = 0, 0, 1;
}

/// Sets the parameter called `name` (any letter case); false if there is none.
pub fn set(name: &str, value: i32) -> bool {
    match ALL.iter().find(|p| p.0.eq_ignore_ascii_case(name)) {
        Some(&(_, param, _, min, max)) => {
            param.set(value.clamp(min, max));
            true
        }
        None => false,
    }
}
