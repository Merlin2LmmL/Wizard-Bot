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
    HIST_BONUS_MUL = 170, 60, 400;
    HIST_BONUS_SUB = 90, 0, 300;
    HIST_BONUS_MAX = 1700, 600, 3000;
    RFP_MARGIN = 80, 30, 160;
    RAZOR_MARGIN = 250, 100, 500;
    NMP_BASE = 4, 2, 6;
    NMP_DEPTH_DIV = 3, 2, 5;
    NMP_EVAL_DIV = 200, 100, 400;
    NMP_MARGIN_MUL = 20, 5, 40;
    NMP_MARGIN_BASE = 150, 50, 300;
    LMP_BASE = 3, 1, 6;
    FUT_BASE = 120, 40, 250;
    FUT_MUL = 90, 30, 180;
    HIST_PRUNE = 3500, 1000, 8000;
    SEE_QUIET = 35, 10, 80;
    SEE_CAPTURE = 90, 40, 160;
    SING_MARGIN = 20, 10, 40;
    SING_DOUBLE = 25, 5, 80;
    LMR_BASE = 80, 20, 150;
    LMR_DIV = 240, 150, 400;
    LMR_HIST_DIV = 8192, 3000, 16000;
    ASP_DELTA = 18, 6, 40;
    QS_FUT = 150, 50, 300;
    CONT1_W = 16, 0, 48;
    CONT2_W = 16, 0, 48;
    CONT4_W = 16, 0, 48;
    PAWN_HIST_W = 16, 0, 48;
    TT_CAPTURE_R = 1, 0, 2;
    EVALHIST_MUL = 0, 0, 30;
    EVALHIST_MAX = 500, 100, 1500;
    DEEPER_ON = 0, 0, 1;
    PROBCUT_ON = 1, 0, 1;
    PROBCUT_MARGIN = 200, 100, 350;
    DEEPER_BASE = 42, 10, 120;
    CORR_PAWN_DIV = 16, 8, 48;
    CORR_PIECE_DIV = 24, 8, 64;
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
