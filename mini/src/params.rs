//! Search constants. On the PC they can be changed with `setoption` for tuning,
//! on the controller they are plain constants.

macro_rules! params {
    ($($name:ident = $value:expr;)*) => {
        $(
            #[cfg(target_os = "none")]
            pub const $name: Param = Param($value);
            #[cfg(not(target_os = "none"))]
            pub static $name: Param = Param(core::sync::atomic::AtomicI32::new($value));
        )*

        #[cfg(not(target_os = "none"))]
        pub static ALL: &[(&str, &Param)] = &[$((stringify!($name), &$name),)*];
    };
}

#[cfg(target_os = "none")]
pub struct Param(i32);

#[cfg(target_os = "none")]
impl Param {
    #[inline(always)]
    pub const fn get(&self) -> i32 {
        self.0
    }
}

#[cfg(not(target_os = "none"))]
pub struct Param(core::sync::atomic::AtomicI32);

#[cfg(not(target_os = "none"))]
impl Param {
    #[inline(always)]
    pub fn get(&self) -> i32 {
        self.0.load(core::sync::atomic::Ordering::Relaxed)
    }
    pub fn set(&self, value: i32) {
        self.0.store(value, core::sync::atomic::Ordering::Relaxed);
    }
}

params! {
    ASP = 30;
    IIR_DEPTH = 4;
    RFP_DEPTH = 6;
    RFP_MUL = 80;
    RFP_IMPR = 60;
    RAZOR = 220;
    NMP_BASE = 3;
    NMP_DIV = 3;
    NMP_EVAL = 200;
    LMP_BASE = 4;
    LMP_DEPTH = 6;
    FUT_BASE = 100;
    FUT_MUL = 90;
    LMR_BASE = 60;
    LMR_DIV = 230;
    LMR_HIST = 6000;
    HIST_MUL = 150;
    HIST_MAX = 1500;
    QS_MARGIN = 200;
    QS_CHECKS = 4;
    BAD_CAP = 1;
}
