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
    ASP = 18;
    IIR_DEPTH = 4;
    RFP_DEPTH = 6;
    RFP_MUL = 85;
    RFP_IMPR = 47;
    RAZOR = 248;
    NMP_BASE = 3;
    NMP_DIV = 3;
    NMP_EVAL = 202;
    LMP_BASE = 3;
    LMP_DEPTH = 6;
    FUT_BASE = 87;
    FUT_MUL = 87;
    LMR_BASE = 64;
    LMR_DIV = 237;
    LMR_HIST = 5883;
    HIST_MUL = 143;
    HIST_MAX = 1536;
    QS_MARGIN = 207;
    QS_CHECKS = 3;
    BAD_CAP = 1;
}
