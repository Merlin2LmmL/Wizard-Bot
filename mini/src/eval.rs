//! Either a small distilled net (feature `nnue`, file given by WBM_NET) or
//! tapered piece-square tables. Both are updated piece by piece.

#[cfg(not(feature = "nnue"))]
mod imp {
    use crate::pst;

    const PHASE: [i32; 7] = [0, 0, 1, 1, 2, 4, 0];

    #[derive(Clone)]
    pub struct Eval {
        mg: i32,
        eg: i32,
        phase: i32,
    }

    impl Eval {
        pub fn new() -> Eval {
            Eval { mg: 0, eg: 0, phase: 0 }
        }

        #[inline]
        fn update(&mut self, color: u8, kind: u8, sq: u8, sign: i32) {
            let (sq, side) = if color == 0 { (sq, sign) } else { (sq ^ 56, -sign) };
            let (k, sq) = (kind as usize - 1, sq as usize);
            self.mg += side * pst::MG[k][sq] as i32;
            self.eg += side * pst::EG[k][sq] as i32;
            self.phase += sign * PHASE[kind as usize];
        }

        pub fn add(&mut self, color: u8, kind: u8, sq: u8) {
            self.update(color, kind, sq, 1);
        }

        pub fn remove(&mut self, color: u8, kind: u8, sq: u8) {
            self.update(color, kind, sq, -1);
        }

        /// Centipawns for the side to move.
        pub fn value(&self, side: u8) -> i32 {
            let phase = self.phase.min(24);
            let v = (self.mg * phase + self.eg * (24 - phase)) / 24;
            if side == 0 {
                v
            } else {
                -v
            }
        }
    }
}

#[cfg(feature = "nnue")]
mod imp {
    // 768 x H i8 weights, H i16 biases, 2H i16 output weights, i32 bias
    static NET: &[u8] = include_bytes!(env!("WBM_NET"));
    pub const HIDDEN: usize = (NET.len() - 4) / 774;
    const BIASES: usize = 768 * HIDDEN;
    const OUTPUT: usize = BIASES + 2 * HIDDEN;

    #[inline]
    fn word(at: usize) -> i16 {
        i16::from_le_bytes([NET[at], NET[at + 1]])
    }

    #[derive(Clone)]
    pub struct Eval {
        acc: [[i16; HIDDEN]; 2],
    }

    impl Eval {
        pub fn new() -> Eval {
            let mut acc = [[0; HIDDEN]; 2];
            for i in 0..HIDDEN {
                acc[0][i] = word(BIASES + 2 * i);
                acc[1][i] = acc[0][i];
            }
            Eval { acc }
        }

        #[inline]
        fn update(&mut self, color: u8, kind: u8, sq: u8, sign: i16) {
            let kind = kind as usize - 1;
            let views = [
                (color as usize * 6 + kind) * 64 + sq as usize,
                ((color ^ 1) as usize * 6 + kind) * 64 + (sq ^ 56) as usize,
            ];
            for (acc, feature) in self.acc.iter_mut().zip(views) {
                let row = &NET[feature * HIDDEN..(feature + 1) * HIDDEN];
                for (a, &w) in acc.iter_mut().zip(row) {
                    *a += sign * w as i8 as i16;
                }
            }
        }

        pub fn add(&mut self, color: u8, kind: u8, sq: u8) {
            self.update(color, kind, sq, 1);
        }

        pub fn remove(&mut self, color: u8, kind: u8, sq: u8) {
            self.update(color, kind, sq, -1);
        }

        /// Centipawns for the side to move.
        pub fn value(&self, side: u8) -> i32 {
            let mut sum = 0i32;
            for view in 0..2 {
                let acc = &self.acc[side as usize ^ view];
                for i in 0..HIDDEN {
                    let v = (acc[i] as i32).clamp(0, 127);
                    sum += v * word(OUTPUT + 2 * (view * HIDDEN + i)) as i32 * v;
                }
            }
            let bias = OUTPUT + 4 * HIDDEN;
            let bias = i32::from_le_bytes([NET[bias], NET[bias + 1], NET[bias + 2], NET[bias + 3]]);
            sum / 127 * 400 / (127 * 64) + bias
        }
    }
}

pub use imp::*;
