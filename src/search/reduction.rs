//! How likely a reduced move is to fail high if searched to full depth.
//!
//! The tables add up to the log-odds in 1/256. They were fitted to 1.2 million
//! reduced searches from self-play that were repeated without the reduction.

use crate::search::params::*;

const BASE: i32 = -1171;
/// Depth from 3
static DEPTH: [i32; 9] = [45, 92, 74, 30, -2, -36, -69, -62, -72];
static MC: [i32; 11] = [370, 260, 188, 123, 56, -31, -141, -176, -206, -216, -226];
const MC_EDGES: [i32; 10] = [3, 4, 5, 6, 8, 11, 15, 20, 27, 36];
/// Quiet history; the first entry is for captures
static QHIST: [i32; 14] = [46, -54, -119, -118, -129, -87, -50, -13, 36, 32, 34, 78, 115, 230];
const QHIST_EDGES: [i32; 12] = [-12000, -8000, -5000, -3000, -1500, 0, 1500, 3000, 5000, 8000, 12000, 18000];
/// Capture history; the first entry is for quiets
static CHIST: [i32; 7] = [-46, -122, -94, -97, 100, 105, 155];
const CHIST_EDGES: [i32; 5] = [-4000, -1500, 0, 1500, 4000];
static EVALALPHA: [i32; 15] = [-315, -523, -467, -378, -288, -168, -52, 38, 136, 184, 252, 319, 375, 436, 452];
const EVALALPHA_EDGES: [i32; 14] = [-400, -250, -160, -110, -75, -50, -30, -15, -5, 5, 15, 30, 60, 120];
static CORR: [i32; 6] = [51, 44, 32, -3, -28, -97];
const CORR_EDGES: [i32; 5] = [2, 6, 12, 20, 32];
static MCPARENT: [i32; 7] = [0, -77, -62, -35, 4, 76, 94];
const MCPARENT_EDGES: [i32; 6] = [1, 2, 3, 5, 9, 16];
/// All node, cut node, PV node
static NODE: [i32; 3] = [-55, 20, 36];
static TTPV: [i32; 2] = [39, -39];
static CHECK: [i32; 2] = [-68, 68];
static KILLER: [i32; 2] = [-61, 61];
/// From attacked * 2 + to attacked
static THR: [i32; 4] = [-87, -9, 37, 59];
static PIECE: [i32; 6] = [-39, 6, 39, 23, 50, -80];
static TTLOW: [i32; 2] = [68, -68];
static SEE: [i32; 2] = [-191, 191];
/// Average log-odds and average reduction (1/256 plies) by depth, from 3.
pub(super) static MEAN_ODDS: [i32; 9] = [-1071, -1187, -1319, -1449, -1534, -1600, -1647, -1641, -1658];
pub(super) static MEAN_REDUCTION: [i32; 9] = [256, 464, 636, 785, 884, 945, 949, 935, 921];

/// What the model looks at. Scores are in centipawns, zero while in check.
pub(super) struct Features {
    pub depth: i32,
    pub move_count: i32,
    pub is_quiet: bool,
    pub history: i32,
    pub eval_minus_alpha: i32,
    pub correction: i32,
    pub parent_move_count: i32,
    pub is_pv: bool,
    pub cut_node: bool,
    pub tt_pv: bool,
    pub checks: bool,
    pub killer: bool,
    pub from_attacked: bool,
    pub to_attacked: bool,
    pub piece: usize,
    pub tt_fails_low: bool,
    pub wins_exchange: bool,
}

#[inline]
fn bucket<const N: usize>(edges: &[i32; N], v: i32) -> usize {
    edges.iter().map(|&e| (v >= e) as usize).sum()
}

fn log_odds(f: &Features) -> i32 {
    let (quiet, capture) = if f.is_quiet { (1 + bucket(&QHIST_EDGES, f.history), 0) } else { (0, 1 + bucket(&CHIST_EDGES, f.history)) };
    BASE + DEPTH[(f.depth - 3).clamp(0, 8) as usize]
        + MC[bucket(&MC_EDGES, f.move_count)]
        + QHIST[quiet]
        + CHIST[capture]
        + EVALALPHA[bucket(&EVALALPHA_EDGES, f.eval_minus_alpha)]
        + CORR[bucket(&CORR_EDGES, f.correction)]
        + MCPARENT[bucket(&MCPARENT_EDGES, f.parent_move_count)]
        + NODE[if f.is_pv { 2 } else { f.cut_node as usize }]
        + TTPV[f.tt_pv as usize]
        + CHECK[f.checks as usize]
        + KILLER[f.killer as usize]
        + THR[f.from_attacked as usize * 2 + f.to_attacked as usize]
        + PIECE[f.piece]
        + TTLOW[f.tt_fails_low as usize]
        + SEE[f.wins_exchange as usize]
}

/// Reduction in 1/256 plies: the usual one for the depth, more for moves less
/// likely than average to fail high and less for the others.
pub(super) fn reduction(f: &Features) -> i32 {
    let d = (f.depth - 3).clamp(0, 8) as usize;
    let beyond = (f.depth - 11).max(0).min(40) * LM_DEEP.get();
    MEAN_REDUCTION[d] + beyond + LM_OFFSET.get() + (MEAN_ODDS[d] - log_odds(f)) * LM_SLOPE.get() / 256
        - f.is_pv as i32 * LM_PV.get()
        - f.tt_pv as i32 * LM_TTPV.get()
        + f.cut_node as i32 * LM_CUT.get()
}
