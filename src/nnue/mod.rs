//! The evaluation network, as tools/net trains and exports it.
//!
//! Seen from each side, every piece is one input: its kind, its square, and
//! whether that square is attacked and defended. Moves therefore change few
//! inputs (see `evaluator`), and the attacks are there for the search to use.
//! The sums over a side's inputs go through a few small layers, picked by the
//! number of pieces, which give the value, the chance of a draw and how far off
//! the value probably is. Networks can also have inputs about pairs of pieces, see
//! `inputs`: attacks, and pawns close to each other.

mod aligned;
mod attacks;
mod columns;
mod evaluator;
mod inputs;
mod layers;
mod reader;
mod simd;
mod squares;

use crate::position::{PieceType, Position};
use aligned::Aligned;
pub use attacks::Attacks;
use columns::HIDDEN;
pub use evaluator::Evaluator;
use inputs::{PAIR_INPUTS, THREAT_INPUTS};
use layers::{Layers, MAX_WIDTH, OUTPUTS};
use reader::Reader;
use simd::ROW_ORDER;
use std::sync::{Arc, OnceLock};

const MAGIC: &[u8] = b"WIZARD01";
/// With inputs about pairs of pieces.
const MAGIC_WITH_RELATIONS: &[u8] = b"WIZARD02";
/// The same with small numbers in one byte.
const MAGIC_PACKED: &[u8] = b"WIZARD03";
const STACKS: usize = 8;
/// Added to the number of zones where they go by material.
const MATERIAL_ZONES: usize = 100;
const KINDS: usize = 12;
/// 1.0 in the outputs.
pub const ONE: i32 = 127 * 64;
/// Shorts behind each row for the direct part, which are `STACKS` ints.
const TAIL: usize = 32;
const TAIL_BYTES: usize = 2 * TAIL;

/// What the network thinks of a position, for the side to move.
#[derive(Clone, Copy, Debug)]
pub struct Evaluation {
    /// 328 are worth a pawn.
    pub value: i32,
    /// Log-odds of a draw, times `ONE`.
    pub draw: i32,
    /// Grows with the error to expect in the value, see `expected_error`.
    pub doubt: i32,
    pub attacks: Attacks,
}

impl Evaluation {
    pub fn draw_chance(&self) -> f32 {
        1.0 / (1.0 + (-self.draw as f32 / ONE as f32).exp())
    }

    /// How far off the expected score (0 to 1) probably is.
    pub fn expected_error(&self) -> f32 {
        (self.doubt as f32 / ONE as f32).exp().ln_1p()
    }
}

pub struct Network {
    width: usize,
    /// Whether attacks by pawns are a state of their own.
    by_pawn: bool,
    states: usize,
    /// By the own king's square, after mirroring.
    zones: [u8; 64],
    /// The zones go by material instead: whether the other side has a queen, and
    /// how full the board is.
    by_material: bool,
    zone_count: usize,
    scale: i32,
    /// The sums of an empty board.
    start: Aligned<i16>,
    /// One row per input and one for nothing: `width` numbers, then the direct
    /// part. The numbers are bytes if all of them are small enough, otherwise
    /// shorts. Bytes count from -128 and are in `ROW_ORDER`.
    rows: Aligned<i8>,
    row_size: usize,
    bytes: bool,
    /// First input for a piece code with a state, see `Squares`.
    blocks: [u32; 128],
    /// Inputs about single pieces, those about two come behind them.
    pieces: usize,
    relations: bool,
    layers: Vec<Layers>,
}

/// How a side looks at the board: what its square numbers are changed by, and
/// where the inputs for the zone of its king start.
#[derive(Clone, Copy, PartialEq)]
struct View {
    side: u8,
    turn: u8,
    zone: u8,
}

fn king_zones(count: usize) -> Result<[u8; 64], String> {
    let mut zones = [0; 64];
    for (square, zone) in zones.iter_mut().enumerate() {
        let (rank, file) = (square / 8, square % 8);
        // 0 in the middle, 3 at the edge
        let file = if file >= 4 { file - 4 } else { 3 - file };
        *zone = match count {
            1 => 0,
            4 => match rank {
                0 => file / 2,
                1 | 2 => 2,
                _ => 3,
            },
            8 => match rank {
                0 => file,
                1 => 4 + file / 2,
                2 | 3 => 6,
                _ => 7,
            },
            32 => rank * 4 + file,
            _ => return Err(format!("no idea how to divide the board into {count} zones")),
        } as u8;
    }
    Ok(zones)
}

fn copy_shorts(to: &mut [i8], from: &[i16]) {
    for (to, n) in to.chunks_exact_mut(2).zip(from) {
        to.copy_from_slice(&n.to_ne_bytes().map(|b| b as i8));
    }
}

// Embedded so the engine doesn't depend on the working directory.
static BUILT_IN: &[u8] = include_bytes!("../../wizard-11.wiz");

impl Network {
    /// The network that comes with the engine.
    pub fn built_in() -> Arc<Network> {
        static NETWORK: OnceLock<Arc<Network>> = OnceLock::new();
        NETWORK.get_or_init(|| Arc::new(Network::load(BUILT_IN).expect("the built-in network can't be read"))).clone()
    }

    pub fn load(bytes: &[u8]) -> Result<Network, String> {
        let mut file = Reader::new(bytes);
        let packed = bytes.starts_with(MAGIC_PACKED);
        let extended = packed || bytes.starts_with(MAGIC_WITH_RELATIONS);
        file.expect(if packed { MAGIC_PACKED } else if extended { MAGIC_WITH_RELATIONS } else { MAGIC }, "this is not one of our networks")?;
        let mut size = || file.u32().map(|v| v as usize);
        let (states, zone_count, width, hidden, stacks) = (size()?, size()?, size()?, size()?, size()?);
        let scale = file.i32()?;
        if ![1, 4, 6].contains(&states) || hidden != HIDDEN || stacks != STACKS || width == 0 || width % 512 != 0 || width > MAX_WIDTH {
            return Err(format!("unsupported network: {states} states, width {width}, {hidden} hidden, {stacks} stacks"));
        }
        let by_material = zone_count > MATERIAL_ZONES;
        let zone_count = if by_material { zone_count - MATERIAL_ZONES } else { zone_count };
        if by_material && zone_count != 6 {
            return Err(format!("no idea how to divide the material into {zone_count} zones"));
        }
        let zones = if by_material { [0; 64] } else { king_zones(zone_count)? };
        let pieces = zone_count * states * KINDS * 64;
        let inputs = pieces + if extended { THREAT_INPUTS + PAIR_INPUTS } else { 0 };

        let stride = width + TAIL;
        let mut start = Aligned::zeroed(stride);
        let mut numbers = vec![0; (inputs + 1) * width];
        // ints as pairs of shorts
        let mut direct = vec![0; (inputs + 1) * 2 * STACKS];
        if packed {
            file.packed(&mut start[..width])?;
            file.packed(&mut numbers[..inputs * width])?;
            let mut ints = vec![0i32; inputs * STACKS];
            file.packed(&mut ints)?;
            for (pair, int) in direct.chunks_exact_mut(2).zip(ints) {
                pair.copy_from_slice(&[int as i16, (int >> 16) as i16]);
            }
        } else {
            file.shorts(&mut start[..width])?;
            file.shorts(&mut numbers[..inputs * width])?;
            file.shorts(&mut direct[..inputs * 2 * STACKS])?;
        }
        let bytes = numbers.iter().all(|&n| i8::try_from(n).is_ok());
        let numbers_size = if bytes { width } else { 2 * width };
        let row_size = numbers_size + TAIL_BYTES;
        let mut rows = Aligned::<i8>::zeroed((inputs + 1) * row_size);
        for (i, row) in rows.chunks_exact_mut(row_size).enumerate() {
            let (left, right) = row.split_at_mut(numbers_size);
            let numbers = &numbers[i * width..][..width];
            if bytes {
                for (left, numbers) in left.chunks_exact_mut(64).zip(numbers.chunks_exact(64)) {
                    for (i, to) in left.iter_mut().enumerate() {
                        *to = (numbers[8 * ROW_ORDER[i / 8] + i % 8] + 128) as i8;
                    }
                }
            } else {
                copy_shorts(left, numbers);
            }
            copy_shorts(right, &direct[i * 2 * STACKS..][..2 * STACKS]);
        }
        let layers = (0..STACKS).map(|_| Layers::read(&mut file, width)).collect::<Result<_, _>>()?;
        file.finish()?;

        let mut blocks = [0; 128];
        for state in 0..states {
            for color in 0..2 {
                for piece in 0..PieceType::None as usize {
                    let kind = 2 * piece + color;
                    blocks[16 * state + 8 * color + piece + 1] = ((state * KINDS + kind) * 64) as u32;
                }
            }
        }
        Ok(Network { width, by_pawn: states == 6, states, zones, by_material, zone_count, scale, start, rows, row_size, bytes, blocks, pieces, relations: extended, layers })
    }

    #[inline(always)]
    fn stride(&self) -> usize {
        self.width + TAIL
    }

    #[inline(always)]
    fn view(&self, side: usize, pos: &Position) -> View {
        let king = pos.king_square[side];
        let mirror = if king & 4 == 0 { 7 } else { 0 };
        let turn = 56 * side as u8 ^ mirror;
        let zone = if self.by_material {
            let queen = pos.pieces[1 - side][PieceType::Queen as usize] != 0;
            let count = pos.occ_all.count_ones();
            3 * queen as u8 + (count >= 12) as u8 + (count >= 20) as u8
        } else {
            self.zones[(king ^ turn) as usize & 63]
        };
        View { side: side as u8, turn, zone }
    }

    /// The weights of a piece with its state on `square`.
    #[inline(always)]
    fn row(&self, view: View, piece: u8, square: u8) -> *const i8 {
        // seen from black, the colors trade places
        let block = self.blocks[(piece ^ view.side << 3) as usize & 127];
        let input = view.zone as usize * self.states * KINDS * 64 + block as usize + (square ^ view.turn) as usize;
        &self.rows[input * self.row_size]
    }

    #[inline(always)]
    fn relation_row(&self, number: usize) -> *const i8 {
        &self.rows[(self.pieces + number) * self.row_size]
    }

    /// A row that changes nothing.
    #[inline(always)]
    fn nothing(&self) -> *const i8 {
        &self.rows[self.rows.len() - self.row_size]
    }

    /// Value, draw and doubt from the sums of the side to move and of the other
    /// side.
    ///
    /// SAFETY: `sums` point to rows of this network's stride, aligned to 64 bytes.
    #[inline(always)]
    unsafe fn answers(&self, sums: [*const i16; 2], pieces_on_board: u32, width: usize) -> [i32; OUTPUTS] {
        let stack = (pieces_on_board as usize - 1) / 4;
        let [value, draw, doubt] = self.layers[stack].run(sums, width);
        let [own, other] = sums.map(|s| *(s.add(width) as *const i32).add(stack));
        let value = (value + (own - other >> 1)) as i64 * self.scale as i64 / ONE as i64;
        [value as i32, draw, doubt]
    }
}
