//! From the two sums to the three answers.

use super::columns::*;
use super::reader::Reader;
use super::simd::*;
use std::mem::MaybeUninit;

/// The widest sums there is room for.
pub const MAX_WIDTH: usize = 2048;
pub const OUTPUTS: usize = 3;
const LAST: usize = 4 * HIDDEN;

/// The weights of a layer with `HIDDEN` outputs.
struct Weights {
    columns: Vec<Column>,
    /// So many columns can be multiplied and added up in 16 bits, whichever they
    /// are and whatever the inputs.
    at_once: usize,
}

pub struct Layers {
    first_bias: Ints,
    first: Weights,
    second_bias: Ints,
    second: Weights,
    last_bias: [i32; OUTPUTS],
    last: [Bytes<LAST>; OUTPUTS],
}

/// Products of the lower and the upper half of a sum, as bytes.
#[inline(always)]
unsafe fn pair_up(sums: *const i16, width: usize, out: *mut u8) {
    let top = all_shorts(255);
    let product = |j: usize| {
        let low = min_shorts(max_shorts(load(sums.add(j)), all_shorts(0)), top);
        // a negative factor makes the product negative, which to_bytes turns to 0
        scaled_product(low, min_shorts(load(sums.add(j + width / 2)), top))
    };
    for j in (0..width / 2).step_by(2 * SHORTS) {
        store(out.add(j), to_bytes(product(j), product(j + SHORTS)));
    }
}

/// Clipped values and clipped squares of a layer's outputs, one after the other.
#[inline(always)]
fn activate(sums: &Ints, out: &mut [u8]) {
    let (plain, squares) = out.split_at_mut(HIDDEN);
    for i in 0..HIDDEN {
        // beyond 16 bits both are at their limit anyway
        let v = sums.0[i].clamp(-32767, 32767);
        plain[i] = (v >> 6).clamp(0, 127) as u8;
        squares[i] = (v * v >> 19).min(127) as u8;
    }
}

/// The places of the ones in a byte.
static PLACES: [[u16; 8]; 256] = {
    let mut table = [[0; 8]; 256];
    let mut byte = 0;
    while byte < 256 {
        let (mut place, mut count) = (0, 0);
        while place < 8 {
            if byte >> place & 1 != 0 {
                table[byte][count] = place as u16;
                count += 1;
            }
            place += 1;
        }
        byte += 1;
    }
    table
};

impl Weights {
    fn read(file: &mut Reader, inputs: usize) -> Result<Weights, String> {
        let columns = read_columns(file, inputs)?;
        // the most that a pair of inputs can add to a short, in units of 127
        let largest = |column: &Column| {
            let pairs = column.0.iter().flat_map(|w| [[w[0], w[1]], [w[2], w[3]]]);
            let sum = |pair: [i8; 2], sign: i32| pair.iter().map(|&w| (sign * w as i32).max(0)).sum::<i32>();
            pairs.map(|pair| sum(pair, 1).max(sum(pair, -1))).max().unwrap()
        };
        let mut largest: Vec<i32> = columns.iter().map(largest).collect();
        largest.sort_by(|a, b| b.cmp(a));
        let mut room = i16::MAX as i32 / 127;
        let fits = |weight: &&i32| {
            room -= **weight;
            room >= 0
        };
        let at_once = largest.iter().take_while(fits).count();
        Ok(Weights { columns, at_once })
    }

    /// Adds the products with all inputs, which are 0 to 127, to `sums`, but
    /// leaves out groups of four that are all zero.
    ///
    /// SAFETY: there are four inputs for each column, aligned to 64 bytes.
    #[inline(always)]
    unsafe fn add_active_to(&self, sums: &mut [Vector; VECTORS], inputs: *const u8) {
        // a list of them without a branch that depends on them
        let mut active = MaybeUninit::<[u16; MAX_WIDTH / 4 + 8]>::uninit();
        let list = active.as_mut_ptr() as *mut u16;
        let mut count = 0;
        for start in (0..self.columns.len()).step_by(16) {
            let found = (0..16).step_by(SHORTS / 2).map(|i| nonzero_ints(load((inputs as *const i32).add(start + i))) << i).sum::<u32>();
            for (start, found) in [(start, found & 255), (start + 8, found >> 8)] {
                let places = PLACES.get_unchecked(found as usize);
                (list.add(count) as *mut [u16; 8]).write_unaligned(places.map(|place| start as u16 + place));
                count += found.count_ones() as usize;
            }
        }
        let active = std::slice::from_raw_parts(list, count);
        let column = |i: u16| (inputs.add(4 * i as usize), self.columns.get_unchecked(i as usize));
        // two at once save half of one of the two multiplications
        if self.at_once < 2 || cfg!(target_feature = "avx512vnni") {
            for &i in active {
                let (inputs, column) = column(i);
                add_column(sums, inputs, column);
            }
            return;
        }
        let pairs = active.chunks_exact(2);
        if let &[i] = pairs.remainder() {
            let (inputs, column) = column(i);
            add_column(sums, inputs, column);
        }
        for pair in pairs {
            let [(a, first), (b, second)] = [column(pair[0]), column(pair[1])];
            let (a, b) = (all_ints((a as *const i32).read()), all_ints((b as *const i32).read()));
            for (i, sum) in sums.iter_mut().enumerate() {
                let products = |inputs, column: &Column| multiply_bytes(inputs, load(column.0.as_ptr().add(i * SHORTS / 2)));
                *sum = add_short_pairs(*sum, add_shorts(products(a, first), products(b, second)));
            }
        }
    }

    /// Adds the products with all inputs, which are 0 to 127, to `sums`.
    ///
    /// SAFETY: there are four inputs for each column.
    #[inline(always)]
    unsafe fn add_to(&self, sums: &mut [Vector; VECTORS], inputs: *const u8) {
        if cfg!(target_feature = "avx512vnni") {
            // each addition waits for the one before, so keep two sums going
            let mut others = [all_ints(0); VECTORS];
            for (i, pair) in self.columns.chunks_exact(2).enumerate() {
                add_column(sums, inputs.add(8 * i), &pair[0]);
                add_column(&mut others, inputs.add(8 * i + 4), &pair[1]);
            }
            for (sum, other) in sums.iter_mut().zip(others) {
                *sum = add_ints(*sum, other);
            }
            return;
        }
        for (chunk, columns) in self.columns.chunks(self.at_once).enumerate() {
            let inputs = inputs.add(4 * self.at_once * chunk) as *const i32;
            let mut shorts = [all_shorts(0); VECTORS];
            for (i, column) in columns.iter().enumerate() {
                let inputs = all_ints(inputs.add(i).read());
                for (i, v) in shorts.iter_mut().enumerate() {
                    *v = add_shorts(*v, multiply_bytes(inputs, load(column.0.as_ptr().add(i * SHORTS / 2))));
                }
            }
            for (sum, v) in sums.iter_mut().zip(shorts) {
                *sum = add_short_pairs(*sum, v);
            }
        }
    }
}

impl Layers {
    pub fn read(file: &mut Reader, width: usize) -> Result<Layers, String> {
        let first_bias = read_ints(file)?;
        let first = Weights::read(file, width)?;
        let second_bias = read_ints(file)?;
        let second = Weights::read(file, 2 * HIDDEN)?;
        let mut last_bias = [0; OUTPUTS];
        for v in &mut last_bias {
            *v = file.i32()?;
        }
        let mut last = [Bytes([0; LAST]), Bytes([0; LAST]), Bytes([0; LAST])];
        for row in &mut last {
            let mut weights = [0; LAST];
            file.raw(&mut weights)?;
            row.0 = weights.map(|w| w as u8);
        }
        Ok(Layers { first_bias, first, second_bias, second, last_bias, last })
    }

    /// SAFETY: `sums` are `width` numbers each, aligned to 64 bytes, and
    /// `width` is the one the layers were read with.
    #[inline(always)]
    pub unsafe fn run(&self, sums: [*const i16; 2], width: usize) -> [i32; OUTPUTS] {
        // pair_up fills in what is used of it
        let mut x = MaybeUninit::<Bytes<MAX_WIDTH>>::uninit();
        let inputs = x.as_mut_ptr() as *mut u8;
        pair_up(sums[0], width, inputs);
        pair_up(sums[1], width, inputs.add(width / 2));

        let mut hidden = load_ints(&self.first_bias);
        self.first.add_active_to(&mut hidden, inputs);
        let mut a = Bytes([0; LAST]);
        activate(&store_ints(hidden), &mut a.0[..2 * HIDDEN]);
        let mut hidden = load_ints(&self.second_bias);
        self.second.add_to(&mut hidden, a.0.as_ptr());
        activate(&store_ints(hidden), &mut a.0[2 * HIDDEN..]);

        let mut out = [all_ints(0); OUTPUTS];
        for at in (0..LAST).step_by(2 * SHORTS) {
            let inputs = load(a.0.as_ptr().add(at));
            for (sum, weights) in out.iter_mut().zip(&self.last) {
                *sum = add_products(*sum, inputs, load(weights.0.as_ptr().add(at)));
            }
        }
        std::array::from_fn(|i| self.last_bias[i] + std::mem::transmute::<Vector, [i32; SHORTS / 2]>(out[i]).iter().sum::<i32>())
    }
}
