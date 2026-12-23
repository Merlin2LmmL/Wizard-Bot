//! Weights of the small layers, in the order the vector instructions want.

use super::reader::Reader;
use super::simd::*;

/// Neurons in the two small layers.
pub const HIDDEN: usize = 32;
pub const VECTORS: usize = HIDDEN * 2 / SHORTS;

/// Weights of four neighbouring inputs for every output.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Column(pub [[i8; 4]; HIDDEN]);

#[repr(C, align(64))]
pub struct Bytes<const N: usize>(pub [u8; N]);

#[repr(C, align(64))]
pub struct Ints(pub [i32; HIDDEN]);

pub fn read_columns(file: &mut Reader, inputs: usize) -> Result<Vec<Column>, String> {
    let mut row = vec![0i8; inputs];
    let mut columns = vec![Column([[0; 4]; HIDDEN]); inputs / 4];
    for output in 0..HIDDEN {
        file.raw(&mut row)?;
        for (column, weights) in columns.iter_mut().zip(row.chunks_exact(4)) {
            column.0[output].copy_from_slice(weights);
        }
    }
    Ok(columns)
}

pub fn read_ints(file: &mut Reader) -> Result<Ints, String> {
    let mut ints = Ints([0; HIDDEN]);
    for v in &mut ints.0 {
        *v = file.i32()?;
    }
    Ok(ints)
}

#[inline(always)]
pub unsafe fn add_column(sums: &mut [Vector; VECTORS], inputs: *const u8, column: &Column) {
    let inputs = all_ints((inputs as *const i32).read());
    for (i, sum) in sums.iter_mut().enumerate() {
        let weights = load(column.0.as_ptr().add(i * SHORTS / 2));
        *sum = add_products(*sum, inputs, weights);
    }
}

#[inline(always)]
pub unsafe fn load_ints(ints: &Ints) -> [Vector; VECTORS] {
    std::array::from_fn(|i| load(ints.0.as_ptr().add(i * SHORTS / 2)))
}

#[inline(always)]
pub unsafe fn store_ints(sums: [Vector; VECTORS]) -> Ints {
    let mut ints = Ints([0; HIDDEN]);
    for (i, sum) in sums.into_iter().enumerate() {
        store(ints.0.as_mut_ptr().add(i * SHORTS / 2), sum);
    }
    ints
}
