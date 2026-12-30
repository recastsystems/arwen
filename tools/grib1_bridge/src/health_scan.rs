//! Read-only host health scans with deterministic descriptor/index attribution.
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use crate::{parallel, ERR_DIMENSION, ERR_NULL, ERR_PANIC, OK};

const INDEX_BITS: u32 = 48;
const INDEX_LIMIT: usize = 1usize << INDEX_BITS;
const CHUNK: usize = 1 << 20;
const LOWER: u32 = 1;
const UPPER: u32 = 2;
const STRICT_LOWER: u32 = 4;

#[repr(C)]
pub struct HealthDescriptor {
    pub values: *const u8,
    pub auxiliary: *const u8,
    pub size: usize,
    pub plane: usize,
    pub value_type: u32,
    pub auxiliary_type: u32,
    pub result_type: u32,
    pub auxiliary_mode: u32,
    pub flags: u32,
    pub status_bit: u32,
    pub lower: f64,
    pub upper: f64,
}

#[repr(C)]
pub struct HealthResult {
    pub status_bits: u32,
    pub first_field: usize,
    pub first_index: usize,
    pub first_value: f64,
}

unsafe fn read(pointer: *const u8, dtype: u32, index: usize) -> f64 {
    if dtype == 1 { std::ptr::read_unaligned((pointer as *const f32).add(index)) as f64 }
    else if dtype == 3 { std::ptr::read_unaligned((pointer as *const i32).add(index)) as f64 }
    else { std::ptr::read_unaligned((pointer as *const f64).add(index)) }
}

/// How far apart the rows of a field and of its auxiliary lie, in numbers: rows of `row` numbers that begin every
/// `values` (`auxiliary`) numbers.  `row` 0: both lie side by side.
#[derive(Clone, Copy, Default)]
struct Steps { row: usize, values: usize, auxiliary: usize }

/// What to add to the numbers of one row to find them in memory: the field's, the auxiliary's, and the auxiliary's one
/// plane further on.
#[derive(Clone, Copy, Default)]
struct Shift { values: usize, auxiliary: usize, outgoing: usize }

impl Steps {
    /// The shift of the row that holds number `index`, and how many numbers of that row are left from there.
    fn at(&self, index: usize, plane: usize) -> (Shift, usize) {
        if self.row == 0 { return (Shift::default(), usize::MAX); }
        let before = index / self.row;
        let apart = self.auxiliary.saturating_sub(self.row);
        let auxiliary = before * apart;
        (Shift { values: before * (self.values - self.row), auxiliary,
                 outgoing: auxiliary + plane / self.row * apart },
         self.row - index % self.row)
    }

    fn fits(&self, desc: &HealthDescriptor) -> bool {
        self.row == 0 || (self.values >= self.row && desc.size % self.row == 0
            && (desc.auxiliary_mode == 0 || desc.auxiliary_mode == 2 || self.auxiliary >= self.row)
            && (desc.auxiliary_mode != 3 || desc.plane % self.row == 0)
            && (desc.size / self.row).checked_mul(self.values.max(self.auxiliary)).is_some_and(|all| all < INDEX_LIMIT))
    }
}

unsafe fn value(desc: &HealthDescriptor, index: usize, shift: Shift) -> f64 {
    let original = read(desc.values, desc.value_type, index + shift.values);
    if desc.auxiliary_mode == 0 { return original; }
    let auxiliary_index = if desc.auxiliary_mode != 2 { index + shift.auxiliary }
                          else { index / desc.plane };
    if desc.auxiliary_mode == 3 {
        let outgoing = index + desc.plane;
        let activity = if outgoing < desc.size {
            read(desc.auxiliary, desc.auxiliary_type, outgoing + shift.outgoing)
        } else { 0.0 };
        return if original == f64::INFINITY && activity == 0.0 { 0.0 } else { original };
    }
    let auxiliary = read(desc.auxiliary, desc.auxiliary_type, auxiliary_index);
    // NumPy's float32 addition rounds before the finite/bound checks.
    if desc.result_type == 1 { ((original as f32) + (auxiliary as f32)) as f64 }
    else { original + auxiliary }
}

/// The rim whose cells may lie below the floor: `ny`, `nx` and `width` of the plane, and how far the plane has moved
/// since its last step (rows, columns): the cells of the rim it had then are allowed as well.
#[derive(Clone, Copy, Default)]
struct Rim { ny: usize, nx: usize, width: usize, down: isize, right: isize }

impl Rim {
    fn on_edge(&self, j: usize, i: usize) -> bool {
        i < self.width || self.nx - 1 - i < self.width || j < self.width || self.ny - 1 - j < self.width
    }

    fn allows(&self, index: usize) -> bool {
        if self.width == 0 || self.ny == 0 || self.nx == 0 { return false; }
        let (j, i) = ((index / self.nx) % self.ny, index % self.nx);
        if self.on_edge(j, i) { return true; }
        if self.down == 0 && self.right == 0 { return false; }
        match (j.checked_add_signed(self.down), i.checked_add_signed(self.right)) {
            (Some(j), Some(i)) if j < self.ny && i < self.nx => self.on_edge(j, i),
            _ => false,
        }
    }
}

fn bad(desc: &HealthDescriptor, value: f64, index: usize, rim: &Rim) -> bool {
    if !value.is_finite() { return true; }
    let lower = if desc.result_type == 1 { (desc.lower as f32) as f64 } else { desc.lower };
    let upper = if desc.result_type == 1 { (desc.upper as f32) as f64 } else { desc.upper };
    let below = desc.flags & LOWER != 0 && if desc.flags & STRICT_LOWER != 0 { value <= lower } else { value < lower };
    (below && !rim.allows(index)) || (desc.flags & UPPER != 0 && value > upper)
}

/// Scan immutable dense host arrays without creating masks or derived arrays.
///
/// # Safety
/// Descriptors and inputs remain readable and unchanged until return. Each
/// values buffer holds `size` native-endian f32/f64 elements. Direct auxiliaries
/// hold `size` elements; level auxiliaries hold `ceil(size/plane)` elements.
/// The writable result slot overlaps no input. Types are 1=f32 and 2=f64.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_validate_health_fields(
    descriptors: *const HealthDescriptor, count: usize, workers: usize,
    result: *mut HealthResult,
) -> i32 {
    scan(descriptors, count, workers, result, |_| (Rim::default(), Steps::default()))
}

/// Rim-aware additive ABI. Geometry holds (ny, nx, rim_width) per field.
/// Only lower bounds are skipped. Unknown geometry retains every bound.
///
/// # Safety
/// The old entry's contract applies; geometry holds count * 3 usize words.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_validate_health_fields_rim(
    descriptors: *const HealthDescriptor, count: usize, workers: usize,
    result: *mut HealthResult, geometry: *const usize,
) -> i32 {
    if geometry.is_null() { return ERR_NULL; }
    let geometry = geometry as usize;
    scan(descriptors, count, workers, result, move |field| {
        let words = std::slice::from_raw_parts((geometry as *const usize).add(3 * field), 3);
        (Rim { ny: words[0], nx: words[1], width: words[2], down: 0, right: 0 }, Steps::default())
    })
}

/// The rim entry for planes that have moved. Geometry holds (ny, nx, rim_width, rows, columns) per field; the cell
/// (j, i) lay at (j + rows, i + columns) when the plane made its last step.
///
/// # Safety
/// The old entry's contract applies; geometry holds count * 5 i64 words.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_validate_health_fields_moved(
    descriptors: *const HealthDescriptor, count: usize, workers: usize,
    result: *mut HealthResult, geometry: *const i64,
) -> i32 {
    if geometry.is_null() { return ERR_NULL; }
    if count < 1 << (64 - INDEX_BITS)
        && std::slice::from_raw_parts(geometry, 5 * count).chunks_exact(5).any(|words| words[..3].iter().any(|&n| n < 0)) {
        return ERR_DIMENSION;
    }
    let geometry = geometry as usize;
    scan(descriptors, count, workers, result, move |field| {
        let words = std::slice::from_raw_parts((geometry as *const i64).add(5 * field), 5);
        (Rim { ny: words[0] as usize, nx: words[1] as usize, width: words[2] as usize, down: words[3] as isize,
               right: words[4] as isize }, Steps::default())
    })
}

/// The entry for fields whose rows do not lie side by side, as the host store of a run in tiles keeps them (each row
/// ends on a whole number of cache lines).  Geometry holds (ny, nx, rim_width, rows, columns, row, step, auxiliary's
/// step) per field: the first five as [`gpuwm_validate_health_fields_moved`] takes them, then the numbers in a row and
/// how many numbers further on the next row begins; a `row` of 0 for a field that lies in one piece.  The numbers
/// between two rows are not read, and `first_index` counts without them.
///
/// # Safety
/// The old entry's contract applies to the rows; geometry holds count * 8 i64 words.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_validate_health_fields_steps(
    descriptors: *const HealthDescriptor, count: usize, workers: usize,
    result: *mut HealthResult, geometry: *const i64,
) -> i32 {
    if geometry.is_null() || descriptors.is_null() { return ERR_NULL; }
    if count >= 1 << (64 - INDEX_BITS) { return ERR_DIMENSION; }
    let steps = |words: &[i64]| Steps { row: words[5] as usize, values: words[6] as usize, auxiliary: words[7] as usize };
    let words = std::slice::from_raw_parts(geometry, 8 * count);
    if words.chunks_exact(8).zip(std::slice::from_raw_parts(descriptors, count)).any(|(words, desc)|
        words[..3].iter().chain(&words[5..]).any(|&n| n < 0) || !steps(words).fits(desc)) {
        return ERR_DIMENSION;
    }
    let geometry = geometry as usize;
    scan(descriptors, count, workers, result, move |field| {
        let words = std::slice::from_raw_parts((geometry as *const i64).add(8 * field), 8);
        (Rim { ny: words[0] as usize, nx: words[1] as usize, width: words[2] as usize, down: words[3] as isize,
               right: words[4] as isize }, steps(words))
    })
}

unsafe fn scan(descriptors: *const HealthDescriptor, count: usize, workers: usize,
               result: *mut HealthResult, laid_out: impl Fn(usize) -> (Rim, Steps) + Sync) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if descriptors.is_null() || result.is_null() { return ERR_NULL; }
        if workers == 0 || count >= 1 << (64 - INDEX_BITS) { return ERR_DIMENSION; }
        let descriptors = std::slice::from_raw_parts(descriptors, count);
        let mut starts = Vec::with_capacity(count + 1);
        starts.push(0usize);
        for desc in descriptors {
            if desc.size >= INDEX_LIMIT || !(1..=3).contains(&desc.value_type)       // f32, f64, i32
                || !(1..=2).contains(&desc.result_type) || desc.auxiliary_mode > 3 || (desc.auxiliary_mode == 3 && desc.plane > desc.size)
                || desc.flags & !(LOWER | UPPER | STRICT_LOWER) != 0
                || (desc.size > 0 && desc.values.is_null())
                || (desc.auxiliary_mode != 0 && (!(1..=2).contains(&desc.auxiliary_type)
                    || desc.auxiliary.is_null() || (desc.auxiliary_mode == 2 && desc.plane == 0))) {
                return ERR_DIMENSION;
            }
            let chunks = desc.size / CHUNK + usize::from(desc.size % CHUNK != 0);
            match starts.last().unwrap().checked_add(chunks) {
                Some(next) => starts.push(next), None => return ERR_DIMENSION,
            }
        }
        let status = AtomicU32::new(0);
        let first = AtomicU64::new(u64::MAX);
        let addresses = descriptors.as_ptr() as usize;
        parallel::run_ranges(*starts.last().unwrap(), workers, |start, stop| {
            let descriptors = std::slice::from_raw_parts(addresses as *const HealthDescriptor, count);
            for chunk in start..stop {
                let field = starts.partition_point(|&offset| offset <= chunk) - 1;
                let desc = &descriptors[field];
                let (rim, steps) = laid_out(field);
                let mut begin = (chunk - starts[field]) * CHUNK;
                let end = desc.size.min(begin + CHUNK);
                'chunk: while begin < end {
                    let (shift, left) = steps.at(begin, desc.plane);
                    let stop = end.min(begin.saturating_add(left));
                    for index in begin..stop {
                        if bad(desc, value(desc, index, shift), index, &rim) {
                            status.fetch_or(desc.status_bit, Ordering::Relaxed);
                            first.fetch_min(((field as u64) << INDEX_BITS) | index as u64,
                                            Ordering::Relaxed);
                            break 'chunk;
                        }
                    }
                    begin = stop;
                }
            }
        });
        let encoded = first.load(Ordering::Relaxed);
        let (field, index, first_value) = if encoded == u64::MAX {
            (usize::MAX, usize::MAX, 0.0)
        } else {
            let field = (encoded >> INDEX_BITS) as usize;
            let index = (encoded & ((1u64 << INDEX_BITS) - 1)) as usize;
            (field, index, value(&descriptors[field], index, laid_out(field).1.at(index, descriptors[field].plane).0))
        };
        *result = HealthResult { status_bits: status.load(Ordering::Relaxed),
                                first_field: field, first_index: index, first_value };
        OK
    })).unwrap_or(ERR_PANIC)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_detrainment_uses_outgoing_activity_without_mutating_values() {
        let values = [f32::INFINITY, f32::INFINITY, f32::INFINITY, f32::NAN];
        let flux = [1.0f32, 1.0, 0.0, 1.0];
        let before = values.map(f32::to_bits);
        let desc = HealthDescriptor { values: values.as_ptr() as *const u8,
            auxiliary: flux.as_ptr() as *const u8, size: 4, plane: 2,
            value_type: 1, auxiliary_type: 1, result_type: 1,
            auxiliary_mode: 3, flags: 0, status_bit: 128,
            lower: 0.0, upper: 0.0 };
        assert_eq!(unsafe { value(&desc, 0, Shift::default()) }, 0.0);
        assert_eq!(unsafe { value(&desc, 1, Shift::default()) }, f64::INFINITY);
        assert_eq!(unsafe { value(&desc, 2, Shift::default()) }, 0.0);
        assert!(unsafe { value(&desc, 3, Shift::default()) }.is_nan());
        let mut result = HealthResult { status_bits: 0, first_field: 0,
            first_index: 0, first_value: 0.0 };
        assert_eq!(unsafe { gpuwm_validate_health_fields(&desc, 1, 2,
            &mut result) }, OK);
        assert_eq!((result.status_bits, result.first_index), (128, 1));
        assert_eq!(values.map(f32::to_bits), before);
    }

    #[test]
    fn rim_allowance_never_skips_interior_finiteness_or_ceiling() {
        let mut values = vec![0.0f32; 3 * 7 * 9];
        for width in [0usize, 1, 2] {
            for (j, i) in [(0usize, 4usize), (6, 4), (3, 0), (3, 8), (1, 4), (3, 4)] {
                let index = 2 * 63 + j * 9 + i;
                let distance = j.min(6 - j).min(i).min(8 - i);
                for v in [-1.0e-7, f32::NAN, f32::INFINITY, 2.0] {
                    values.fill(0.0);
                    values[index] = v;
                    let desc = HealthDescriptor { values: values.as_ptr() as *const u8,
                        auxiliary: std::ptr::null(), size: values.len(), plane: 0,
                        value_type: 1, auxiliary_type: 0, result_type: 1,
                        auxiliary_mode: 0, flags: LOWER | UPPER, status_bit: 128,
                        lower: 0.0, upper: 1.0 };
                    let mut result = HealthResult { status_bits: 0, first_field: 0,
                        first_index: 0, first_value: 0.0 };
                    let geometry = [7usize, 9, width];
                    assert_eq!(unsafe { gpuwm_validate_health_fields_rim(&desc, 1,
                        2, &mut result, geometry.as_ptr()) }, OK);
                    let ok = v == -1.0e-7 && distance < width;
                    assert_eq!(result.status_bits == 0, ok);
                    if !ok { assert_eq!(result.first_index, index); }
                    // The old ABI has no rim geometry, so its floor remains.
                    assert_eq!(unsafe { gpuwm_validate_health_fields(&desc, 1,
                        2, &mut result) }, OK);
                    assert_eq!(result.status_bits, 128);
                }
            }
        }
    }

    #[test]
    fn a_moved_plane_keeps_the_allowance_of_the_rim_it_had() {
        let (ny, nx) = (7usize, 9usize);
        for width in [1usize, 2] {
            for (down, right) in [(0i64, 0i64), (2, 0), (0, -3), (-1, 2), (3, 3), (-7, 0), (20, -20)] {
                for index in 0..2 * ny * nx {
                    let (j, i) = ((index / nx) % ny, index % nx);
                    let edge = |j: i64, i: i64| (0..ny as i64).contains(&j) && (0..nx as i64).contains(&i)
                        && j.min(ny as i64 - 1 - j).min(i).min(nx as i64 - 1 - i) < width as i64;
                    let allowed = edge(j as i64, i as i64) || edge(j as i64 + down, i as i64 + right);
                    let mut values = vec![0.0f32; 2 * ny * nx];
                    values[index] = -1.0e-7;
                    let desc = HealthDescriptor { values: values.as_ptr() as *const u8,
                        auxiliary: std::ptr::null(), size: values.len(), plane: 0,
                        value_type: 1, auxiliary_type: 0, result_type: 1,
                        auxiliary_mode: 0, flags: LOWER, status_bit: 128, lower: 0.0, upper: 0.0 };
                    let mut result = HealthResult { status_bits: 0, first_field: 0, first_index: 0, first_value: 0.0 };
                    let geometry = [ny as i64, nx as i64, width as i64, down, right];
                    assert_eq!(unsafe { gpuwm_validate_health_fields_moved(&desc, 1, 2, &mut result,
                        geometry.as_ptr()) }, OK);
                    assert_eq!(result.status_bits == 0, allowed, "{width} {down} {right} {index}");
                }
            }
        }
    }

    #[test]
    fn rows_that_lie_apart_give_the_answer_of_rows_side_by_side() {
        let (nz, ny, nx) = (3usize, 5usize, 7usize);
        let size = nz * ny * nx;
        let spread = |dense: &[f32], step: usize| {      // what lies between two rows would fail every rule
            let mut out = vec![f32::NAN; nz * ny * step];
            for (at, &v) in dense.iter().enumerate() { out[at / nx * step + at % nx] = v; }
            out
        };
        for mode in [0u32, 1, 2, 3] {
            for (step, auxiliary_step) in [(8usize, 7usize), (7, 9), (16, 8)] {
                for at in 0..size {
                    for wrong in [f32::NAN, f32::INFINITY, -1.0, 9.0] {
                        let mut dense = vec![1.0f32; size];
                        dense[at] = wrong;
                        let auxiliary: Vec<f32> = (0..size).map(|i| if mode == 3 { (i % 2) as f32 } else { 0.5 }).collect();
                        let (apart, beside) = (spread(&dense, step), spread(&auxiliary, auxiliary_step));
                        let mut answers = Vec::new();
                        for (values, other, words) in [(&dense, &auxiliary, [0i64, 0, 0]),
                                (&apart, if mode == 2 { &auxiliary } else { &beside }, [nx as i64, step as i64, auxiliary_step as i64])] {
                            let desc = HealthDescriptor { values: values.as_ptr() as *const u8,
                                auxiliary: if mode == 0 { std::ptr::null() } else { other.as_ptr() as *const u8 },
                                size, plane: if mode < 2 { 0 } else { ny * nx }, value_type: 1, auxiliary_type: 1, result_type: 1,
                                auxiliary_mode: mode, flags: LOWER | UPPER, status_bit: 32, lower: 0.0, upper: 5.0 };
                            let geometry = [ny as i64, nx as i64, 1, 0, 2, words[0], words[1], words[2]];
                            for workers in [1, 5] {
                                let mut result = HealthResult { status_bits: 0, first_field: 0, first_index: 0, first_value: 0.0 };
                                assert_eq!(unsafe { gpuwm_validate_health_fields_steps(&desc, 1, workers, &mut result,
                                    geometry.as_ptr()) }, OK);
                                answers.push((result.status_bits, result.first_field, result.first_index, result.first_value.to_bits()));
                            }
                        }
                        assert!(answers.iter().all(|answer| *answer == answers[0]), "{mode} {step} {at} {wrong} {answers:?}");
                    }
                }
            }
        }
        let desc = HealthDescriptor { values: [0.0f32; 4].as_ptr() as *const u8, auxiliary: std::ptr::null(), size: 4, plane: 0,
            value_type: 1, auxiliary_type: 0, result_type: 1, auxiliary_mode: 0, flags: 0, status_bit: 1, lower: 0.0, upper: 0.0 };
        let mut result = HealthResult { status_bits: 0, first_field: 0, first_index: 0, first_value: 0.0 };
        for words in [[0i64, 0, 0, 0, 0, 3, 4, 0], [0, 0, 0, 0, 0, 2, 1, 0], [0, 0, 0, 0, 0, -2, 4, 0]] {
            assert_eq!(unsafe { gpuwm_validate_health_fields_steps(&desc, 1, 1, &mut result, words.as_ptr()) }, ERR_DIMENSION);
        }
    }

    #[test]
    fn earliest_field_and_index_and_all_status_classes_are_stable() {
        let first = [1.0f32, -0.0, 2.0, f32::NAN];
        let second = [f64::INFINITY];
        let descriptors = [HealthDescriptor { values: first.as_ptr() as *const u8,
            auxiliary: std::ptr::null(), size: 4, plane: 0, value_type: 1,
            auxiliary_type: 0, result_type: 1, auxiliary_mode: 0,
            flags: LOWER | STRICT_LOWER, status_bit: 2, lower: 0.0, upper: 0.0 },
            HealthDescriptor { values: second.as_ptr() as *const u8,
                auxiliary: std::ptr::null(), size: 1, plane: 0, value_type: 2,
                auxiliary_type: 0, result_type: 2, auxiliary_mode: 0,
                flags: 0, status_bit: 4, lower: 0.0, upper: 0.0 }];
        for workers in [1, 4, 32] {
            let mut result = HealthResult { status_bits: 0, first_field: 0,
                                           first_index: 0, first_value: 0.0 };
            assert_eq!(unsafe { gpuwm_validate_health_fields(descriptors.as_ptr(), 2,
                workers, &mut result) }, OK);
            assert_eq!((result.status_bits, result.first_field, result.first_index), (6, 0, 1));
            assert_eq!(result.first_value.to_bits(), (-0.0f64).to_bits());
        }
    }
}
