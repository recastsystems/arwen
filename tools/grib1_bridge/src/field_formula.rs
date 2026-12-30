//! A formula on fields, cell by cell: `gpuwm/ingest/field_formula.py` writes it as steps on a stack, and this runs them in
//! blocks of cells on the preparation's threads.  Every step gives NumPy's value for it, bit for bit
//! (tests/test_field_formula.py takes every formula of the package through both).
use std::sync::Mutex;

use crate::parallel::run_ranges;
use crate::soil_fields::{guarded, Shared};
use crate::soil_mesh::pairwise;
use crate::{ERR_DIMENSION, ERR_NULL, OK};

/// Cells a step works on at a time: a stack of these stays in the nearest cache.
const BLOCK: usize = 1024;
const DIMENSIONS: usize = 4;

/// What a stack entry holds: a flag (a byte), a whole number (i64), f32 or f64.
#[derive(Clone, Copy, PartialEq)]
enum Kind { Flag, Whole, Single, Double }

fn kind_of(code: i64) -> Option<Kind> {
    [Kind::Flag, Kind::Whole, Kind::Single, Kind::Double].get(usize::try_from(code).ok()?).copied()
}

/// One step: what to do, on which kind, and the operand, constant or kind it names.
#[derive(Clone, Copy)]
struct Step { code: i64, kind: Kind, names: i64 }

/// A field: where it is, how its values are stored, and the bytes from one cell to the next along each dimension; or a
/// table of `length` values.
#[derive(Clone, Copy)]
struct Operand { at: usize, stored: i64, strides: [isize; DIMENSIONS], length: usize }

struct Held(Vec<u64>);
impl Held {
    fn new() -> Held { Held(vec![0; BLOCK]) }
    // A block is 8 bytes a cell, aligned for each of the four kinds, and every kind takes any bits.
    fn of<T>(&self, n: usize) -> &[T] { unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), n) } }
    fn of_mut<T>(&mut self, n: usize) -> &mut [T] { unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), n) } }
}

trait Number: Copy + PartialOrd {
    fn least(self, other: Self) -> Self;
    fn most(self, other: Self) -> Self;
}
macro_rules! real { ($t:ty) => { impl Number for $t {
    // NumPy's: a NaN wins, and of two equal ones the second.
    fn least(self, other: Self) -> Self { if self < other || self.is_nan() { self } else { other } }
    fn most(self, other: Self) -> Self { if self > other || self.is_nan() { self } else { other } }
} } }
real!(f32);
real!(f64);
impl Number for i64 {
    fn least(self, other: Self) -> Self { self.min(other) }
    fn most(self, other: Self) -> Self { self.max(other) }
}

fn pairs<T: Copy, U>(a: &Held, b: &Held, out: &mut Held, n: usize, f: impl Fn(T, T) -> U) {
    for ((out, a), b) in out.of_mut::<U>(n).iter_mut().zip(a.of::<T>(n)).zip(b.of::<T>(n)) { *out = f(*a, *b); }
}
fn each<T: Copy, U>(a: &Held, out: &mut Held, n: usize, f: impl Fn(T) -> U) {
    for (out, a) in out.of_mut::<U>(n).iter_mut().zip(a.of::<T>(n)) { *out = f(*a); }
}

/// Python's remainder as NumPy takes it for real numbers: the sign of the divisor.
macro_rules! remainder { ($name:ident, $t:ty) => {
    fn $name(a: $t, b: $t) -> $t {
        let left = a % b;
        if b == 0.0 { left } else if left != 0.0 { if (b < 0.0) != (left < 0.0) { left + b } else { left } } else { (0.0 as $t).copysign(b) }
    }
} }
remainder!(remainder32, f32);
remainder!(remainder64, f64);

const LOAD: i64 = 0;
const NUMBER: i64 = 1;
const CAST: i64 = 2;
const PICK: i64 = 60;
const TAKE: i64 = 61;

fn unary(step: Step, a: &Held, out: &mut Held, n: usize) -> Option<()> {
    macro_rules! float { ($t:ty) => { match step.code {
        19 => each(a, out, n, |x: $t| x.ln()),
        20 => each(a, out, n, |x: $t| -x),
        21 => each(a, out, n, |x: $t| x.abs()),
        22 => each(a, out, n, |x: $t| x.sqrt()),
        23 => each(a, out, n, |x: $t| x.floor()),
        24 => each(a, out, n, |x: $t| if x.is_nan() { 0.0 } else { x.clamp(<$t>::MIN, <$t>::MAX) }),
        25 => each(a, out, n, |x: $t| x.to_radians().cos()),
        26 => each(a, out, n, |x: $t| x.cbrt()),
        27 => each(a, out, n, |x: $t| x.round_ties_even()),
        28 => each(a, out, n, |x: $t| x.sin()),
        29 => each(a, out, n, |x: $t| x.cos()),
        // numpy.spacing: to the next value away from zero; a zero's is the least number there is.
        36 => each(a, out, n, |x: $t| if x.is_infinite() { <$t>::NAN } else if x.is_nan() { x }
            else if x == 0.0 { <$t>::from_bits(1) } else { <$t>::from_bits(x.to_bits() + 1) - x }),
        50 => each(a, out, n, |x: $t| u8::from(x.is_finite())),
        51 => each(a, out, n, |x: $t| u8::from(x.is_nan())),
        _ => return None,
    } } }
    match (step.code, step.kind) {
        (CAST, from) => match (from, kind_of(step.names)?) {
            (Kind::Flag, Kind::Whole) => each(a, out, n, |x: u8| i64::from(x)),
            (Kind::Flag, Kind::Single) => each(a, out, n, |x: u8| f32::from(x)),
            (Kind::Flag, Kind::Double) => each(a, out, n, |x: u8| f64::from(x)),
            (Kind::Whole, Kind::Single) => each(a, out, n, |x: i64| x as f32),
            (Kind::Whole, Kind::Double) => each(a, out, n, |x: i64| x as f64),
            (Kind::Single, Kind::Double) => each(a, out, n, |x: f32| f64::from(x)),
            (Kind::Double, Kind::Single) => each(a, out, n, |x: f64| x as f32),
            (Kind::Single, Kind::Whole) => each(a, out, n, |x: f32| x as i64),
            (Kind::Double, Kind::Whole) => each(a, out, n, |x: f64| x as i64),
            _ => return None,
        },
        (43, Kind::Flag) => each(a, out, n, |x: u8| x ^ 1),
        (20, Kind::Whole) => each(a, out, n, |x: i64| x.wrapping_neg()),
        (21, Kind::Whole) => each(a, out, n, |x: i64| x.wrapping_abs()),
        (_, Kind::Single) => float!(f32),
        (_, Kind::Double) => float!(f64),
        _ => return None,
    }
    Some(())
}

fn binary(step: Step, a: &Held, b: &Held, out: &mut Held, n: usize) -> Option<()> {
    macro_rules! ordered { ($t:ty) => { match step.code {
        15 => pairs(a, b, out, n, |x: $t, y: $t| x.least(y)),
        16 => pairs(a, b, out, n, |x: $t, y: $t| x.most(y)),
        30 => pairs(a, b, out, n, |x: $t, y: $t| u8::from(x < y)),
        31 => pairs(a, b, out, n, |x: $t, y: $t| u8::from(x <= y)),
        32 => pairs(a, b, out, n, |x: $t, y: $t| u8::from(x > y)),
        33 => pairs(a, b, out, n, |x: $t, y: $t| u8::from(x >= y)),
        34 => pairs(a, b, out, n, |x: $t, y: $t| u8::from(x == y)),
        35 => pairs(a, b, out, n, |x: $t, y: $t| u8::from(x != y)),
        _ => return None,
    } } }
    macro_rules! float { ($t:ty, $remainder:ident) => { match step.code {
        10 => pairs(a, b, out, n, |x: $t, y: $t| x + y),
        11 => pairs(a, b, out, n, |x: $t, y: $t| x - y),
        12 => pairs(a, b, out, n, |x: $t, y: $t| x * y),
        13 => pairs(a, b, out, n, |x: $t, y: $t| x / y),
        14 => pairs(a, b, out, n, $remainder),
        44 => pairs(a, b, out, n, |x: $t, y: $t| x.powf(y)),
        // numpy.clip against two numbers: a value equal to a bound stays as it is, a zero's sign with it.
        17 => pairs(a, b, out, n, |x: $t, y: $t| if x < y { y } else { x }),
        18 => pairs(a, b, out, n, |x: $t, y: $t| if x > y { y } else { x }),
        _ => ordered!($t),
    } } }
    match step.kind {
        Kind::Single => float!(f32, remainder32),
        Kind::Double => float!(f64, remainder64),
        Kind::Whole => match step.code {
            10 => pairs(a, b, out, n, i64::wrapping_add),
            11 => pairs(a, b, out, n, i64::wrapping_sub),
            12 => pairs(a, b, out, n, i64::wrapping_mul),
            _ => ordered!(i64),
        },
        Kind::Flag => match step.code {
            34 => pairs(a, b, out, n, |x: u8, y: u8| u8::from(x == y)),
            35 | 42 => pairs(a, b, out, n, |x: u8, y: u8| x ^ y),
            40 => pairs(a, b, out, n, |x: u8, y: u8| x & y),
            41 => pairs(a, b, out, n, |x: u8, y: u8| x | y),
            _ => return None,
        },
    }
    Some(())
}

fn pick(kind: Kind, flag: &Held, a: &Held, b: &Held, out: &mut Held, n: usize) {
    macro_rules! of { ($t:ty) => {
        for (((out, flag), a), b) in
            out.of_mut::<$t>(n).iter_mut().zip(flag.of::<u8>(n)).zip(a.of::<$t>(n)).zip(b.of::<$t>(n)) {
            *out = if *flag != 0 { *a } else { *b };
        }
    } }
    match kind { Kind::Flag => of!(u8), Kind::Whole => of!(i64), Kind::Single => of!(f32), Kind::Double => of!(f64) }
}

/// The values of a table at the places on the stack; none when a place is not in it.
unsafe fn take(table: &Operand, places: &Held, out: &mut Held, n: usize) -> Option<()> {
    let places = places.of::<i64>(n);
    if places.iter().any(|&at| at < 0 || at as usize >= table.length) { return None; }
    macro_rules! read { ($t:ty, $u:ty) => {
        for (out, &at) in out.of_mut::<$u>(n).iter_mut().zip(places) { *out = *(table.at as *const $t).add(at as usize) as $u; }
    } }
    match table.stored {
        0 => read!(u8, u8),
        5 => read!(i32, i64),
        7 => read!(i64, i64),
        8 => read!(f32, f32),
        9 => read!(f64, f64),
        _ => return None,
    }
    Some(())
}

unsafe fn load(from: *const u8, stored: i64, stride: isize, out: &mut Held, n: usize) -> Option<()> {
    macro_rules! read { ($t:ty, $u:ty) => {{
        let out = out.of_mut::<$u>(n);
        if stride == std::mem::size_of::<$t>() as isize {
            for (out, value) in out.iter_mut().zip(std::slice::from_raw_parts(from.cast::<$t>(), n)) { *out = *value as $u; }
        } else {
            for (i, out) in out.iter_mut().enumerate() { *out = *from.offset(i as isize * stride).cast::<$t>() as $u; }
        }
    }} }
    match stored {
        0 => { read!(u8, u8); out.of_mut::<u8>(n).iter_mut().for_each(|x| *x = u8::from(*x != 0)); }
        1 => read!(i8, i64),
        2 => read!(u8, i64),
        3 => read!(i16, i64),
        4 => read!(u16, i64),
        5 => read!(i32, i64),
        6 => read!(u32, i64),
        7 => read!(i64, i64),
        8 => read!(f32, f32),
        9 => read!(f64, f64),
        _ => return None,
    }
    Some(())
}

unsafe fn keep(held: &Held, stored: i64, out: *mut u8, at: usize, n: usize) -> Option<()> {
    macro_rules! write { ($t:ty, $u:ty) => {
        for (i, value) in held.of::<$u>(n).iter().enumerate() { *out.cast::<$t>().add(at + i) = *value as $t; }
    } }
    match stored {
        0 => write!(u8, u8),
        1 => write!(i8, i64),
        2 => write!(u8, i64),
        3 => write!(i16, i64),
        4 => write!(u16, i64),
        5 => write!(i32, i64),
        6 => write!(u32, i64),
        7 => write!(i64, i64),
        8 => write!(f32, f32),
        9 => write!(f64, f64),
        _ => return None,
    }
    Some(())
}

/// The steps for cells `start..stop` in the order of the result; what is left on the stack goes to `done`.
unsafe fn run(
    steps: &[Step], numbers: &[u64], operands: &[Operand], shape: &[usize; DIMENSIONS], start: usize, stop: usize,
    mut done: impl FnMut(&Held, usize, usize) -> Option<()>) -> Option<()> {
    let row = shape[DIMENSIONS - 1];
    let (mut stack, mut spare): (Vec<Held>, Vec<Held>) = (Vec::new(), Vec::new());
    let mut at = start;
    while at < stop {
        let mut place = [0usize; DIMENSIONS];
        let mut left = at;
        for d in (0..DIMENSIONS).rev() {
            place[d] = left % shape[d];
            left /= shape[d];
        }
        let n = BLOCK.min(row - place[DIMENSIONS - 1]).min(stop - at);
        for &step in steps {
            let mut out = spare.pop().unwrap_or_else(Held::new);
            match step.code {
                LOAD => {
                    let field = operands.get(usize::try_from(step.names).ok()?)?;
                    let offset: isize = (0..DIMENSIONS).map(|d| place[d] as isize * field.strides[d]).sum();
                    load((field.at as *const u8).offset(offset), field.stored, field.strides[DIMENSIONS - 1], &mut out, n)?;
                }
                NUMBER => {
                    let bits = *numbers.get(usize::try_from(step.names).ok()?)?;
                    match step.kind {
                        Kind::Whole | Kind::Double => out.of_mut::<u64>(n).fill(bits),
                        _ => return None,
                    }
                }
                PICK => {
                    let (b, a, flag) = (stack.pop()?, stack.pop()?, stack.pop()?);
                    pick(step.kind, &flag, &a, &b, &mut out, n);
                    spare.extend([a, b, flag]);
                }
                TAKE => {
                    let places = stack.pop()?;
                    take(operands.get(usize::try_from(step.names).ok()?)?, &places, &mut out, n)?;
                    spare.push(places);
                }
                CAST | 19..=29 | 36 | 43 | 50 | 51 => {
                    let a = stack.pop()?;
                    unary(step, &a, &mut out, n)?;
                    spare.push(a);
                }
                _ => {
                    let (b, a) = (stack.pop()?, stack.pop()?);
                    binary(step, &a, &b, &mut out, n)?;
                    spare.extend([a, b]);
                }
            }
            stack.push(out);
        }
        let result = stack.pop()?;
        if !stack.is_empty() { return None; }
        done(&result, at, n)?;
        spare.push(result);
        at += n;
    }
    Some(())
}

/// Run a formula of `count` steps (three numbers each: what, on which kind, naming what) over the cells of `shape` (four
/// lengths).  `operands` holds seven numbers each: address, stored type, four strides in bytes, and the length of a table (0
/// for a field).  With `reduce` 0 the values go to `out` as type `stored`; with 1, 2 or 3 `out` takes one f64: the
/// greatest, the least, how many are set.  With 4 it takes two, the least value and the first cell that has it; a NaN is
/// less than any number there.
///
/// # Safety
/// Every operand is readable over `shape` with its strides and aligned; `out` holds the cells of `shape`, or two f64.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_field_formula(
    steps: *const i64, count: usize, numbers: *const u64, constants: usize, operands: *const i64, fields: usize,
    shape: *const usize, reduce: u32, stored: i64, out: *mut u8, workers: usize) -> i32 {
    guarded(|| {
        if steps.is_null() || shape.is_null() || out.is_null() { return ERR_NULL; }
        if (constants > 0 && numbers.is_null()) || (fields > 0 && operands.is_null()) { return ERR_NULL; }
        let shape: [usize; DIMENSIONS] = std::array::from_fn(|d| *shape.add(d));
        let steps: Option<Vec<Step>> = std::slice::from_raw_parts(steps, 3 * count).chunks_exact(3)
            .map(|told| Some(Step { code: told[0], kind: kind_of(told[1])?, names: told[2] })).collect();
        let Some(steps) = steps else { return ERR_DIMENSION };
        let numbers = if constants == 0 { &[][..] } else { std::slice::from_raw_parts(numbers, constants) };
        let operands: Vec<Operand> = if fields == 0 { vec![] } else {
            std::slice::from_raw_parts(operands, 7 * fields).chunks_exact(7).map(|told| Operand {
                at: told[0] as usize, stored: told[1], strides: std::array::from_fn(|d| told[2 + d] as isize),
                length: told[6] as usize }).collect() };
        let cells: usize = shape.iter().product();
        if cells == 0 { return if reduce == 0 { OK } else { ERR_DIMENSION }; }
        let (kept, failed) = (Shared(out), Mutex::new(false));
        let place = Mutex::new(None::<(f64, usize)>);
        let before = |a: (f64, usize), b: (f64, usize)| match (a.0.is_nan(), b.0.is_nan()) {
            (false, false) if a.0 != b.0 => a.0 < b.0,
            (x, y) if x != y => x,
            _ => a.1 < b.1,
        };
        let found = Mutex::new(None::<f64>);
        // One range of cells for each worker; blocks inside it.
        let workers = if cells < 32 * BLOCK { 1 } else { workers };
        run_ranges(cells, workers, |start, stop| {
            let (mut here, kept) = (None::<f64>, kept);
            let done = run(&steps, numbers, &operands, &shape, start, stop, |held, at, n| {
                let join = |a: f64, b: f64| match reduce { 1 => a.most(b), 2 => a.least(b), _ => a + b };
                if reduce == 4 {
                    macro_rules! first { ($t:ty) => {{
                        let mut best = (held.of::<$t>(n)[0] as f64, at);
                        for (i, x) in held.of::<$t>(n).iter().enumerate() {
                            let this = (*x as f64, at + i);
                            if this.0 < best.0 || this.0.is_nan() && !best.0.is_nan() { best = this; }
                        }
                        best
                    }} }
                    let best = match stored { 8 => first!(f32), 9 => first!(f64), _ => return None };
                    let mut place = place.lock().unwrap();
                    if place.is_none_or(|have| before(best, have)) { *place = Some(best); }
                    return Some(());
                }
                let part = match (reduce, stored) {
                    (0, _) => return keep(held, stored, kept.0, at, n),
                    (3, 0) => held.of::<u8>(n).iter().map(|x| u64::from(*x)).sum::<u64>() as f64,
                    (1 | 2, 8) => held.of::<f32>(n).iter().map(|x| f64::from(*x)).reduce(join)?,
                    (1 | 2, 9) => held.of::<f64>(n).iter().copied().reduce(join)?,
                    (1 | 2, 1..=7) => held.of::<i64>(n).iter().map(|x| *x as f64).reduce(join)?,
                    _ => return None,
                };
                here = Some(here.map_or(part, |x| join(x, part)));
                Some(())
            });
            if done.is_none() { *failed.lock().unwrap() = true; }
            if let Some(here) = here {
                let mut found = found.lock().unwrap();
                *found = Some(found.map_or(here, |x| match reduce { 1 => x.most(here), 2 => x.least(here), _ => x + here }));
            }
        });
        if *failed.lock().unwrap() { return ERR_DIMENSION; }
        if let Some((value, at)) = *place.lock().unwrap() {
            (*out.cast::<f64>(), *out.cast::<f64>().add(1)) = (value, at as f64);
            return OK;
        }
        if reduce != 0 {
            let Some(found) = *found.lock().unwrap() else { return ERR_DIMENSION };
            *out.cast::<f64>() = found;
        }
        OK
    })
}

/// The sum of a field as NumPy gives it.  In double precision: doubles in one pairwise sum, floats in pairwise sums of
/// its 8192-cell buffers; `own` adds floats in their own precision.
///
/// # Safety
/// `values` holds `cells` values of `kind` (4 or 8) bytes; `out` takes one.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_field_sum(values: *const u8, kind: u32, cells: usize, own: u32, out: *mut f64) -> i32 {
    guarded(|| {
        if out.is_null() || (cells > 0 && values.is_null()) { return ERR_NULL; }
        *out = match (cells, kind) {
            (0, _) => 0.0,
            (_, 8) => pairwise(std::slice::from_raw_parts(values.cast::<f64>(), cells)),
            (_, 4) if own != 0 => f64::from(pairwise(std::slice::from_raw_parts(values.cast::<f32>(), cells))),
            (_, 4) => {
                let mut held = Vec::with_capacity(8192);
                std::slice::from_raw_parts(values.cast::<f32>(), cells).chunks(8192).fold(0.0, |sum, block| {
                    held.clear();
                    held.extend(block.iter().map(|x| f64::from(*x)));
                    sum + pairwise(&held)
                })
            }
            _ => return ERR_DIMENSION,
        };
        OK
    })
}
