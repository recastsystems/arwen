//! Fields formed from other fields while a file is written: a postfix formula over words that lie in files.
//!
//! The caller (gpuwm-hex, `hexcore.field_words`) writes a formula once, in the terms of an array; it arrives here as
//! places (a file, an offset, a step in words along every axis of the result) and a program, and is computed on every
//! core into binary32. Types are carried as NumPy carries them, so a formula that ran there gives the same words
//! here: two binary32 values give binary32, a binary64 one makes the result binary64, a plain number takes the type
//! of what it meets, and powers and distances are the C library's `pow`, `powf`, `hypot`, `hypotf`.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Words of one field: where the first is, and the step to the next along every axis of the result (0: the same word)
/// and, last, along the summed axis where there is one.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Place {
    pub filename: PathBuf,
    #[serde(default)]
    pub offset: Option<u64>,
    pub dtype: String,
    pub steps: Vec<usize>,
}

/// `"w3"` is the third place; numbers are themselves; everything else is an operation (see [`apply`]).
#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(untagged)]
pub enum Token {
    Number(f64),
    Name(String),
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Formula {
    pub words: Vec<Place>,
    pub program: Vec<Token>,
    /// Extent of an axis the result is summed over, first to last; 0: none.
    #[serde(default)]
    pub sum: usize,
}

/// Values computed at a time.
const STRIP: usize = 1024;

#[derive(Clone, Debug)]
enum Value {
    Number(f64),
    Single(Vec<f32>),
    Double(Vec<f64>),
    Truth(Vec<bool>),
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Type {
    F4,
    F8,
    I4,
    U1,
}

impl Type {
    fn of(name: &str) -> Result<Self, String> {
        Ok(match name {
            "f4" => Type::F4,
            "f8" => Type::F8,
            "i4" => Type::I4,
            "u1" => Type::U1,
            other => return Err(format!("a formula takes f4, f8, i4 or u1 words, not {other}")),
        })
    }
    fn size(self) -> usize {
        match self {
            Type::F4 | Type::I4 => 4,
            Type::F8 => 8,
            Type::U1 => 1,
        }
    }
}

enum Op {
    Load(usize),
    Number(f64),
    Two(Two),
    Double,
    Single,
    Negate,
    Where,
}

#[derive(Clone, Copy)]
enum Two {
    Add,
    Subtract,
    Multiply,
    Divide,
    Power,
    Hypot,
    Larger,
    Smaller,
    Greater,
    GreaterEqual,
    Less,
    LessEqual,
}

fn compile(formula: &Formula) -> Result<Vec<Op>, String> {
    let mut depth = 0usize;
    let mut ops = Vec::new();
    for token in &formula.program {
        let (op, takes) = match token {
            Token::Number(x) => (Op::Number(*x), 0),
            Token::Name(name) => match name.as_str() {
                "+" => (Op::Two(Two::Add), 2),
                "-" => (Op::Two(Two::Subtract), 2),
                "*" => (Op::Two(Two::Multiply), 2),
                "/" => (Op::Two(Two::Divide), 2),
                "pow" => (Op::Two(Two::Power), 2),
                "hypot" => (Op::Two(Two::Hypot), 2),
                "max" => (Op::Two(Two::Larger), 2),
                "min" => (Op::Two(Two::Smaller), 2),
                ">" => (Op::Two(Two::Greater), 2),
                ">=" => (Op::Two(Two::GreaterEqual), 2),
                "<" => (Op::Two(Two::Less), 2),
                "<=" => (Op::Two(Two::LessEqual), 2),
                "f8" => (Op::Double, 1),
                "f4" => (Op::Single, 1),
                "neg" => (Op::Negate, 1),
                "where" => (Op::Where, 3),
                other => match other.strip_prefix('w').and_then(|n| n.parse::<usize>().ok()) {
                    Some(n) if n < formula.words.len() => (Op::Load(n), 0),
                    _ => return Err(format!("a formula has no operation {other:?}")),
                },
            },
        };
        if depth < takes {
            return Err("a formula's operation lacks its operands".into());
        }
        depth = depth - takes + 1;
        ops.push(op);
    }
    if depth != 1 {
        return Err(format!("a formula leaves {depth} values, not one"));
    }
    Ok(ops)
}

fn doubles(v: Value, n: usize) -> Vec<f64> {
    match v {
        Value::Number(x) => vec![x; n],
        Value::Single(v) => v.into_iter().map(f64::from).collect(),
        Value::Double(v) => v,
        Value::Truth(v) => v.into_iter().map(|x| x as u8 as f64).collect(),
    }
}

fn singles(v: Value, n: usize) -> Vec<f32> {
    match v {
        Value::Number(x) => vec![x as f32; n],
        Value::Single(v) => v,
        Value::Double(v) => v.into_iter().map(|x| x as f32).collect(),
        Value::Truth(v) => v.into_iter().map(|x| x as u8 as f32).collect(),
    }
}

macro_rules! arithmetic {
    ($op:expr, $a:expr, $b:expr, $wrap:path, $t:ty) => {{
        let (mut a, b) = ($a, $b);
        macro_rules! each {
            ($f:expr) => {{
                for (x, y) in a.iter_mut().zip(&b) {
                    *x = $f(*x, *y);
                }
                $wrap(a)
            }};
        }
        macro_rules! test {
            ($f:expr) => {
                Value::Truth(a.iter().zip(&b).map($f).collect())
            };
        }
        match $op {
            Two::Add => each!(|x: $t, y: $t| x + y),
            Two::Subtract => each!(|x: $t, y: $t| x - y),
            Two::Multiply => each!(|x: $t, y: $t| x * y),
            Two::Divide => each!(|x: $t, y: $t| x / y),
            // NumPy squares and takes roots where the power is the plain number 2 or 0.5; that is told apart below.
            Two::Power => each!(|x: $t, y: $t| x.powf(y)),
            Two::Hypot => each!(|x: $t, y: $t| x.hypot(y)),
            Two::Larger => each!(|x: $t, y: $t| if x >= y || x.is_nan() { x } else { y }),
            Two::Smaller => each!(|x: $t, y: $t| if x <= y || x.is_nan() { x } else { y }),
            Two::Greater => test!(|(x, y)| x > y),
            Two::GreaterEqual => test!(|(x, y)| x >= y),
            Two::Less => test!(|(x, y)| x < y),
            Two::LessEqual => test!(|(x, y)| x <= y),
        }
    }};
}

fn apply(op: Two, a: Value, b: Value, n: usize) -> Value {
    if let (Value::Number(x), Value::Number(y)) = (&a, &b) {
        let out = arithmetic!(op, vec![*x], vec![*y], Value::Double, f64);
        return match out {
            Value::Double(v) => Value::Number(v[0]),
            Value::Truth(v) => Value::Truth(vec![v[0]; n]),
            other => other,
        };
    }
    if let (Two::Power, Value::Number(p)) = (op, &b) {
        if *p == 2.0 || *p == 0.5 {
            let root = *p == 0.5;
            return match a {
                Value::Single(v) => Value::Single(v.into_iter().map(|x| if root { x.sqrt() } else { x * x }).collect()),
                other => Value::Double(doubles(other, n).into_iter().map(|x| if root { x.sqrt() } else { x * x }).collect()),
            };
        }
    }
    let single = |v: &Value| matches!(v, Value::Single(_) | Value::Number(_));
    if single(&a) && single(&b) {
        arithmetic!(op, singles(a, n), singles(b, n), Value::Single, f32)
    } else {
        arithmetic!(op, doubles(a, n), doubles(b, n), Value::Double, f64)
    }
}

fn load(raw: &[u8], ty: Type, first: usize, step: usize, n: usize) -> Value {
    macro_rules! words {
        ($t:ty, $wrap:path, $to:ty) => {{
            const SIZE: usize = std::mem::size_of::<$t>();
            let raw = &raw[first * SIZE..];
            if step == 1 {
                $wrap(raw[..n * SIZE].chunks_exact(SIZE).map(|w| <$t>::from_ne_bytes(w.try_into().unwrap()) as $to).collect())
            } else {
                $wrap((0..n).map(|i| {
                    let at = i * step * SIZE;
                    <$t>::from_ne_bytes(raw[at..at + SIZE].try_into().unwrap()) as $to
                }).collect())
            }
        }};
    }
    match ty {
        Type::F4 => words!(f32, Value::Single, f32),
        Type::F8 => words!(f64, Value::Double, f64),
        Type::I4 => words!(i32, Value::Double, f64),
        Type::U1 => words!(u8, Value::Single, f32),
    }
}

struct Cells(*mut f32);
unsafe impl Sync for Cells {}

/// Bytes the words of place `at` reach over, for a result of `shape`.
pub fn reach(formula: &Formula, at: usize, shape: &[usize]) -> Result<usize, String> {
    let place = &formula.words[at];
    let axes = shape.len() + usize::from(formula.sum > 0);
    if place.steps.len() != axes {
        return Err(format!("a formula's words have {} steps for {axes} axes", place.steps.len()));
    }
    let extents = shape.iter().copied().chain((formula.sum > 0).then_some(formula.sum));
    let last = extents.zip(&place.steps).try_fold(0usize, |sum, (n, s)| {
        n.saturating_sub(1).checked_mul(*s).and_then(|x| sum.checked_add(x))
    });
    last.and_then(|n| n.checked_add(1)).and_then(|n| n.checked_mul(Type::of(&place.dtype).ok()?.size()))
        .ok_or_else(|| format!("a formula's {} words overflow", place.dtype))
}

/// The formula's values, row-major over `shape`. `raws` are the places' words, each at least [`reach`] bytes.
pub fn evaluate(formula: &Formula, raws: &[&[u8]], shape: &[usize]) -> Result<Vec<f32>, String> {
    let ops = compile(formula)?;
    if raws.len() != formula.words.len() || shape.len() > 2 {
        return Err("a formula fills one or two axes, from every place it names".into());
    }
    let mut types = Vec::new();
    for (at, raw) in raws.iter().enumerate() {
        if raw.len() < reach(formula, at, shape)? {
            return Err(format!("a formula's place {at} ends early"));
        }
        types.push(Type::of(&formula.words[at].dtype)?);
    }
    let total: usize = shape.iter().product();
    let mut out = vec![0f32; total];
    if total == 0 {
        return Ok(out);
    }
    let (rows, columns) = if shape.len() == 2 { (shape[0], shape[1]) } else { (1, total) };
    let steps: Vec<(usize, usize, usize)> = formula.words.iter().map(|w| {
        let (r, c) = if shape.len() == 2 { (w.steps[0], w.steps[1]) } else { (0, w.steps.first().copied().unwrap_or(0)) };
        (r, c, if formula.sum > 0 { *w.steps.last().unwrap() } else { 0 })
    }).collect();
    // Strips run along the axis on which most fields' words are neighbours; a strip is one job with all it crosses.
    let near = |pick: fn(&(usize, usize, usize)) -> usize| steps.iter().filter(|s| pick(s) == 1).count();
    let by_rows = shape.len() == 2 && near(|s| s.0) > near(|s| s.1);
    let (along, across) = if by_rows { (rows, columns) } else { (columns, rows) };
    let cells = Cells(out.as_mut_ptr());
    let jobs: Vec<(usize, usize)> = if across == 1 || by_rows {
        (0..along.div_ceil(STRIP)).map(|j| (j * STRIP, 0)).collect()
    } else {
        (0..across).flat_map(|a| (0..along.div_ceil(STRIP)).map(move |j| (j * STRIP, a))).collect()
    };
    jobs.par_iter().for_each(|&(from, at)| {
        let cells = &cells;
        let n = STRIP.min(along - from);
        let crossed = if by_rows { 0..across } else { at..at + 1 };
        for other in crossed {
            let strip = |k: usize| -> Value {
                let mut stack: Vec<Value> = Vec::with_capacity(6);
                for op in &ops {
                    let value = match op {
                        Op::Number(x) => Value::Number(*x),
                        Op::Load(w) => {
                            let (r, c, s) = steps[*w];
                            let (step, cross) = if by_rows { (r, c) } else { (c, r) };
                            load(raws[*w], types[*w], from * step + other * cross + k * s, step, n)
                        }
                        Op::Two(two) => {
                            let b = stack.pop().unwrap();
                            let a = stack.pop().unwrap();
                            apply(*two, a, b, n)
                        }
                        Op::Double => Value::Double(doubles(stack.pop().unwrap(), n)),
                        Op::Single => Value::Single(singles(stack.pop().unwrap(), n)),
                        Op::Negate => match stack.pop().unwrap() {
                            Value::Number(x) => Value::Number(-x),
                            Value::Single(v) => Value::Single(v.into_iter().map(|x| -x).collect()),
                            v => Value::Double(doubles(v, n).into_iter().map(|x| -x).collect()),
                        },
                        Op::Where => {
                            let no = stack.pop().unwrap();
                            let yes = stack.pop().unwrap();
                            let test = match stack.pop().unwrap() {
                                Value::Truth(v) => v,
                                v => doubles(v, n).into_iter().map(|x| x != 0.0).collect(),
                            };
                            let single = |v: &Value| matches!(v, Value::Single(_) | Value::Number(_));
                            if single(&yes) && single(&no) && !matches!((&yes, &no), (Value::Number(_), Value::Number(_))) {
                                let (yes, no) = (singles(yes, n), singles(no, n));
                                Value::Single((0..n).map(|i| if test[i] { yes[i] } else { no[i] }).collect())
                            } else {
                                let (yes, no) = (doubles(yes, n), doubles(no, n));
                                Value::Double((0..n).map(|i| if test[i] { yes[i] } else { no[i] }).collect())
                            }
                        }
                    };
                    stack.push(value);
                }
                stack.pop().unwrap()
            };
            let mut value = strip(0);
            for k in 1..formula.sum {
                value = apply(Two::Add, value, strip(k), n);
            }
            let value = singles(value, n);
            for (i, x) in value.into_iter().enumerate() {
                let to = if by_rows { (from + i) * columns + other } else { other * columns + from + i };
                // Every job fills cells of its own: `from..from + n` along the strips, times what it crosses.
                unsafe { *cells.0.add(to) = x };
            }
        }
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn place(dtype: &str, steps: &[usize]) -> Place {
        Place { filename: PathBuf::new(), offset: None, dtype: dtype.into(), steps: steps.to_vec() }
    }
    fn program(text: &str) -> Vec<Token> {
        text.split(' ').map(|t| t.parse().map(Token::Number).unwrap_or_else(|_| Token::Name(t.into()))).collect()
    }

    #[test]
    fn layers_by_cells_become_cells_by_layers_with_numpys_types() {
        let (levels, cells) = (5usize, 3001usize);
        let theta: Vec<f32> = (0..levels * cells).map(|i| 250.0 + (i % 97) as f32 * 0.7).collect();
        let deep: Vec<f64> = (0..levels * cells).map(|i| 0.001 * (i % 13) as f64).collect();
        let raw = |v: &[f32]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
        let (a, b) = (raw(&theta), deep.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>());
        let formula = Formula {
            words: vec![place("f4", &[1, cells]), place("f8", &[1, cells])],
            program: program("w0 300 / 0.2857 pow w1 1 + /"),
            sum: 0,
        };
        let out = evaluate(&formula, &[&a, &b], &[cells, levels]).unwrap();
        for c in 0..cells {
            for l in 0..levels {
                let i = l * cells + c;
                let single = (theta[i] / 300f32).powf(0.2857f64 as f32);
                assert_eq!(out[c * levels + l], (f64::from(single) / (deep[i] + 1.0)) as f32, "{c} {l}");
            }
        }
        let total = Formula { words: vec![place("f4", &[1, cells])], program: program("w0 f8 0.5 *"), sum: levels };
        let out = evaluate(&total, &[&a], &[cells]).unwrap();
        for c in 0..cells {
            assert_eq!(out[c], (0..levels).map(|l| f64::from(theta[l * cells + c]) * 0.5).sum::<f64>() as f32);
        }
    }

    #[test]
    fn a_guarded_ratio_and_what_is_refused() {
        let raw: Vec<u8> = [0f32, 3.0, f32::NAN].iter().flat_map(|x| x.to_ne_bytes()).collect();
        let guarded = |text: &str| Formula { words: vec![place("f4", &[1])], program: program(text), sum: 0 };
        let out = evaluate(&guarded("w0 0 > 6 w0 0 > w0 1 where / 1 where"), &[&raw], &[3]).unwrap();
        assert_eq!(out, [1.0, 2.0, 1.0]);
        assert!(evaluate(&guarded("w0 0 max"), &[&raw], &[3]).unwrap()[2].is_nan());
        for wrong in ["w0 +", "w0 w0", "w1", "w0 sin"] {
            assert!(evaluate(&guarded(wrong), &[&raw], &[3]).is_err(), "{wrong}");
        }
        assert!(evaluate(&guarded("w0"), &[&raw], &[4]).is_err());
    }
}
