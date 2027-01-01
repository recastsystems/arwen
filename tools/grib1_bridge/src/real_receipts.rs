//! Masks and column geometry behind the start's hydrometeor receipt (gpuwm/ingest/real.py,
//! `_build_hrrr_hydrometeor_vertical_disposition`): which source samples WRF's column assembly keeps, which of them
//! reach a target, and the hashes and counts the receipt states.
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use base64::{engine::general_purpose::STANDARD, Engine};
use sha2::{Digest, Sha256};

use crate::{ERR_DIMENSION, ERR_NONFINITE, ERR_NULL, ERR_PANIC, OK};

fn guarded(body: impl FnOnce() -> i32) -> i32 { catch_unwind(AssertUnwindSafe(body)).unwrap_or(ERR_PANIC) }

/// An address the workers share; each writes only its own range.
#[derive(Clone, Copy)]
struct At<T>(*mut T);
unsafe impl<T> Send for At<T> {}
unsafe impl<T> Sync for At<T> {}
impl<T: Copy> At<T> {
    fn of(p: *const T) -> Self { At(p as *mut T) }
    #[inline(always)]
    fn get(self, i: usize) -> T { unsafe { *self.0.add(i) } }
    #[inline(always)]
    fn put(self, i: usize, value: T) { unsafe { *self.0.add(i) = value } }
}

/// A mask, a label or a field as the tests below read it.
#[derive(Clone, Copy)]
struct Values { bytes: At<u8>, kind: u32 }
impl Values {
    #[inline(always)]
    fn nonzero(self, i: usize) -> bool {
        unsafe {
            match self.kind {
                1 => *self.bytes.0.add(i) != 0,
                4 => *(self.bytes.0 as *const f32).add(i) != 0.0,
                _ => *(self.bytes.0 as *const f64).add(i) != 0.0,
            }
        }
    }
    /// The byte itself; only labels (`kind` 1) are compared with a code.
    #[inline(always)]
    fn byte(self, i: usize) -> u8 { self.bytes.get(i) }
}

/// Tests of one array: 0 nonzero, 1 equal to `code`, 2 nonzero and not `code`; of two: 3 both nonzero, 4 the first and
/// not the second, 5 either.
#[inline(always)]
fn test(op: u32, a: Values, b: Values, code: u8, i: usize) -> bool {
    match op {
        0 => a.nonzero(i),
        1 => a.byte(i) == code,
        2 => a.byte(i) != 0 && a.byte(i) != code,
        3 => a.nonzero(i) && b.nonzero(i),
        4 => a.nonzero(i) && !b.nonzero(i),
        _ => a.nonzero(i) || b.nonzero(i),
    }
}

fn readable(op: u32, a: *const u8, kind: u32, b: *const u8, other: u32) -> i32 {
    if op > 5 || !matches!(kind, 1 | 4 | 8) || (matches!(op, 1 | 2) && kind != 1)
        || (op >= 3 && !matches!(other, 1 | 4 | 8)) { return ERR_DIMENSION; }
    if a.is_null() || (op >= 3 && b.is_null()) { return ERR_NULL; }
    OK
}

/// A mask over whole arrays, written as bytes (`out_kind` 1) or as f32 zeros and ones (4).
///
/// # Safety
/// `a` and (for the two-array tests) `b` hold `length` values of their kinds, `out` `length` of its own; `out` may be
/// an operand of the same kind.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_mask(op: u32, a: *const u8, kind: u32, b: *const u8, other: u32, code: u8,
                                    out: *mut u8, out_kind: u32, length: usize, workers: usize) -> i32 {
    guarded(|| {
        if length == 0 { return OK; }
        let state = readable(op, a, kind, b, other);
        if state != OK { return state; }
        if out.is_null() { return ERR_NULL; }
        if !matches!(out_kind, 1 | 4) || workers == 0 { return ERR_DIMENSION; }
        let (a, b) = (Values { bytes: At::of(a), kind }, Values { bytes: At::of(b), kind: other });
        let (small, wide) = (At(out), At(out as *mut f32));
        crate::parallel::run_ranges(length, workers.min(length.div_ceil(65536)), |start, stop| for i in start..stop {
            let yes = test(op, a, b, code, i);
            if out_kind == 1 { small.put(i, u8::from(yes)) } else { wide.put(i, if yes { 1.0 } else { 0.0 }) }
        });
        OK
    })
}

/// Pack the same byte predicates as `test`. SSE2 compares each lane to zero or
/// the label, and movemask places lane zero in bit zero, the receipt's order.
///
/// # Safety
/// Each byte operand used by `op` holds sixteen cells starting at `i`.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
unsafe fn byte_mask16(op: u32, a: Values, b: Values, code: u8, i: usize) -> u16 {
    use std::arch::x86_64::{_mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8};
    let equal = |v, label: u8| _mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_set1_epi8(label as i8))) as u16;
    let x = _mm_loadu_si128(a.bytes.0.add(i).cast());
    match op {
        0 => !equal(x, 0),
        1 => equal(x, code),
        2 => !(equal(x, 0) | equal(x, code)),
        _ => {
            let y = _mm_loadu_si128(b.bytes.0.add(i).cast());
            let (left, right) = (!equal(x, 0), !equal(y, 0));
            match op {
                3 => left & right,
                4 => left & !right,
                _ => left | right,
            }
        }
    }
}

/// SHA-256 of a mask packed eight cells a byte (first cell in the lowest bit), its count and its first true cells.
///
/// # Safety
/// As [`gpuwm_mask`]; `digest` holds 32 bytes and `first` `limit` indices.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_mask_digest(op: u32, a: *const u8, kind: u32, b: *const u8, other: u32, code: u8,
                                           length: usize, digest: *mut u8, count: *mut u64, first: *mut u64,
                                           limit: usize) -> i32 {
    guarded(|| {
        if digest.is_null() || count.is_null() || (limit > 0 && first.is_null()) { return ERR_NULL; }
        if length > 0 {
            let state = readable(op, a, kind, b, other);
            if state != OK { return state; }
        }
        let (a, b) = (Values { bytes: At::of(a), kind }, Values { bytes: At::of(b), kind: other });
        let mut hash = Sha256::new();
        let mut packed = [0u8; 8192];
        let mut total = 0u64;
        let mut at = 0usize;
        while at < length {
            let stop = (at + packed.len() * 8).min(length);
            let bytes = (stop - at).div_ceil(8);
            packed[..bytes].fill(0);
            let tail = at;
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            let tail = if kind == 1 && (op < 3 || other == 1) {
                let mut i = at;
                while stop - i >= 16 {
                    let bits = byte_mask16(op, a, b, code, i);
                    let offset = (i - at) / 8;
                    packed[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
                    // Enumerate only as many examples as the caller requested.
                    let mut slot = total as usize;
                    let mut remaining = bits;
                    while slot < limit && remaining != 0 {
                        *first.add(slot) = (i + remaining.trailing_zeros() as usize) as u64;
                        remaining &= remaining - 1;
                        slot += 1;
                    }
                    total += u64::from(bits.count_ones());
                    i += 16;
                }
                i
            } else {
                tail
            };
            for i in tail..stop {
                if test(op, a, b, code, i) {
                    packed[(i - at) / 8] |= 1 << ((i - at) % 8);
                    if (total as usize) < limit { *first.add(total as usize) = i as u64; }
                    total += 1;
                }
            }
            hash.update(&packed[..bytes]);
            at = stop;
        }
        *count = total;
        std::slice::from_raw_parts_mut(digest, 32).copy_from_slice(&hash.finalize());
        OK
    })
}

/// Whether any level of a column is not zero.
///
/// # Safety
/// `field` holds levels*columns f32 values, `out` `columns` bytes.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_column_any_f32(field: *const f32, levels: usize, columns: usize, out: *mut u8,
                                              workers: usize) -> i32 {
    guarded(|| {
        if columns == 0 { return OK; }
        if (field.is_null() && levels > 0) || out.is_null() { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let (field, out) = (At::of(field), At(out));
        crate::parallel::run_ranges(columns, workers.min(columns.div_ceil(4096)), |start, stop| {
            for c in start..stop { out.put(c, 0); }
            for k in 0..levels {
                for c in start..stop {
                    if field.get(k * columns + c) != 0.0 { out.put(c, 1); }
                }
            }
        });
        OK
    })
}

/// WRF's column assembly in f32 pressures, and which assembled samples reach a target.
///
/// `class` receives 0 (assembled, no target), 1 (reaches one), 2 (left out for the surface) or 3 (left out for lying
/// too close); `tie` marks the active samples whose support hangs on how a kernel rounds a logarithm.  Returns
/// ERR_NONFINITE for a column the reference refuses (a pressure that does not fall with height, or no level above the
/// surface).
///
/// # Safety
/// `source`, `active`, `class` and `tie` hold levels*columns values, `target` targets*columns, the rest `columns`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_real_hydrometeor_geometry(
    source: *const f32, surface: *const f32, target: *const f32, active: *const u8, levels: usize, targets: usize,
    columns: usize, force: usize, zap: f32, tie_band: f64, first_above: *mut i32, next: *mut i32, class: *mut u8,
    tie: *mut u8, workers: usize) -> i32 {
    guarded(|| {
        if levels == 0 || targets == 0 || workers == 0 || force > targets { return ERR_DIMENSION; }
        if columns == 0 { return OK; }
        if source.is_null() || surface.is_null() || target.is_null() || active.is_null() || first_above.is_null()
            || next.is_null() || class.is_null() || tie.is_null() { return ERR_NULL; }
        let (p, ps, t, active) = (At::of(source), At::of(surface), At::of(target), At::of(active));
        let (first_out, next_out, class, tie) = (At(first_above), At(next), At(class), At(tie));
        let bad = AtomicU8::new(0);
        let shrink = 1.0 - tie_band;
        crate::parallel::run_ranges(columns, workers.min(columns.div_ceil(512)), |start, stop| {
            let mut pd = vec![0.0f32; levels];
            let mut goal = vec![0.0f32; targets];
            let mut kind = vec![0u8; levels];
            let mut below = vec![0.0f32; levels];
            for c in start..stop {
                for (k, value) in pd.iter_mut().enumerate() { *value = p.get(k * columns + c); }
                for (k, value) in goal.iter_mut().enumerate() { *value = t.get(k * columns + c); }
                let ground = ps.get(c);
                let falls = |values: &[f32]| values.windows(2).all(|pair| pair[1] - pair[0] < 0.0);
                let above = pd.iter().position(|&value| value < ground);
                let (true, true, Some(first)) = (falls(&pd), falls(&goal), above) else {
                    bad.store(1, Ordering::Relaxed);
                    return;
                };
                let knext = if force == 0 { first } else {
                    (first..levels).find(|&k| pd[k] <= goal[force - 1]).unwrap_or(first)
                };
                first_out.put(c, first as i32);
                next_out.put(c, knext as i32);
                let mut last = ground;
                for k in 0..levels {
                    let here = pd[k];
                    kind[k] = if first > 0 {
                        if k < first { if k == first - 1 && here - ground < zap { 3 } else { 0 } }
                        else if k < knext { 2 }
                        else if k == knext && ground - here < zap { 3 } else { 0 }
                    } else if k < knext { 2 }
                    else if last - here < zap && k + 1 < levels { 3 }
                    else { last = here; 0 };
                }
                let mut neighbour = f32::INFINITY;
                for k in 0..levels {
                    if first == k { neighbour = ground; }
                    below[k] = neighbour;
                    if kind[k] == 0 { neighbour = pd[k]; }
                }
                let mut neighbour = 0.0f32;
                for k in (0..levels).rev() {
                    let mut tied = false;
                    if active.get(k * columns + c) != 0 && kind[k] == 0 {
                        let (lower, upper) = (below[k] as f64, neighbour as f64);
                        let (low, high) = ((upper / shrink) as f32, (lower * shrink) as f32);
                        if goal.iter().any(|&g| g > low && g < high) {
                            kind[k] = 1;
                        } else {
                            let (low, high) = ((upper * shrink) as f32, (lower / shrink) as f32);
                            tied = goal.iter().any(|&g| g >= low && g <= high && g != neighbour && g != below[k]);
                        }
                    }
                    tie.put(k * columns + c, u8::from(tied));
                    if kind[k] <= 1 { neighbour = pd[k]; }
                    if first == k { neighbour = ground; }
                }
                for (k, &value) in kind.iter().enumerate() { class.put(k * columns + c, value); }
            }
        });
        if bad.load(Ordering::Relaxed) != 0 { ERR_NONFINITE } else { OK }
    })
}

/// The receipt's class of every sample of one species, in WRF's level order and in the file's.
///
/// 1 reaches a target; 2 and 3 as assembled; 4 at or under the surface; 5 above the highest target; 6 no target.
///
/// # Safety
/// `raw` (levels in the file's order), `support`, `class`, `source`, `labels` and `raw_labels` hold levels*columns
/// values, `target` targets*columns, `surface` `columns`; `order` `levels`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_real_hydrometeor_labels(
    raw: *const f32, order: *const i32, support: *const u8, class: *const u8, source: *const f32,
    surface: *const f32, target: *const f32, levels: usize, targets: usize, columns: usize, labels: *mut u8,
    raw_labels: *mut u8, workers: usize) -> i32 {
    guarded(|| {
        if levels == 0 || targets == 0 || workers == 0 { return ERR_DIMENSION; }
        if columns == 0 { return OK; }
        if raw.is_null() || order.is_null() || support.is_null() || class.is_null() || source.is_null()
            || surface.is_null() || target.is_null() || labels.is_null() || raw_labels.is_null() { return ERR_NULL; }
        let order: Vec<usize> = (0..levels).map(|k| *order.add(k) as usize).collect();
        if order.iter().any(|&k| k >= levels) { return ERR_DIMENSION; }
        let (raw, support, class, p, ps, t) =
            (At::of(raw), At::of(support), At::of(class), At::of(source), At::of(surface), At::of(target));
        let (labels, raw_labels, order) = (At(labels), At(raw_labels), &order[..]);
        crate::parallel::run_ranges(columns, workers.min(columns.div_ceil(4096)), |start, stop| {
            let top: Vec<f32> = (start..stop).map(|c| (0..targets).map(|k| t.get(k * columns + c))
                .fold(f32::INFINITY, |a, b| if b < a { b } else { a })).collect();
            for (k, &from) in order.iter().enumerate() {
                for c in start..stop {
                    let here = k * columns + c;
                    let code = if raw.get(from * columns + c) == 0.0 { 0 }
                        else if support.get(here) != 0 { 1 }
                        else if class.get(here) >= 2 { class.get(here) }
                        else if p.get(here) < top[c - start] { 5 }
                        else if p.get(here) >= ps.get(c) { 4 }
                        else { 6 };
                    labels.put(here, code);
                    raw_labels.put(from * columns + c, code);
                }
            }
        });
        OK
    })
}

/// Where the pressure geometry and the operator disagree about an active sample, in the file's level order.
///
/// `counts`: active, tied, tied and supported, disagreeing, geometry alone, operator alone.  ERR_NONFINITE for a
/// sample whose assembly class is none of the four.
///
/// # Safety
/// The four masks and `out` hold levels*columns bytes, `order` `levels` values, `counts` six.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_real_hydrometeor_crosscheck(
    active: *const u8, tie: *const u8, class: *const u8, support: *const u8, order: *const i32, levels: usize,
    columns: usize, out: *mut u8, counts: *mut u64, workers: usize) -> i32 {
    guarded(|| {
        if workers == 0 { return ERR_DIMENSION; }
        if [active, tie, class, support, out as *const u8].iter().any(|p| p.is_null()) || order.is_null()
            || counts.is_null() { return ERR_NULL; }
        let order: Vec<usize> = (0..levels).map(|k| *order.add(k) as usize).collect();
        if order.iter().any(|&k| k >= levels) { return ERR_DIMENSION; }
        let (active, tie, class, support, out) =
            (At::of(active), At::of(tie), At::of(class), At::of(support), At(out));
        let totals: [AtomicU64; 6] = Default::default();
        let unknown = AtomicU8::new(0);
        let (totals_ref, unknown_ref, order) = (&totals, &unknown, &order[..]);
        crate::parallel::run_ranges(levels, workers, |start, stop| {
            let mut n = [0u64; 6];
            for (k, &to) in order.iter().enumerate().take(stop).skip(start) {
                for c in 0..columns {
                    let here = k * columns + c;
                    let on = active.get(here) != 0;
                    let (tied, used) = (on && tie.get(here) != 0, support.get(here) != 0);
                    let predicted = class.get(here) == 1;
                    if class.get(here) > 3 { unknown_ref.store(1, Ordering::Relaxed); }
                    let differs = on && !tied && predicted != used;
                    n[0] += u64::from(on);
                    n[1] += u64::from(tied);
                    n[2] += u64::from(tied && used);
                    n[3] += u64::from(differs);
                    n[4] += u64::from(differs && predicted);
                    n[5] += u64::from(differs && used);
                    out.put(to * columns + c, u8::from(differs));
                }
            }
            for (total, value) in totals_ref.iter().zip(n) { total.fetch_add(value, Ordering::Relaxed); }
        });
        for (i, total) in totals.iter().enumerate() { *counts.add(i) = total.load(Ordering::Relaxed); }
        if unknown.load(Ordering::Relaxed) != 0 { ERR_NONFINITE } else { OK }
    })
}

/// Encode the source-order labels or packed support as the text bound into the receipt.
///
/// # Safety
/// `src` holds `n` bytes, `out` and `size` are writable. On success, pass the returned
/// pair exactly once to `gpuwm_hrrr_labels_free`; the caller owns no other storage.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_hrrr_labels_encode(
    src: *const u8, n: usize, out: *mut *mut u8, size: *mut usize) -> i32 {
    guarded(|| {
        if src.is_null() || out.is_null() || size.is_null() { return ERR_NULL; }
        if n > isize::MAX as usize { return ERR_DIMENSION; }
        let data = std::slice::from_raw_parts(src, n);
        let text = STANDARD.encode(crate::receipt_deflate::encode(data)).into_bytes().into_boxed_slice();
        *size = text.len();
        *out = Box::into_raw(text) as *mut u8;
        OK
    })
}

/// # Safety
/// The buffer must be the live result of `gpuwm_hrrr_labels_encode`, of length `size`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_hrrr_labels_free(out: *mut u8, size: usize) -> i32 {
    if out.is_null() { return ERR_NULL; }
    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(out, size)));
    OK
}

/// Inflate exactly one stream. Extra bytes, a short stream or a second member fail the length check.
///
/// # Safety
/// `text` holds `len` bytes. `out` holds `n` writable bytes separate from the input.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_hrrr_labels_decode(
    text: *const u8, len: usize, out: *mut u8, n: usize) -> i32 {
    use miniz_oxide::inflate::core::{decompress, inflate_flags::*, DecompressorOxide};
    use miniz_oxide::inflate::TINFLStatus;
    const BAD_BASE64: i32 = 8;
    const BAD_ZLIB: i32 = 9;
    guarded(|| {
        if text.is_null() || out.is_null() { return ERR_NULL; }
        if n > isize::MAX as usize || len > isize::MAX as usize { return ERR_DIMENSION; }
        let Ok(input) = STANDARD.decode(std::slice::from_raw_parts(text, len)) else { return BAD_BASE64; };
        let mut state = DecompressorOxide::new();
        let flags = TINFL_FLAG_PARSE_ZLIB_HEADER | TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF;
        let (status, read, written) = decompress(&mut state, &input, std::slice::from_raw_parts_mut(out, n), 0, flags);
        match status {
            TINFLStatus::Done if written == n && read == input.len() => OK,
            TINFLStatus::Failed | TINFLStatus::Adler32Mismatch => BAD_ZLIB,
            _ => ERR_DIMENSION,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scalar predicate, including its first-true order and zero padding,
    /// is the byte contract for every size of vector and SHA input block.
    fn check_digest(op: u32, a: &[u8], b: *const u8, other: u32, code: u8, limit: usize) {
        let left = Values { bytes: At::of(a.as_ptr()), kind: 1 };
        let right = Values { bytes: At::of(b), kind: other };
        let mut expected = vec![0u8; a.len().div_ceil(8)];
        let mut indices = vec![u64::MAX; limit + 1];
        let mut matches = 0;
        for i in 0..a.len() {
            if test(op, left, right, code, i) {
                expected[i / 8] |= 1 << (i % 8);
                if matches < limit { indices[matches] = i as u64; }
                matches += 1;
            }
        }
        let mut digest = [0u8; 32];
        let mut total = 0;
        let mut found = vec![u64::MAX; limit + 1];
        let first = if limit == 0 { std::ptr::null_mut() } else { found.as_mut_ptr() };
        let status = unsafe {
            gpuwm_mask_digest(op, a.as_ptr(), 1, b, other, code, a.len(),
                              digest.as_mut_ptr(), &mut total, first, limit)
        };
        assert_eq!(status, OK);
        assert_eq!(digest.as_slice(), Sha256::digest(&expected).as_slice());
        assert_eq!(total as usize, matches);
        assert_eq!(found, indices);
    }

    #[test]
    fn byte_digest_matches_scalar_across_lanes_blocks_and_tails() {
        let a: Vec<u8> = (0..66_000).map(|i| [0, 1, 0, 255, 2, 128, 6][i % 7]).collect();
        let b: Vec<u8> = (0..66_000).map(|i| [1, 0, 0, 4, 127][i % 5]).collect();
        for n in [0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 65535, 65536, 65537, 65579] {
            for limit in [0, 1, 19] {
                for op in 0..=5 {
                    // Unaligned sources, with no second input on unary operations.
                    let rhs = if op < 3 { std::ptr::null() } else { b[3..].as_ptr() };
                    check_digest(op, &a[1..1 + n], rhs, 1, 255, limit);
                }
            }
        }
    }

    #[test]
    fn byte_digest_keeps_sparse_examples_and_mixed_input_fallback() {
        let mut a = vec![0; 65585];
        for i in [4, 65535, 65536, 65553, 65584] { a[i] = 6; }
        for code in [0, 1, 6] {
            for op in [1, 2] {
                check_digest(op, &a, std::ptr::null(), 0, code, 8);
            }
        }
        let b: Vec<f32> = (0..a.len()).map(|i| [0.0, 1.0, -0.0, -2.0][i % 4]).collect();
        for op in 3..=5 {
            check_digest(op, &a, b.as_ptr().cast(), 4, 0, 9);
        }
    }
}
