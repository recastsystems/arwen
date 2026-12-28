//! Missing values: which elements equal a fill or missing value, or lie outside the valid range. The tests are the
//! ones netCDF4-python makes, over all cores.

use super::slab::{cores, parallel};
use crate::types::NcType;
use std::sync::atomic::{AtomicU64, Ordering};

/// Elements one worker looks at in one go.
const PART: usize = 1 << 18;

pub(crate) struct Rules<'a> {
    /// Values (native bytes, one element each) that count as missing.
    pub equal: &'a [u8],
    pub not_a_number: bool,
    pub low: Option<&'a [u8]>,
    pub high: Option<&'a [u8]>,
}

trait Element: Copy + PartialEq + PartialOrd + Sync {
    fn read(b: &[u8]) -> Self;
    fn nan(self) -> bool {
        false
    }
}

macro_rules! element {
    ($($t:ty),*) => {$(impl Element for $t {
        fn read(b: &[u8]) -> Self { <$t>::from_ne_bytes(b.try_into().unwrap()) }
    })*};
}
element!(i8, u8, i16, u16, i32, u32, i64, u64);
impl Element for f32 {
    fn read(b: &[u8]) -> Self {
        f32::from_ne_bytes(b.try_into().unwrap())
    }
    fn nan(self) -> bool {
        self.is_nan()
    }
}
impl Element for f64 {
    fn read(b: &[u8]) -> Self {
        f64::from_ne_bytes(b.try_into().unwrap())
    }
    fn nan(self) -> bool {
        self.is_nan()
    }
}

struct Mask(*mut u8);
unsafe impl Sync for Mask {}

/// Set `mask` (one byte per element, zero on entry) where a rule holds; returns how many elements it holds for and,
/// for each value of `equal`, whether it occurs.
///
/// # Safety
/// `data` must hold `n` elements of `ty`, aligned or not; `mask` must have room for `n` bytes.
pub(crate) unsafe fn mark(ty: NcType, data: *const u8, n: usize, rules: &Rules<'_>, mask: *mut u8, found: &mut [u8]) -> u64 {
    match ty {
        NcType::Byte => unsafe { of::<i8>(data, n, rules, mask, found) },
        NcType::Char | NcType::UByte => unsafe { of::<u8>(data, n, rules, mask, found) },
        NcType::Short => unsafe { of::<i16>(data, n, rules, mask, found) },
        NcType::UShort => unsafe { of::<u16>(data, n, rules, mask, found) },
        NcType::Int => unsafe { of::<i32>(data, n, rules, mask, found) },
        NcType::UInt => unsafe { of::<u32>(data, n, rules, mask, found) },
        NcType::Int64 => unsafe { of::<i64>(data, n, rules, mask, found) },
        NcType::UInt64 => unsafe { of::<u64>(data, n, rules, mask, found) },
        NcType::Float => unsafe { of::<f32>(data, n, rules, mask, found) },
        NcType::Double => unsafe { of::<f64>(data, n, rules, mask, found) },
    }
}

unsafe fn of<T: Element>(data: *const u8, n: usize, rules: &Rules<'_>, mask: *mut u8, found: &mut [u8]) -> u64 {
    let size = std::mem::size_of::<T>();
    let equal: Vec<T> = rules.equal.chunks_exact(size).map(T::read).collect();
    let low = rules.low.map(T::read);
    let high = rules.high.map(T::read);
    let data = Mask(data as *mut u8);
    let mask = Mask(mask);
    let total = AtomicU64::new(0);
    let seen = AtomicU64::new(0);
    let threads = if n < 2 * PART { 1 } else { cores() };
    let _ = parallel(n.div_ceil(PART), threads, |part, _: &mut ()| {
        let (data, mask) = (&data, &mask);
        let from = part * PART;
        let len = PART.min(n - from);
        let value = |i: usize| unsafe { (data.0.add((from + i) * size) as *const T).read_unaligned() };
        let hit = |v: T| {
            equal.iter().any(|&e| v == e)
                || (rules.not_a_number && v.nan())
                || low.is_some_and(|l| v < l)
                || high.is_some_and(|h| v > h)
        };
        // Most fields have nothing missing: look first, write only when something is.
        let mut any = false;
        for i in 0..len {
            any |= hit(value(i));
        }
        if !any {
            return Ok(());
        }
        let mut count = 0u64;
        for i in 0..len {
            let v = value(i);
            if hit(v) {
                unsafe { *mask.0.add(from + i) = 1 };
                count += 1;
                for (k, &e) in equal.iter().enumerate().take(64) {
                    if v == e {
                        seen.fetch_or(1 << k, Ordering::Relaxed);
                    }
                }
            }
        }
        total.fetch_add(count, Ordering::Relaxed);
        Ok(())
    });
    let seen = seen.into_inner();
    for (k, f) in found.iter_mut().enumerate().take(64) {
        *f = (seen >> k & 1) as u8;
    }
    total.into_inner()
}
