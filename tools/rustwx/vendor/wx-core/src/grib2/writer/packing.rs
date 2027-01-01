//! Shared grid-point packing for native model planes and the binary64 API.
//! GRIB2 templates 5.0, 5.3 (general splitting) and 5.4.
use super::{encode_section5_simple, MessageBuilder, PackingMethod};

pub(super) fn sections(msg: &MessageBuilder<&[f32]>, out: &mut Vec<u8>) -> Result<(), String> {
    let plane = msg.values;
    let mut bitmap = vec![0, 0, 0, 6, 6, 255];
    let mut packed;
    let values = if msg.bitmap.is_none() && plane.iter().all(|x| x.is_finite()) {
        plane
    } else {
        let mask = msg.bitmap.as_deref();
        if let Some(m) = mask {
            if m.len() != plane.len() {
                return Err(format!(
                    "Bitmap length {} does not match values length {}",
                    m.len(),
                    plane.len()
                ));
            }
        }
        let len = 6 + plane.len().div_ceil(8);
        bitmap.resize(len, 0);
        bitmap[..4].copy_from_slice(&(len as u32).to_be_bytes());
        bitmap[5] = 0;
        packed = Vec::with_capacity(plane.len());
        for (i, &v) in plane.iter().enumerate() {
            if mask.map_or_else(|| v.is_finite(), |m| m[i]) {
                if !v.is_finite() {
                    return Err(format!(
                        "Non-finite value at index {i} is marked present in the bitmap"
                    ));
                }
                bitmap[6 + i / 8] |= 0x80 >> (i % 8);
                packed.push(v);
            }
        }
        &packed
    };
    let target = Target { out, bitmap };
    if matches!(msg.packing, PackingMethod::Ieee32) {
        target.ieee(values.iter().copied());
        return Ok(());
    }

    // Only two endpoints enter the existing scalar scale selection. In
    // particular preserve its downward alignment, overflow and zero rules.
    let (lo, hi) = range(values);
    let ends = [f64::from(lo), f64::from(hi)];
    let bounds = if values.is_empty() {
        &ends[..0]
    } else {
        &ends[..]
    };
    let (r, e, d, bits) = match msg.packing {
        PackingMethod::ComplexSpatialScaled {
            decimal_scale: d,
            binary_scale: e,
            ..
        } => {
            let (r, _) = super::quantize_scaled(bounds, d, e)?;
            (r, e, d, 0)
        }
        PackingMethod::Simple { bits_per_value: b }
        | PackingMethod::ComplexSpatial {
            bits_per_value: b, ..
        } => {
            let (r, e, bits, _) = super::quantize(bounds, b)?;
            (r, e, 0, bits)
        }
        PackingMethod::Ieee32 => unreachable!(),
    };
    let codes = codes(values, r, e, d, lo, hi);
    match msg.packing {
        PackingMethod::Simple { .. } => target.simple(r, e, bits, &codes),
        PackingMethod::ComplexSpatial { order, .. }
        | PackingMethod::ComplexSpatialScaled { order, .. } => {
            target.complex(r, e, d, &codes, order)?
        }
        PackingMethod::Ieee32 => unreachable!(),
    }
    Ok(())
}

// Separate accumulators avoid a serial dependency across a whole plane.
// The bitmap pass has already removed every non-finite value.
fn range(values: &[f32]) -> (f32, f32) {
    let mut low = [f32::INFINITY; 8];
    let mut high = [f32::NEG_INFINITY; 8];
    let mut chunks = values.chunks_exact(8);
    for a in chunks.by_ref() {
        for i in 0..8 {
            low[i] = if a[i] < low[i] { a[i] } else { low[i] };
            high[i] = if a[i] > high[i] { a[i] } else { high[i] };
        }
    }
    let mut lo = low.into_iter().fold(f32::INFINITY, f32::min);
    let mut hi = high.into_iter().fold(f32::NEG_INFINITY, f32::max);
    for &v in chunks.remainder() {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo, hi)
}

fn codes(values: &[f32], r: f32, e: i16, d: i16, lo: f32, hi: f32) -> Vec<u32> {
    if values.is_empty() {
        return Vec::new();
    }
    if lo == hi && d == 0 && r == lo {
        return vec![0; values.len()];
    }
    let step = 2f64.powi(i32::from(e));
    let scale = 10f64.powi(i32::from(d));
    let base = f64::from(r) / step;
    let multiplier = (scale / step) as f32;
    if d == 0
        && multiplier.is_normal()
        && base.abs() < 2_147_483_648.
        && (hi * multiplier).abs() < 2_147_483_648.
    {
        // R is on the binary grid. Round X/step before subtracting R/step,
        // so subtraction cannot turn a near-half code into a tie. Ties
        // round up even for negative X because the offset code is unsigned.
        let origin = base as i32;
        return values
            .iter()
            .map(|&v| {
                let x = v * multiplier;
                let i = x as i32;
                let frac = x - i as f32;
                let nearest = i + i32::from(frac >= 0.5) - i32::from(frac < -0.5);
                nearest.wrapping_sub(origin) as u32
            })
            .collect();
    }
    if (1..=10).contains(&d)
        && multiplier.is_normal()
        && base.abs() < 8_388_608.
        && (hi * multiplier).abs() < 8_388_608.
    {
        // Multiplication by a decimal scale can round onto the midpoint.
        // Resolve just those cells with the exact product of the two
        // binary32 significands, retaining NCEP's given scale.
        let origin = base as i32;
        return values
            .iter()
            .map(|&v| {
                let x = v * multiplier;
                let i = x as i32;
                let frac = x - i as f32;
                if frac.abs() == 0.5 {
                    return ((f64::from(v) * scale - f64::from(r)) / step).round() as u32;
                }
                (i + i32::from(frac > 0.5) - i32::from(frac < -0.5) - origin) as u32
            })
            .collect();
    }
    // Precision outside the binary32 integer range (up to 32 code bits)
    // or a scale not exactly representable in f32. No wide plane is built.
    values
        .iter()
        .map(|&v| ((f64::from(v) * scale - f64::from(r)) / step).round() as u32)
        .collect()
}

/// Append the representation and optional bitmap only after the payload
/// length is known. Reserve through the terminator before writing any data.
pub(super) struct Target<'a> {
    pub out: &'a mut Vec<u8>,
    pub bitmap: Vec<u8>,
}

impl<'a> Target<'a> {
    fn section7(self, sec5: &[u8], bytes: usize) -> &'a mut Vec<u8> {
        let out = self.out;
        out.reserve(sec5.len() + self.bitmap.len() + 5 + bytes + 4);
        out.extend_from_slice(sec5);
        out.extend_from_slice(&self.bitmap);
        out.extend_from_slice(&((bytes + 5) as u32).to_be_bytes());
        out.push(7);
        out
    }

    pub(super) fn ieee(self, values: impl ExactSizeIterator<Item = f32>) {
        let mut s = vec![0, 0, 0, 12, 5];
        s.extend_from_slice(&(values.len() as u32).to_be_bytes());
        s.extend_from_slice(&[0, 4, 1]);
        let data = self.section7(&s, values.len() * 4);
        for v in values {
            data.extend_from_slice(&v.to_be_bytes());
        }
    }
}

// Consecutive MSB-first values. Write a word at a time. Pending bits
// occupy the low end of the accumulator and padding is local to an array.
fn append(out: &mut Vec<u8>, width: u8, values: impl Iterator<Item = u64>) {
    if width == 0 {
        return;
    }
    if width > 32 {
        // Only an exceptionally wide second difference can cross 32 bits.
        let mut word = 0u128;
        let mut used = 0;
        for v in values {
            word = (word << width) | u128::from(v);
            used += width;
            if used >= 64 {
                used -= 64;
                out.extend_from_slice(&((word >> used) as u64).to_be_bytes());
            }
        }
        if used > 0 {
            out.extend_from_slice(
                &((word as u64) << (64 - used)).to_be_bytes()[..usize::from(used).div_ceil(8)],
            );
        }
        return;
    }
    let mut word = 0u64;
    let mut used = 0u8;
    for v in values {
        debug_assert!(v < (1u64 << width));
        if used + width > 64 {
            out.extend_from_slice(&(word << (64 - used)).to_be_bytes()[..4]);
            used -= 32;
        }
        word = (word << width) | v;
        used += width;
    }
    if used != 0 {
        let bytes = usize::from(used).div_ceil(8);
        out.extend_from_slice(&(word << (64 - used)).to_be_bytes()[..bytes]);
    }
}

impl Target<'_> {
    pub(super) fn simple(self, r: f32, e: i16, bits: u8, codes: &[u32]) {
        let s = encode_section5_simple(r, e, 0, bits, codes.len() as u32);
        let data = self.section7(&s, (codes.len() * usize::from(bits)).div_ceil(8));
        if bits == 20 {
            let mut pairs = codes.chunks_exact(2);
            for p in pairs.by_ref() {
                let pair = (u64::from(p[0]) << 20) | u64::from(p[1]);
                data.extend_from_slice(&pair.to_be_bytes()[3..]);
            }
            append(data, bits, pairs.remainder().iter().copied().map(u64::from));
        } else {
            payload(data, bits, codes, 0);
        }
    }
}

// Eight consecutive codes always occupy exactly 'width' bytes. A pair
// of independent four-code words avoids a dependency through every cell.
fn payload<T: Copy + Into<i64>>(out: &mut Vec<u8>, width: u8, values: &[T], low: i64) {
    if width == 0 {
        return;
    }
    let code = |x: T| (x.into() - low) as u64;
    if width > 16 {
        return append(out, width, values.iter().copied().map(code));
    }
    let mut chunks = values.chunks_exact(8);
    let four = |p: &[T]| {
        (code(p[0]) << (3 * width))
            | (code(p[1]) << (2 * width))
            | (code(p[2]) << width)
            | code(p[3])
    };
    for p in chunks.by_ref() {
        let word = (u128::from(four(p)) << (4 * width)) | u128::from(four(&p[4..]));
        out.extend_from_slice(&word.to_be_bytes()[16 - usize::from(width)..]);
    }
    append(out, width, chunks.remainder().iter().copied().map(code));
}

fn width(value: u64) -> u8 {
    (64 - value.leading_zeros()) as u8
}

impl Target<'_> {
    pub(super) fn complex(
        self,
        r: f32,
        e: i16,
        d: i16,
        codes: &[u32],
        order: u8,
    ) -> Result<(), String> {
        if !matches!(order, 1 | 2) {
            return Err("Spatial difference order must be 1 or 2".into());
        }
        let order = if codes.len() < 2 { 1 } else { order };
        let section = encode_section5_simple(r, e, d, 0, codes.len() as u32);
        // Two differences of 30-bit unsigned codes fit signed 32 bits.
        // Larger user-selected precisions can require 34 bits including sign.
        let narrow = codes.iter().fold(0, |a, x| a | x) < (1 << 30);
        macro_rules! delta {
            ($ty:ty) => {{
                let mut diff = vec![0 as $ty; codes.len()];
                if order == 1 {
                    for (v, p) in diff.iter_mut().skip(1).zip(codes.windows(2)) {
                        *v = p[1] as $ty - p[0] as $ty;
                    }
                } else {
                    for (v, p) in diff.iter_mut().skip(2).zip(codes.windows(3)) {
                        *v = p[2] as $ty - 2 * p[1] as $ty + p[0] as $ty;
                    }
                }
                groups(self, section, codes, order, &mut diff)
            }};
        }
        if narrow {
            delta!(i32)
        } else {
            delta!(i64)
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Span<T> {
    low: T,
    high: T,
}
impl<T: Ord + Copy + Into<i64>> Span<T> {
    fn merge(self, b: Self) -> Self {
        Self {
            low: self.low.min(b.low),
            high: self.high.max(b.high),
        }
    }
    fn width(self) -> u8 {
        width((self.high.into() - self.low.into()) as u64)
    }
}

struct Layout {
    block: usize,
    ref_bits: u8,
    width_ref: u8,
    width_bits: u8,
    cost: usize,
}

fn layout<T: Ord + Copy + Into<i64>>(
    spans: &[Span<T>],
    block: usize,
    n: usize,
    min: i64,
) -> Layout {
    let mut max_low = min;
    let mut min_bits = 64;
    let mut max_bits = 0;
    let mut payload = 0;
    for (i, &s) in spans.iter().enumerate() {
        max_low = max_low.max(s.low.into());
        let w = s.width();
        min_bits = min_bits.min(w);
        max_bits = max_bits.max(w);
        payload += usize::from(w) * block.min(n - i * block);
    }
    if spans.is_empty() {
        min_bits = 0;
    }
    let ref_bits = width((max_low - min) as u64);
    let width_bits = width(u64::from(max_bits - min_bits));
    // Preserve the original tie-break on payload bits before final padding.
    let cost = payload
        + (spans.len() * usize::from(ref_bits)).div_ceil(8) * 8
        + (spans.len() * usize::from(width_bits)).div_ceil(8) * 8;
    Layout {
        block,
        ref_bits,
        width_ref: min_bits,
        width_bits,
        cost,
    }
}

fn groups<T: Ord + Copy + Into<i64>>(
    target: Target<'_>,
    mut sec: Vec<u8>,
    codes: &[u32],
    order: u8,
    diff: &mut [T],
) {
    let skip = usize::from(order).min(diff.len());
    let mut minimum = 0i64;
    if let Some(&low) = diff[skip..].iter().min() {
        minimum = low.into();
        diff[..skip].fill(low);
    }
    // The first order values are placeholders, zero after subtracting
    // the global minimum. A group residual is simply diff - group_min.
    let extra = minimum
        .unsigned_abs()
        .max(u64::from(codes[..skip].iter().copied().max().unwrap_or(0)));
    let octets = usize::from(width(extra) + 1).div_ceil(8);
    let mut spans: Vec<_> = diff
        .chunks(16)
        .map(|a| Span {
            low: *a.iter().min().unwrap(),
            high: *a.iter().max().unwrap(),
        })
        .collect();
    let mut best = layout(&spans, 16, codes.len(), minimum);
    let mut selected = spans.clone();
    // Each larger block is exactly two children, including a short tail.
    // Scan the field once, then only merge these small range tables.
    for block in [32, 64, 128, 256] {
        if spans.len() <= 1 {
            break;
        }
        for i in 0..spans.len() / 2 {
            spans[i] = spans[2 * i].merge(spans[2 * i + 1]);
        }
        let n = spans.len();
        if n % 2 != 0 {
            spans[n / 2] = spans[n - 1];
        }
        spans.truncate(n.div_ceil(2));
        let candidate = layout(&spans, block, codes.len(), minimum);
        if candidate.cost < best.cost {
            best = candidate;
            selected.clone_from(&spans);
        }
    }
    let Layout {
        block,
        ref_bits,
        width_ref,
        width_bits,
        cost,
    } = best;
    let prefix = (usize::from(order) + 1) * octets;
    sec[..4].copy_from_slice(&49u32.to_be_bytes());
    sec[9..11].copy_from_slice(&3u16.to_be_bytes());
    sec[19] = ref_bits;
    sec.extend_from_slice(&[1, 0]); // general group splitting, missing via Section 6
    sec.extend_from_slice(&[255; 8]);
    sec.extend_from_slice(&(selected.len() as u32).to_be_bytes());
    sec.extend_from_slice(&[width_ref, width_bits]);
    sec.extend_from_slice(&(block as u32).to_be_bytes());
    sec.push(1);
    let last = codes.len() - selected.len().saturating_sub(1) * block;
    sec.extend_from_slice(&(last as u32).to_be_bytes());
    sec.extend_from_slice(&[0, order, octets as u8]); // no length bit stream
    let bytes = prefix + cost.div_ceil(8);
    let data = target.section7(&sec, bytes);
    let end = data.len() + bytes;
    for i in 0..usize::from(order) {
        data.extend_from_slice(
            &u64::from(codes.get(i).copied().unwrap_or(0)).to_be_bytes()[8 - octets..],
        );
    }
    let sign = if minimum < 0 {
        1u64 << (8 * octets - 1)
    } else {
        0
    };
    data.extend_from_slice(&(sign | minimum.unsigned_abs()).to_be_bytes()[8 - octets..]);
    append(
        data,
        ref_bits,
        selected.iter().map(|s| (s.low.into() - minimum) as u64),
    );
    append(
        data,
        width_bits,
        selected.iter().map(|s| u64::from(s.width() - width_ref)),
    );
    // Every nonterminal group has a multiple of eight values, so its
    // payload finishes at an octet boundary irrespective of the width.
    for (s, chunk) in selected.iter().zip(diff.chunks(block)) {
        let low = s.low.into();
        payload(data, s.width(), chunk, low);
    }
    debug_assert_eq!(data.len(), end);
}
