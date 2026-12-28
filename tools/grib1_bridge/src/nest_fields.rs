//! Field arithmetic of a nested start and of the start's snow: SINT interpolation, the terrain blend, the vapour and
//! temperature correction, the blended base state, earth to grid winds, and the snow analysis with its carry to the
//! start.  Each entry gives the values of the NumPy statements it replaced (tests/numpy_references.py).
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::{ERR_DIMENSION, ERR_NONFINITE, ERR_NULL, ERR_PANIC, OK};

fn guarded(body: impl FnOnce() -> i32) -> i32 { catch_unwind(AssertUnwindSafe(body)).unwrap_or(ERR_PANIC) }

/// f32 or f64 values at an address the workers share; each writes only its own range.
#[derive(Clone, Copy)]
struct Field { at: *mut u8, kind: u32 }
unsafe impl Send for Field {}
unsafe impl Sync for Field {}
impl Field {
    fn of<T>(p: *const T, kind: u32) -> Self { Field { at: p as *mut u8, kind } }
    #[inline(always)]
    fn get(self, i: usize) -> f64 {
        unsafe { if self.kind == 4 { *(self.at as *const f32).add(i) as f64 } else { *(self.at as *const f64).add(i) } }
    }
    #[inline(always)]
    fn put(self, i: usize, value: f64) {
        unsafe {
            if self.kind == 4 { *(self.at as *mut f32).add(i) = value as f32 } else { *(self.at as *mut f64).add(i) = value }
        }
    }
    #[inline(always)]
    fn single(self, i: usize) -> f32 { unsafe { *(self.at as *const f32).add(i) } }
    #[inline(always)]
    fn put_single(self, i: usize, value: f32) { unsafe { *(self.at as *mut f32).add(i) = value } }
}

fn kinds(all: &[u32]) -> bool { all.iter().all(|kind| matches!(kind, 4 | 8)) }

#[inline(always)]
fn max32(a: f32, b: f32) -> f32 { if a > b || a.is_nan() { a } else { b } }
#[inline(always)]
fn min32(a: f32, b: f32) -> f32 { if a < b || a.is_nan() { a } else { b } }
#[inline(always)]
fn max64(a: f64, b: f64) -> f64 { if a > b || a.is_nan() { a } else { b } }

const ONE12: f32 = (1.0f64 / 12.0) as f32;
const ONE24: f32 = (1.0f64 / 24.0) as f32;

/// WRF's `DONOR`.
#[inline(always)]
fn donor(y1: f32, y2: f32, a: f32) -> f32 {
    let sign = 1.0f32.copysign(a);
    (y1 * max32(0.0, sign) - y2 * min32(0.0, sign)) * a
}

/// WRF's `TR4`.
#[inline(always)]
fn tr4(ym1: f32, y0: f32, yp1: f32, yp2: f32, a: f32) -> f32 {
    a * ONE12 * (7.0 * (yp1 + y0) - (yp2 + ym1)) - a * a * ONE24 * (15.0 * (yp1 - y0) - (yp2 - ym1))
        - a * a * a * ONE12 * ((yp1 + y0) - (yp2 + ym1)) + a * a * a * a * ONE24 * (3.0 * (yp1 - y0) - (yp2 - ym1))
}

/// One residual-advection pass of `SINTB` in f32.
#[inline(always)]
fn pass(ym2: f32, ym1: f32, y0: f32, yp1: f32, yp2: f32, a: f32) -> f32 {
    const EP: f32 = 1.0e-10;
    let (fl0, fl1) = (donor(ym1, y0, a), donor(y0, yp1, a));
    let w = y0 - (fl1 - fl0);
    let most = max32(max32(ym1, y0), max32(yp1, w));
    let least = min32(min32(ym1, y0), min32(yp1, w));
    let f0 = tr4(ym2, ym1, y0, yp1, a) - fl0;
    let f1 = tr4(ym1, y0, yp1, yp2, a) - fl1;
    let (pp0, pn0) = (max32(0.0, f0), min32(0.0, f0));
    let (pp1, pn1) = (max32(0.0, f1), min32(0.0, f1));
    let over = (most - w) / (-pn1 + pp0 + EP);
    let under = (w - least) / (pp1 - pn0 + EP);
    let c0 = pp0 * min32(1.0, over) + pn0 * min32(1.0, under);
    let c1 = pp1 * min32(1.0, under) + pn1 * min32(1.0, over);
    w - (c1 - c0)
}

/// SINT of a parent field onto a child grid; `ci`, `cj` are the child's zero-based donor cells, `ax`, `ay` its phases.
///
/// # Safety
/// `parent` holds levels*nyp*nxp values, `out` levels*nyc*nxc, `ci` and `ax` nxc, `cj` and `ay` nyc.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_nest_sint_f32(
    parent: *const f32, levels: usize, nyp: usize, nxp: usize, ci: *const i64, ax: *const f32, nxc: usize,
    cj: *const i64, ay: *const f32, nyc: usize, out: *mut f32, workers: usize) -> i32 {
    guarded(|| {
        if levels * nyc * nxc == 0 { return OK; }
        if parent.is_null() || ci.is_null() || ax.is_null() || cj.is_null() || ay.is_null() || out.is_null() {
            return ERR_NULL;
        }
        let (ci, ax) = (std::slice::from_raw_parts(ci, nxc), std::slice::from_raw_parts(ax, nxc));
        let (cj, ay) = (std::slice::from_raw_parts(cj, nyc), std::slice::from_raw_parts(ay, nyc));
        let inside = |cells: &[i64], extent: usize| cells.iter().all(|&c| c >= 2 && c + 3 <= extent as i64);
        if workers == 0 || !inside(ci, nxp) || !inside(cj, nyp) { return ERR_DIMENSION; }
        let (parent, out) = (Field::of(parent, 4), Field::of(out, 4));
        crate::parallel::run_ranges(levels * nyc, workers, |start, stop| {
            // The x pass of the five parent rows a child row needs, kept while the next child rows need them too.
            let mut rows = vec![0.0f32; 5 * nxc];
            let mut held = [usize::MAX; 5];
            let mut taken = vec![0.0f32; 5 * nxc];
            for task in start..stop {
                let (k, j) = (task / nyc, task % nyc);
                let first = cj[j] as usize - 2;
                for row in first..first + 5 {
                    let name = k * nyp + row;
                    if held[row % 5] == name { continue; }
                    for (o, line) in taken.chunks_exact_mut(nxc).enumerate() {
                        for (value, &c) in line.iter_mut().zip(ci) { *value = parent.single(name * nxp + c as usize + o - 2); }
                    }
                    let (g0, rest) = taken.split_at(nxc);
                    let (g1, rest) = rest.split_at(nxc);
                    let (g2, rest) = rest.split_at(nxc);
                    let (g3, g4) = rest.split_at(nxc);
                    let line = &mut rows[(row % 5) * nxc..(row % 5 + 1) * nxc];
                    for i in 0..nxc { line[i] = pass(g0[i], g1[i], g2[i], g3[i], g4[i], ax[i]); }
                    held[row % 5] = name;
                }
                let line = |o: usize| &rows[((first + o) % 5) * nxc..((first + o) % 5 + 1) * nxc];
                let (r0, r1, r2, r3, r4) = (line(0), line(1), line(2), line(3), line(4));
                for i in 0..nxc { out.put_single(task * nxc + i, pass(r0[i], r1[i], r2[i], r3[i], r4[i], ay[j])); }
            }
        });
        OK
    })
}

/// WRF's `blend_terrain` in f64, stored in the fine field's own precision.
///
/// # Safety
/// `coarse` and `fine` hold levels*ny*nx values of their kinds (4 or 8 bytes).
#[no_mangle]
pub unsafe extern "C" fn gpuwm_nest_blend_terrain(
    coarse: *const u8, coarse_kind: u32, fine: *mut u8, fine_kind: u32, levels: usize, ny: usize, nx: usize,
    domain_ny: usize, domain_nx: usize, j0: usize, i0: usize, specified: i64, width: i64, workers: usize) -> i32 {
    guarded(|| {
        if levels * ny * nx == 0 { return OK; }
        if coarse.is_null() || fine.is_null() { return ERR_NULL; }
        if !kinds(&[coarse_kind, fine_kind]) || workers == 0 || width < 0 { return ERR_DIMENSION; }
        let (coarse, fine) = (Field::of(coarse, coarse_kind), Field::of(fine, fine_kind));
        let (ide, jde) = (domain_nx as i64 + 1, domain_ny as i64 + 1);
        let reciprocal = 1.0 / (width + 1) as f64;
        // Frames in from the specified zone along one axis: at most 0 inside that zone.
        let frame = |at: i64, end: i64| (at - specified).min(end - specified - at);
        crate::parallel::run_ranges(levels * ny, workers.min((levels * ny * nx).div_ceil(32768)), |start, stop| {
            for task in start..stop {
                let row = frame((task % ny + j0 + 1) as i64, jde);
                for i in 0..nx {
                    let cell = row.min(frame((i + i0 + 1) as i64, ide));
                    if cell > width { continue; }
                    let at = task * nx + i;
                    let value = if cell <= 0 { coarse.get(at) } else {
                        (cell as f64 * fine.get(at) + (width + 1 - cell) as f64 * coarse.get(at)) * reciprocal
                    };
                    fine.put(at, value);
                }
            }
        });
        OK
    })
}

/// WRF's `adjust_tempqv` in f64: `theta` and `vapour` are changed in place, in their own precision.
///
/// `moist` 0: dry theta; 1: theta_m with the vapour of before (WRF); 2: theta_m with the vapour it leaves.
///
/// # Safety
/// `mub` and `saved` hold ny*nx values, `c3` and `c4` `levels`, the rest levels*ny*nx, each of its kind.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_nest_adjust_tempqv(
    fields: *const *mut u8, kinds_of: *const u32, c3: *const f64, c4: *const f64, p_top: f64, rvord: f64, moist: u32,
    levels: usize, columns: usize, workers: usize) -> i32 {
    guarded(|| {
        if levels * columns == 0 { return OK; }
        if fields.is_null() || kinds_of.is_null() || c3.is_null() || c4.is_null() { return ERR_NULL; }
        let (fields, kind) = (std::slice::from_raw_parts(fields, 5), std::slice::from_raw_parts(kinds_of, 5));
        if fields.iter().any(|p| p.is_null()) { return ERR_NULL; }
        if !kinds(kind) || workers == 0 || moist > 2 { return ERR_DIMENSION; }
        let of = |n: usize| Field::of(fields[n], kind[n]);
        let (mub, saved, pp, theta, vapour) = (of(0), of(1), of(2), of(3), of(4));
        let (c3, c4) = (std::slice::from_raw_parts(c3, levels), std::slice::from_raw_parts(c4, levels));
        const KAPPA: f64 = 2.0 / 7.0;
        crate::parallel::run_ranges(levels * columns, workers.min((levels * columns).div_ceil(4096)), |start, stop| {
            for at in start..stop {
                let (k, c) = (at / columns, at % columns);
                let (th, p, qv) = (theta.get(at), pp.get(at), vapour.get(at));
                let old = c4[k] + c3[k] * saved.get(c) + p_top + p;
                let new = c4[k] + c3[k] * mub.get(c) + p_top + p;
                let warmth = |t: f64| 610.78 * libm::exp(17.0809 * t / (234.175 + t));
                let exner = libm::pow(old / 1.0e5, KAPPA);
                let moisture = 1.0 + rvord * qv;
                let tc = if moist != 0 { (th + 300.0) * exner / moisture - 273.15 } else { (th + 300.0) * exner - 273.15 };
                let rh = qv * old / (0.622 + qv) / warmth(tc);
                let local = if moist != 0 { (th + 300.0) / moisture } else { th + 300.0 };
                let first = -191.86e-3 * local / (new + old) * (new - old);
                let change = -191.86e-3 * (local + 0.5 * first) / (new + old) * (new - old);
                let tc = (local + change) * libm::pow(new / 1.0e5, KAPPA) - 273.15;
                let pressure = rh * warmth(tc);
                let adjusted = 0.622 * pressure / (new - pressure);
                let th = match moist {
                    0 => local + change - 300.0,
                    1 => (local + change) * moisture - 300.0,
                    _ => (local + change) * (1.0 + rvord * adjusted) - 300.0,
                };
                theta.put(at, th as f32 as f64);
                vapour.put(at, adjusted as f32 as f64);
            }
        });
        OK
    })
}

/// WRF's `start_domain_em` base state from a blended dry column mass: pressure, specific volume and theta in f64.
/// ERR_NONFINITE for a column whose pressure is not positive or does not fall with height.
///
/// # Safety
/// `mub` holds `columns` values, `c3h` and `c4h` `levels`, the outputs levels*columns.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_nest_base_f64(
    mub: *const f64, c3h: *const f64, c4h: *const f64, p_top: f64, base_temp: f64, p0: f64, rd: f64, rcp: f64,
    levels: usize, columns: usize, pb: *mut f64, alb: *mut f64, thb: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if levels * columns == 0 { return OK; }
        if [mub, c3h, c4h, pb as *const f64, alb, thb].iter().any(|p| p.is_null()) { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let (mub, c3, c4) = (Field::of(mub, 8), Field::of(c3h, 8), Field::of(c4h, 8));
        let (pb, alb, thb) = (Field::of(pb, 8), Field::of(alb, 8), Field::of(thb, 8));
        let bad = AtomicBool::new(false);
        crate::parallel::run_ranges(levels * columns, workers.min((levels * columns).div_ceil(4096)), |start, stop| {
            let pressure = |k: usize, c: usize| c3.get(k) * mub.get(c) + c4.get(k) + p_top;
            let mut wrong = false;
            for at in start..stop {
                let (k, c) = (at / columns, at % columns);
                let p = pressure(k, c);
                wrong |= p <= 0.0 || (k + 1 < levels && !(pressure(k + 1, c) - p < 0.0));
                let t = max64(200.0, base_temp + 50.0 * libm::log(p / p0));
                let th = t * libm::pow(p0 / p, rcp);
                pb.put(at, p);
                thb.put(at, th);
                alb.put(at, rd * th * libm::pow(p / p0, rcp) / p);
            }
            if wrong { bad.store(true, Ordering::Relaxed); }
        });
        if bad.load(Ordering::Relaxed) { ERR_NONFINITE } else { OK }
    })
}

/// Winds along a map's axes turned to east and north, in f32; the rotation is one plane for every level.
///
/// # Safety
/// `u`, `v`, `east` and `north` hold levels*columns values, `sine` and `cosine` `columns`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_wind_to_earth_f32(
    back: u32, u: *const f32, v: *const f32, sine: *const f32, cosine: *const f32, levels: usize, columns: usize,
    east: *mut f32, north: *mut f32, workers: usize) -> i32 {
    guarded(|| {
        if levels * columns == 0 { return OK; }
        if [u, v, sine, cosine, east as *const f32, north].iter().any(|p| p.is_null()) { return ERR_NULL; }
        if workers == 0 { return ERR_DIMENSION; }
        let (u, v, s, c) = (Field::of(u, 4), Field::of(v, 4), Field::of(sine, 4), Field::of(cosine, 4));
        let (east, north) = (Field::of(east, 4), Field::of(north, 4));
        crate::parallel::run_ranges(levels * columns, workers.min((levels * columns).div_ceil(65536)), |start, stop| {
            for at in start..stop {
                let (u, v, s, c) = (u.single(at), v.single(at), s.single(at % columns), c.single(at % columns));
                let s = if back != 0 { -s } else { s };
                east.put_single(at, u * c - v * s);
                north.put_single(at, v * c + u * s);
            }
        });
        OK
    })
}

/// Every member of a gzip stream; None when one is damaged, cut off, or not what its CRC-32 and length say.
fn gunzip(mut bytes: &[u8]) -> Option<Vec<u8>> {
    let mut table = [0u32; 256];
    for (n, slot) in table.iter_mut().enumerate() {
        *slot = (0..8).fold(n as u32, |c, _| if c & 1 == 1 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 });
    }
    let mut out: Vec<u8> = Vec::new();
    while !bytes.is_empty() {
        let body = bytes.get(crate::ims_snow_ice::gzip_header_len(bytes).ok()?..)?;
        let begin = out.len();
        let mut state = miniz_oxide::inflate::stream::InflateState::new_boxed(miniz_oxide::DataFormat::Raw);
        let mut used = 0;
        loop {
            let filled = out.len();
            out.resize(filled + (1 << 20), 0);
            let step = miniz_oxide::inflate::stream::inflate(
                &mut state, &body[used..], &mut out[filled..], miniz_oxide::MZFlush::None);
            used += step.bytes_consumed;
            out.truncate(filled + step.bytes_written);
            match step.status {
                Ok(miniz_oxide::MZStatus::StreamEnd) => break,
                Ok(_) if step.bytes_consumed + step.bytes_written > 0 => {}
                _ => return None,
            }
        }
        let trailer = body.get(used..used + 8)?;
        let word = |at: usize| u32::from_le_bytes([trailer[at], trailer[at + 1], trailer[at + 2], trailer[at + 3]]);
        let crc = !out[begin..].iter().fold(!0u32, |c, &b| table[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8));
        if word(0) != crc || word(4) != (out.len() - begin) as u32 { return None; }
        bytes = &body[used + 8..];
        // Padding of zeros after the last member is allowed, as in Python's gzip.
        if bytes.iter().all(|&b| b == 0) { break; }
    }
    Some(out)
}

/// A gzipped raster of 2-byte big-endian counts as f64 values, NaN where a count is `missing` or negative.
/// `held` receives how many counts the stream has: ERR_DIMENSION when that is not `length`; ERR_NONFINITE for a stream
/// that is cut off or whose checksum does not hold.
///
/// # Safety
/// `data` holds `bytes`, `out` `length` values, `held` one.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_snow_raster(
    data: *const u8, bytes: usize, slope: f64, intercept: f64, divisor: f64, missing: f64, out: *mut f64,
    length: usize, held: *mut u64, workers: usize) -> i32 {
    guarded(|| {
        if data.is_null() || out.is_null() || held.is_null() { return ERR_NULL; }
        *held = u64::MAX;
        let Some(raw) = gunzip(std::slice::from_raw_parts(data, bytes)) else { return ERR_NONFINITE; };
        *held = (raw.len() / 2) as u64;
        if raw.len() != 2 * length || workers == 0 { return ERR_DIMENSION; }
        let (raw, out) = (&raw[..], Field::of(out, 8));
        crate::parallel::run_ranges(length, workers.min(length.div_ceil(65536)), |start, stop| {
            for at in start..stop {
                let count = i16::from_be_bytes([raw[2 * at], raw[2 * at + 1]]);
                let value = (count as f64 * slope + intercept) / divisor;
                out.put(at, if count as f64 == missing || count < 0 { f64::NAN } else { value });
            }
        });
        OK
    })
}

/// Snow melted between two analyses by the warmth of a series of hours, added to `melted`.
///
/// `series` are `hours` fields of temperature; `trapezoid[h]` weighs the warmth of hours h and h+1, `last` that of the
/// last hour.  With `mean` not 0, `mean * (sum of way[h] * the same pairs) / span` is added too.
///
/// # Safety
/// Every field holds `length` values, `trapezoid` and `way` hours-1.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_snow_melt_f64(
    series: *const *const f64, hours: usize, point: f64, trapezoid: *const f64, last: f64, way: *const f64, mean: f64,
    span: f64, melted: *mut f64, length: usize, workers: usize) -> i32 {
    guarded(|| {
        if length == 0 { return OK; }
        if series.is_null() || melted.is_null() || (hours > 1 && (trapezoid.is_null() || way.is_null())) { return ERR_NULL; }
        if hours == 0 || workers == 0 { return ERR_DIMENSION; }
        let series = std::slice::from_raw_parts(series, hours);
        if series.iter().any(|p| p.is_null()) { return ERR_NULL; }
        let series: Vec<Field> = series.iter().map(|&p| Field::of(p, 8)).collect();
        let pairs = if hours > 1 { std::slice::from_raw_parts(trapezoid, hours - 1) } else { &[] };
        let way = if hours > 1 { std::slice::from_raw_parts(way, hours - 1) } else { &[] };
        let (series, melted) = (&series[..], Field::of(melted, 8));
        crate::parallel::run_ranges(length, workers.min(length.div_ceil(16384)), |start, stop| for at in start..stop {
            let warm = |h: usize| max64(series[h].get(at) - point, 0.0);
            let mut total = melted.get(at);
            for (h, weight) in pairs.iter().enumerate() { total += weight * (warm(h) + warm(h + 1)); }
            total += last * warm(hours - 1);
            if mean != 0.0 {
                let mut sum = 0.0;
                for (h, weight) in way.iter().enumerate() { sum += weight * (warm(h) + warm(h + 1)); }
                total += mean * sum / span;
            }
            melted.put(at, total);
        });
        OK
    })
}

/// Snow gained between two analyses, and how much deeper it lies where any was gained.
///
/// # Safety
/// Every field holds `length` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_snow_gain_f64(
    water: *const f64, water_before: *const f64, depth: *const f64, depth_before: *const f64, gained: *mut f64,
    deeper: *mut f64, length: usize, workers: usize) -> i32 {
    guarded(|| {
        if length == 0 { return OK; }
        if [water, water_before, depth, depth_before, gained as *const f64, deeper].iter().any(|p| p.is_null()) {
            return ERR_NULL;
        }
        if workers == 0 { return ERR_DIMENSION; }
        let of = |p: *const f64| Field::of(p, 8);
        let (w1, w0, d1, d0) = (of(water), of(water_before), of(depth), of(depth_before));
        let (gained, deeper) = (of(gained), of(deeper));
        crate::parallel::run_ranges(length, workers.min(length.div_ceil(65536)), |start, stop| for at in start..stop {
            let more = max64(w1.get(at) - w0.get(at), 0.0);
            gained.put(at, more);
            deeper.put(at, if more > 0.0 { max64(d1.get(at) - d0.get(at), 0.0) } else { 0.0 });
        });
        OK
    })
}

/// How many cells of a field lie outside `least..=most` or are not finite.
///
/// # Safety
/// `field` holds `length` values of its kind, `count` one.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_field_outside(field: *const u8, kind: u32, least: f64, most: f64, length: usize,
                                             count: *mut u64, workers: usize) -> i32 {
    guarded(|| {
        if count.is_null() || (length > 0 && field.is_null()) { return ERR_NULL; }
        if !kinds(&[kind]) || workers == 0 { return ERR_DIMENSION; }
        let (field, total) = (Field::of(field, kind), AtomicU64::new(0));
        if length > 0 {
            crate::parallel::run_ranges(length, workers.min(length.div_ceil(65536)), |start, stop| {
                let found = (start..stop).filter(|&at| { let v = field.get(at); !(v >= least && v <= most) }).count();
                total.fetch_add(found as u64, Ordering::Relaxed);
            });
        }
        *count = total.load(Ordering::Relaxed);
        OK
    })
}
