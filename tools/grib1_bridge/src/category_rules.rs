//! Rules over a grid's category fractions (land use, soil), the nearest donor of every cell and RUC's cold start.  Each
//! entry gives the values of the NumPy statements it replaced (tests/numpy_references.py), rounding for rounding.
use std::sync::atomic::{AtomicU64, Ordering};

use crate::glibc239_math::{logf, powf};
use crate::parallel::run_ranges;
use crate::snow_points::share;
use crate::soil_fields::{guarded, Field, Shared};
use crate::soil_mesh::pairwise;
use crate::{ERR_DIMENSION, ERR_NONFINITE as REFUSED, ERR_NULL, OK};

/// NumPy's `argmax`: the first of the largest, a NaN before every number.
fn largest(levels: usize, get: impl Fn(usize) -> f64) -> usize {
    let mut best = (0, get(0));
    for k in 1..levels {
        if best.1.is_nan() { break; }
        let value = get(k);
        if value > best.1 || value.is_nan() { best = (k, value); }
    }
    best.0
}

/// The nearest cell of `valid` by steps up, left, right and down, for every cell: the first found from the cells in
/// row order, each asked in that order of steps.
fn donors(valid: &[bool], nx: usize) -> Vec<u32> {
    let mut donor = vec![u32::MAX; valid.len()];
    let mut queue: Vec<u32> = (0..valid.len() as u32).filter(|&at| valid[at as usize]).collect();
    for &at in &queue { donor[at as usize] = at; }
    let mut next = 0;
    while next < queue.len() {
        let at = queue[next] as usize;
        next += 1;
        let around = [(at >= nx).then(|| at - nx), (at % nx > 0).then(|| at - 1), (at % nx + 1 < nx).then(|| at + 1),
                      (at + nx < valid.len()).then(|| at + nx)];
        for to in around.into_iter().flatten() {
            if donor[to] == u32::MAX { donor[to] = donor[at]; queue.push(to as u32); }
        }
    }
    donor
}

/// The nearest donor's row and column for every cell.
///
/// # Safety
/// The planes hold ny * nx values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_nearest_donors(valid: *const u8, ny: usize, nx: usize, row: *mut i32, column: *mut i32) -> i32 {
    guarded(|| {
        if valid.is_null() || row.is_null() || column.is_null() { return ERR_NULL; }
        if ny * nx == 0 || ny * nx >= u32::MAX as usize { return ERR_DIMENSION; }
        let valid: Vec<bool> = std::slice::from_raw_parts(valid, ny * nx).iter().map(|&flag| flag != 0).collect();
        if !valid.contains(&true) { return REFUSED; }
        for (at, donor) in donors(&valid, nx).into_iter().enumerate() {
            *row.add(at) = (donor as usize / nx) as i32;
            *column.add(at) = (donor as usize % nx) as i32;
        }
        OK
    })
}

/// Soil fractions before a baseline stands in: a column that is not `land` is all of category `water` (0-based), and
/// `missing` marks the land columns whose fractions are not all numbers or hold nothing.
///
/// # Safety
/// `fractions` holds levels * cells values, the planes `cells`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_soil_columns_missing(
    fractions: *mut f64, levels: usize, cells: usize, land: *const u8, water: usize, missing: *mut u8,
    workers: usize) -> i32 {
    guarded(|| {
        if fractions.is_null() || land.is_null() || missing.is_null() { return ERR_NULL; }
        if water >= levels { return ERR_DIMENSION; }
        let (fractions, land, missing) = (Shared(fractions), Shared::of(land), Shared(missing));
        run_ranges(cells, share(levels * cells, workers), |start, stop| {
            for at in start..stop {
                if land.at(at) == 0 {
                    for k in 0..levels { fractions.put(k * cells + at, if k == water { 1.0 } else { 0.0 }); }
                    missing.put(at, 0);
                    continue;
                }
                let (mut whole, mut sum) = (true, 0.0);
                for k in 0..levels {
                    let value = fractions.at(k * cells + at);
                    whole &= value.is_finite();
                    sum += if value.is_nan() { 0.0 } else { value };
                }
                missing.put(at, u8::from(!whole || sum <= 0.0));
            }
        });
        OK
    })
}

/// Soil fractions once every land column has some: `missing` columns take `fallback` (may be null when none is
/// marked), a land column that is still mostly category `water` takes the fractions of the nearest land column that is
/// not, land columns are divided by their sum, and `dominant` is the 1-based largest category.  `filled`: how many
/// columns were still water.
///
/// # Safety
/// As [`gpuwm_soil_columns_missing`]; `dominant` holds ny * nx values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_soil_columns_finish(
    fractions: *mut f64, levels: usize, ny: usize, nx: usize, land: *const u8, water: usize, missing: *const u8,
    fallback: *const f64, dominant: *mut f64, filled: *mut u64, workers: usize) -> i32 {
    guarded(|| {
        if fractions.is_null() || land.is_null() || missing.is_null() || dominant.is_null() || filled.is_null() {
            return ERR_NULL;
        }
        let cells = ny * nx;
        if water >= levels || cells == 0 || cells >= u32::MAX as usize { return ERR_DIMENSION; }
        let (fractions, land, missing) = (Shared(fractions), Shared::of(land), Shared::of(missing));
        let (fallback, dominant) = (Shared::of(fallback), Shared(dominant));
        let number = |value: f64| if value.is_nan() { 0.0 } else { value.clamp(f64::MIN, f64::MAX) };
        let (mut wet, mut dry) = (Vec::new(), vec![false; cells]);
        for at in 0..cells {
            if land.at(at) == 0 { continue; }
            if missing.at(at) != 0 {
                if fallback.is_null() { return ERR_NULL; }
                for k in 0..levels { fractions.put(k * cells + at, fallback.at(k * cells + at)); }
            }
            if largest(levels, |k| number(fractions.at(k * cells + at))) == water { wet.push(at) } else { dry[at] = true }
        }
        *filled = 0;
        if !wet.is_empty() && dry.contains(&true) {
            *filled = wet.len() as u64;
            let donor = donors(&dry, nx);
            for at in wet {
                for k in 0..levels { fractions.put(k * cells + at, fractions.at(k * cells + donor[at] as usize)); }
            }
        }
        run_ranges(cells, share(levels * cells, workers), |start, stop| {
            let mut column = vec![0.0; levels];
            for at in start..stop {
                for (k, value) in column.iter_mut().enumerate() { *value = fractions.at(k * cells + at); }
                if land.at(at) != 0 {
                    let sum = pairwise(&column);
                    for (k, value) in column.iter_mut().enumerate() { *value /= sum; fractions.put(k * cells + at, *value); }
                }
                dominant.put(at, largest(levels, |k| column[k]) as f64 + 1.0);
            }
        });
        OK
    })
}

/// How far the sum of a column's fractions, taken in the field's own precision, is from one at most; infinite where one
/// is not a number.
///
/// # Safety
/// `values` holds levels * cells values of `kind` 4 or 8 bytes.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_fraction_sums_off(
    values: *const u8, kind: u32, levels: usize, cells: usize, worst: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if values.is_null() || worst.is_null() { return ERR_NULL; }
        if (kind != 4 && kind != 8) || levels == 0 { return ERR_DIMENSION; }
        let most = AtomicU64::new(0f64.to_bits());
        let (single, double) = (Shared::of(values as *const f32), Shared::of(values as *const f64));
        run_ranges(cells, share(levels * cells, workers), |start, stop| {
            let mut far = 0f64;
            for at in start..stop {
                let sum = if kind == 4 { f64::from((1..levels).fold(single.at(at), |sum, k| sum + single.at(k * cells + at))) }
                    else { (1..levels).fold(double.at(at), |sum, k| sum + double.at(k * cells + at)) };
                let off = (sum - 1.0).abs();
                far = if off.is_nan() { f64::INFINITY } else { far.max(off) };
            }
            // Positive numbers sort by their bits.
            most.fetch_max(far.to_bits(), Ordering::Relaxed);
        });
        *worst = f64::from_bits(most.load(Ordering::Relaxed));
        OK
    })
}

/// The land mask (0 where the water categories hold half a cell) and the index of the dominant land-use category, water
/// categories excluded on land.  `water` and `lake` are 1-based, `lake` 0 for none; `mask_given` reads `mask` in place
/// of writing it.  A null `index` asks for the mask alone.
///
/// # Safety
/// `fractions` holds levels * cells values of `kind` 4 or 8 bytes, the planes `cells`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_land_index(
    fractions: *const u8, kind: u32, levels: usize, cells: usize, water: usize, lake: usize, mask: *mut f64,
    mask_given: u32, index: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if fractions.is_null() || mask.is_null() { return ERR_NULL; }
        if (kind != 4 && kind != 8) || water == 0 || water > levels || lake > levels { return ERR_DIMENSION; }
        let (fractions, wanted, mask, index) = (Field { at: fractions, kind }, !index.is_null(), Shared(mask), Shared(index));
        run_ranges(cells, share(levels * cells, workers), |start, stop| {
            let of = |category: usize, at| fractions.get((category - 1) * cells + at);
            for at in start..stop {
                let (sea, inland) = (of(water, at), if lake > 0 { of(lake, at) } else { 0.0 });
                if mask_given == 0 {
                    let wet = if kind == 4 { f64::from(sea as f32 + inland as f32) } else { sea + inland };
                    mask.put(at, if wet >= 0.5 { 0.0 } else { 1.0 });
                }
                if !wanted { continue; }
                index.put(at, if mask.at(at) < 0.5 { if lake > 0 && inland > sea { lake as f64 } else { water as f64 } } else {
                    largest(levels, |k| if k + 1 == water || k + 1 == lake { -1.0 } else { of(k + 1, at) }) as f64 + 1.0
                });
            }
        });
        OK
    })
}

/// real.exe's edits of category fractions: the lake's (1-based, 0 for none) joined to the water's, then a column of sea
/// ice (`ice` at or above `least` where `land` is not above a half) all of category `frozen`.  REFUSED where there is
/// such a column and no such category.
///
/// # Safety
/// `f` holds levels * cells values, the planes `cells`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_real_fractions_f32(
    f: *mut f32, levels: usize, cells: usize, land: *const f32, ice: *const f32, water: usize, lake: usize, frozen: usize,
    least: f32, workers: usize) -> i32 {
    guarded(|| {
        if f.is_null() || land.is_null() || ice.is_null() { return ERR_NULL; }
        if lake > levels || (lake > 0 && (water == 0 || water > levels)) { return ERR_DIMENSION; }
        let (f, land, ice, refused) = (Shared(f), Shared::of(land), Shared::of(ice), AtomicU64::new(0));
        let above_one = f32::from_bits(1f32.to_bits() + 1);
        run_ranges(cells, share(levels * cells, workers), |start, stop| {
            for at in start..stop {
                let cell = |category: usize| (category - 1) * cells + at;
                if lake > 0 {
                    let (sea, inland) = (f.at(cell(water)), f.at(cell(lake)));
                    let mut merged = sea + inland;
                    let part = |value: f32| (0.0..=1.0).contains(&value);
                    if merged == above_one && part(sea) && part(inland)
                        && (1..=levels).all(|k| k == water || k == lake || f.at(cell(k)) == 0.0) { merged = 1.0; }
                    f.put(cell(water), merged);
                    f.put(cell(lake), 0.0);
                }
                if !(land.at(at) > 0.5) && ice.at(at) >= least {
                    if frozen == 0 || frozen > levels { refused.store(1, Ordering::Relaxed); return; }
                    for k in 1..=levels { f.put(cell(k), if k == frozen { 1.0 } else { 0.0 }); }
                }
            }
        });
        if refused.load(Ordering::Relaxed) == 1 { REFUSED } else { OK }
    })
}

/// NumPy's `maximum` and `minimum`: a NaN of either side stays.
fn most(a: f32, b: f32) -> f32 { if a >= b || a.is_nan() { a } else { b } }
fn least(a: f32, b: f32) -> f32 { if a <= b || a.is_nan() { a } else { b } }

/// RUC's cold start (`ruclsminit`) of `cells` columns: liquid and frozen water of every soil level, the moisture
/// availability and the roughness.  `soil_rows` is (category, BB DRYSMC MAXSMC REFSMC SATPSI); `constants` the least
/// availability, the freezing point, the latent heat of melting, gravity and the ice's density ratio.
///
/// # Safety
/// The volumes hold levels * cells values, the planes `cells`, the tables 5 * soils and `kinds` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_ruc_cold_start_f32(
    t: *const f32, w: *const f32, soil: *const i32, use_: *const i32, ice: *const f32, levels: usize, cells: usize,
    soil_rows: *const f32, soils: usize, roughness_rows: *const f32, kinds: usize, water_soil: i32,
    constants: *const f32, liquid: *mut f32, frozen: *mut f32, availability: *mut f32, roughness: *mut f32,
    workers: usize) -> i32 {
    guarded(|| {
        if [t, w, ice, soil_rows, roughness_rows, constants, liquid, frozen, availability, roughness].iter()
            .any(|p| p.is_null()) || soil.is_null() || use_.is_null() { return ERR_NULL; }
        let [floor, freezing, melt, gravity, ratio]: [f32; 5] = std::array::from_fn(|n| *constants.add(n));
        let (soil_rows, rough) = (std::slice::from_raw_parts(soil_rows, 5 * soils),
                                  std::slice::from_raw_parts(roughness_rows, kinds));
        let (t, w, soil, use_, ice) = (Shared::of(t), Shared::of(w), Shared::of(soil), Shared::of(use_), Shared::of(ice));
        if (0..cells).any(|at| soil.at(at) < 1 || soil.at(at) as usize > soils || use_.at(at) < 1
                          || use_.at(at) as usize > kinds) { return ERR_DIMENSION; }
        let (liquid, frozen) = (Shared(liquid), Shared(frozen));
        let (availability, roughness) = (Shared(availability), Shared(roughness));
        run_ranges(cells, share(4 * levels * cells, workers), |start, stop| {
            for at in start..stop {
                let row = &soil_rows[5 * (soil.at(at) as usize - 1)..][..5];
                let [bb, dry, full, field, psi] = [row[0], row[1], row[2], row[3], row[4]];
                let (iced, wet) = (ice.at(at) > 0.0, soil.at(at) == water_soil);
                roughness.put(at, rough[use_.at(at) as usize - 1]);
                availability.put(at, if iced || wet { 1.0 }
                    else { most(floor, least(1.0, (w.at(at) - dry) / (field - dry))) });
                for k in 0..levels {
                    let cell = k * cells + at;
                    let (warmth, water) = (t.at(cell), w.at(cell));
                    let (mut thawed, mut solid) = (water, 0.0);
                    if iced { (thawed, solid) = (0.0, 1.0) }
                    else if wet { (thawed, solid) = (1.0, 0.0) }
                    else if logf(warmth / freezing) < 0.0 {
                        let base = melt * (warmth - freezing) / warmth / gravity / -psi;
                        let held = (full - dry + dry) * powf(base, -1.0 / bb);
                        thawed = least(most(0.0, held), water);
                        solid = (water - thawed) / ratio;
                    }
                    liquid.put(cell, thawed);
                    frozen.put(cell, solid);
                }
            }
        });
        OK
    })
}

/// The 1-based dominant category of every column, the lowest of equals.
///
/// # Safety
/// `values` holds levels * cells values of `kind` 4 or 8 bytes, `out` `cells`.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_dominant_category(
    values: *const u8, kind: u32, levels: usize, cells: usize, out: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if values.is_null() || out.is_null() { return ERR_NULL; }
        if (kind != 4 && kind != 8) || levels == 0 { return ERR_DIMENSION; }
        let (field, out) = (Field { at: values, kind }, Shared(out));
        run_ranges(cells, share(levels * cells, workers), |start, stop| {
            for at in start..stop {
                out.put(at, largest(levels, |k| field.get(k * cells + at)) as f64 + 1.0);
            }
        });
        OK
    })
}

/// How many cells are land (`land` at least a half), how many of them have a height other than zero, and how many have
/// land on all four sides inside the grid.
///
/// # Safety
/// The planes hold ny * nx values of `kinds` 4 or 8 bytes, `counts` three.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_land_heights(
    height: *const u8, land: *const u8, kinds: *const u32, ny: usize, nx: usize, counts: *mut u64) -> i32 {
    guarded(|| {
        if height.is_null() || land.is_null() || kinds.is_null() || counts.is_null() { return ERR_NULL; }
        let (height, land) = (Field { at: height, kind: *kinds }, Field { at: land, kind: *kinds.add(1) });
        let dry = |at: usize| land.get(at) >= 0.5;
        let mut found = [0u64; 3];
        for at in (0..ny * nx).filter(|&at| dry(at)) {
            found[0] += 1;
            found[1] += u64::from(height.get(at) != 0.0);
            let (row, column) = (at / nx, at % nx);
            let inside = row > 0 && row + 1 < ny && column > 0 && column + 1 < nx;
            found[2] += u64::from(inside && dry(at - nx) && dry(at + nx) && dry(at - 1) && dry(at + 1));
        }
        for (n, count) in found.into_iter().enumerate() { *counts.add(n) = count; }
        OK
    })
}

/// Category fractions of the tiles a Noah mosaic keeps: each tile's weight added to its category (1-based), a level a
/// category.  REFUSED where a tile's category is not one of them.
///
/// # Safety
/// `weights` and `index` hold tiles * cells values, `fractions` categories * cells.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_tiles_to_categories(
    weights: *const f32, index: *const i64, tiles: usize, cells: usize, fractions: *mut f32, categories: usize,
    workers: usize) -> i32 {
    guarded(|| {
        if weights.is_null() || index.is_null() || fractions.is_null() { return ERR_NULL; }
        if tiles == 0 || categories == 0 { return ERR_DIMENSION; }
        let (weights, index, fractions) = (Shared::of(weights), Shared::of(index), Shared(fractions));
        let outside = AtomicU64::new(0);
        run_ranges(cells, share((tiles + categories) * cells, workers), |start, stop| {
            for k in 0..categories {
                for at in start..stop { fractions.put(k * cells + at, 0.0); }
            }
            for tile in 0..tiles {
                for at in start..stop {
                    let category = index.at(tile * cells + at);
                    if category < 1 || category as u64 > categories as u64 {
                        outside.store(1, Ordering::Relaxed);
                        continue;
                    }
                    let to = (category as usize - 1) * cells + at;
                    fractions.put(to, fractions.at(to) + weights.at(tile * cells + at));
                }
            }
        });
        if outside.load(Ordering::Relaxed) == 0 { OK } else { REFUSED }
    })
}

/// Count contiguous water columns from the seam on rows where the outer column is land.
fn void_width(strip: &[i64], width: usize, west: bool, water: i64, min_rows: usize, threshold: f64) -> (usize, f64) {
    let reach = width - 1;
    let reference = if west { 0 } else { reach };
    let land: Vec<_> = strip.chunks_exact(width)
        .filter(|row| row[reference] >= 0 && row[reference] != water).collect();
    if land.len() < min_rows { return (0, 1.0); }
    let mut least: f64 = 1.0;
    for d in 0..reach {
        let col = if west { reach - d } else { d };
        let share = land.iter().filter(|row| row[col] == water).count() as f64 / land.len() as f64;
        if share < threshold { return (d, least); }
        least = least.min(share);
    }
    (reach, least)
}

/// Fill missing soil at the date line. Each row is a single west-to-east sequence,
/// so comparing donor distances across the seam also handles a one-sided void.
///
/// # Safety
/// `west` and `east` are disjoint writable arrays of `rows * width` i64 categories.
/// `counts` has room for three sizes and `least` for one f64.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_repair_soil_void(
    west: *mut i64, east: *mut i64, rows: usize, width: usize, water: i64,
    min_rows: usize, threshold: f64, counts: *mut usize, least: *mut f64, workers: usize) -> i32 {
    guarded(|| {
        if west.is_null() || east.is_null() || counts.is_null() || least.is_null() { return ERR_NULL; }
        let Some(n) = rows.checked_mul(width) else { return ERR_DIMENSION; };
        if width < 2 || min_rows == 0 || n > isize::MAX as usize / 8 { return ERR_DIMENSION; }
        let (w, e) = (Shared(west), Shared(east));
        let (nw, sw) = void_width(w.block(0, n), width, true, water, min_rows, threshold);
        let (ne, se) = void_width(e.block(0, n), width, false, water, min_rows, threshold);
        let filled = AtomicU64::new(0);
        if nw + ne != 0 {
            run_ranges(rows, share(n, workers), |start, end| {
                let mut hits = 0;
                let land = |v: &i64| *v >= 0 && *v != water;
                for j in start..end {
                    let left = w.block_mut(j * width, (j + 1) * width);
                    let right = e.block_mut(j * width, (j + 1) * width);
                    let (outside_w, void_w) = left.split_at_mut(width - nw);
                    let (void_e, outside_e) = right.split_at_mut(ne);
                    let west = outside_w.iter().rev().position(land).map(|d| (d, outside_w[outside_w.len() - 1 - d]));
                    let east = outside_e.iter().position(land).map(|d| (d, outside_e[d]));
                    for (k, cell) in void_w.iter_mut().chain(void_e).enumerate() {
                        if *cell != water { continue; }
                        *cell = match (west, east) {
                            (Some((dw, a)), Some((de, b))) => if k + 1 + dw <= nw + ne - k + de { a } else { b },
                            (Some((_, a)), None) | (None, Some((_, a))) => a,
                            (None, None) => continue,
                        };
                        hits += 1;
                    }
                }
                filled.fetch_add(hits, Ordering::Relaxed);
            });
        }
        *counts = nw;
        *counts.add(1) = ne;
        *counts.add(2) = filled.into_inner() as usize;
        *least = sw.min(se);
        OK
    })
}

/// Exchange a strip of an integer geography tile and the native i64 repair buffer.
/// A north-to-south tile has a negative pitch in the south-to-north working view.
///
/// # Safety
/// `strip` holds rows * columns i64s, `tile` points to the first logical row
/// with `columns` adjacent words per row. The two ranges are disjoint. Only
/// the destination (`tile` for write != 0) needs to be writable.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_category_strip(
    tile: *mut u8, pitch: isize, bytes: usize, big: u32, signed: u32, strip: *mut i64,
    rows: usize, columns: usize, write: u32) -> i32 {
    guarded(|| {
        if tile.is_null() || strip.is_null() { return ERR_NULL; }
        if !matches!(bytes, 1 | 2 | 4) { return ERR_DIMENSION; }
        let shift = 64 - bytes * 8;
        for j in 0..rows {
            let row = tile.offset(j as isize * pitch);
            for i in 0..columns {
                let word = row.add(i * bytes);
                let value = strip.add(j * columns + i);
                if write != 0 {
                    let buf = if big != 0 { (*value << shift).to_be_bytes() } else { (*value).to_le_bytes() };
                    std::ptr::copy_nonoverlapping(buf.as_ptr(), word, bytes);
                } else {
                    let mut buf = [0u8; 8];
                    std::ptr::copy_nonoverlapping(word, buf.as_mut_ptr(), bytes);
                    let high = if big != 0 { i64::from_be_bytes(buf) } else { i64::from_le_bytes(buf) << shift };
                    *value = if signed != 0 { high >> shift } else { ((high as u64) >> shift) as i64 };
                }
            }
        }
        OK
    })
}

/// Repair the three suspect columns on the date line. Only the two inland
/// columns vote, so changing an earlier row cannot affect a later vote.
///
/// # Safety
/// `last` and `first` hold two and three i64 categories per row. `wet`
/// lists `classes` category IDs. `changes` has room for three records of
/// four i64s per row and `count` holds the number written. Buffers are disjoint.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_repair_category_seam(
    last: *mut i64, first: *mut i64, rows: usize, wet: *const i64, classes: usize,
    water: i64, changes: *mut i64, count: *mut usize) -> i32 {
    guarded(|| {
        if last.is_null() || first.is_null() || wet.is_null() || changes.is_null() || count.is_null() { return ERR_NULL; }
        if rows > isize::MAX as usize / 96 || classes > isize::MAX as usize / 8 { return ERR_DIMENSION; }
        let last = std::slice::from_raw_parts_mut(last, rows * 2);
        let first = std::slice::from_raw_parts_mut(first, rows * 3);
        let wet = std::slice::from_raw_parts(wet, classes);
        let mut changed = 0;
        for j in 0..rows {
            let mut hood = [0; 6];
            let mut n = 0;
            for y in j.saturating_sub(1)..(j + 2).min(rows) {
                for value in [last[2 * y], first[3 * y + 2]] {
                    if value >= 0 {
                        hood[n] = value;
                        n += 1;
                    }
                }
            }
            let hood = &hood[..n];
            let mut land = 0;
            let (mut best, mut common) = (0, 0);
            for &value in hood {
                if !wet.contains(&value) {
                    land += 1;
                    let votes = hood.iter().filter(|&&v| v == value).count();
                    // The old sorted list chose the lowest category on a tie.
                    if votes > best || (votes == best && value < common) {
                        best = votes;
                        common = value;
                    }
                }
            }
            for k in 0..3 {
                let side = if k == 0 { last[j * 2] } else { first[j * 3 + 2] };
                let cell = if k == 0 { &mut last[j * 2 + 1] } else { &mut first[j * 3 + k - 1] };
                let was = *cell;
                if was < 0 || !wet.contains(&was) { continue; }
                let now = if land * 2 > n {
                    if side >= 0 && !wet.contains(&side) { side } else { common }
                } else if was != water && side >= 0 && !hood.contains(&was) {
                    side
                } else { continue; };
                if now != was {
                    *cell = now;
                    let record = [j as i64, k as i64, was, now];
                    std::ptr::copy_nonoverlapping(record.as_ptr(), changes.add(4 * changed), 4);
                    changed += 1;
                }
            }
        }
        *count = changed;
        OK
    })
}
