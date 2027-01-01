//! Whole blocks of memory compared and copied by the worker pool, and the ground a history file's coordinates span
//! (gpuwm/core/thompson_runtime.py, gpuwm/ingest/prepared_store.py, gpuwm/render.py).
use std::sync::atomic::{AtomicBool, Ordering};

use crate::parallel::run_ranges;
use crate::snow_points::{floor_mod, share};
use crate::soil_fields::{guarded, least, most, Field, Shared};
use crate::{ERR_DIMENSION, ERR_NULL, OK};

/// Whether two blocks hold the same bytes.
///
/// # Safety
/// Both blocks hold `bytes` bytes.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_same_bytes(a: *const u8, b: *const u8, bytes: usize, same: *mut u32, workers: usize) -> i32 {
    guarded(|| {
        if same.is_null() || (bytes > 0 && (a.is_null() || b.is_null())) { return ERR_NULL; }
        let (a, b, other) = (Shared::of(a), Shared::of(b), AtomicBool::new(false));
        run_ranges(bytes, share(bytes / 8, workers), |start, stop| {
            if a.block(start, stop) != b.block(start, stop) { other.store(true, Ordering::Relaxed); }
        });
        *same = u32::from(!other.into_inner());
        OK
    })
}

/// Copies a block.
///
/// # Safety
/// Both blocks hold `bytes` bytes and do not overlap.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_copy_bytes(from: *const u8, to: *mut u8, bytes: usize, workers: usize) -> i32 {
    guarded(|| {
        if bytes == 0 { return OK; }
        if from.is_null() || to.is_null() { return ERR_NULL; }
        let (from, to) = (Shared::of(from), Shared(to));
        run_ranges(bytes, share(bytes / 8, workers), |start, stop| {
            to.block_mut(start, stop).copy_from_slice(from.block(start, stop));
        });
        OK
    })
}

/// Whether two fields of one type (f32 or f64 by `kind`) hold equal values; a NaN equals nothing.
///
/// # Safety
/// Both fields hold `cells` values.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_same_values(
    a: *const u8, b: *const u8, kind: u32, cells: usize, same: *mut u32, workers: usize) -> i32 {
    guarded(|| {
        if same.is_null() || (cells > 0 && (a.is_null() || b.is_null())) { return ERR_NULL; }
        let (a, b, other) = (Field { at: a, kind }, Field { at: b, kind }, AtomicBool::new(false));
        run_ranges(cells, share(cells, workers), |start, stop| {
            if (start..stop).any(|at| a.get(at) != b.get(at)) { other.store(true, Ordering::Relaxed); }
        });
        *same = u32::from(!other.into_inner());
        OK
    })
}

/// The span of a grid's latitudes and of its longitudes, unwrapped about the first cell: south, north, west, east.
///
/// # Safety
/// Both fields (f32 or f64 by `kinds`) hold `cells` values, `out` four.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_coordinate_span(
    latitude: *const u8, longitude: *const u8, kinds: *const u32, cells: usize, out: *mut f64) -> i32 {
    guarded(|| {
        if cells == 0 { return ERR_DIMENSION; }
        if latitude.is_null() || longitude.is_null() || kinds.is_null() || out.is_null() { return ERR_NULL; }
        let (lat, lon) = (Field { at: latitude, kind: *kinds }, Field { at: longitude, kind: *kinds.add(1) });
        let anchor = lon.get(0);
        let unwrapped = |at: usize| floor_mod(lon.get(at) - anchor + 180.0, 360.0) - 180.0 + anchor;
        let mut span = [lat.get(0), lat.get(0), unwrapped(0), unwrapped(0)];
        for at in 1..cells {
            let (y, x) = (lat.get(at), unwrapped(at));
            span = [least(span[0], y), most(span[1], y), least(span[2], x), most(span[3], x)];
        }
        for (n, value) in span.into_iter().enumerate() { *out.add(n) = value; }
        OK
    })
}

/// Does any paired coordinate lie in the closed box? A box can cross the date line.
/// Test latitude first so most cells need no longitude arithmetic.
///
/// # Safety
/// The two aligned fields hold `cells` numbers each. `kinds` holds two byte widths,
/// `bounds` holds west, south, east, north and `out` points to one writable flag.
#[no_mangle]
pub unsafe extern "C" fn gpuwm_grid_intersects_box(
    latitude: *const u8, longitude: *const u8, kinds: *const u32, cells: usize,
    bounds: *const f64, out: *mut u32, workers: usize) -> i32 {
    guarded(|| {
        if kinds.is_null() || bounds.is_null() || out.is_null()
            || (cells != 0 && (latitude.is_null() || longitude.is_null())) { return ERR_NULL; }
        if !matches!(*kinds, 4 | 8) || !matches!(*kinds.add(1), 4 | 8) { return ERR_DIMENSION; }
        let lat = Field { at: latitude, kind: *kinds };
        let lon = Field { at: longitude, kind: *kinds.add(1) };
        let wrap = |x: f64| floor_mod(x + 180.0, 360.0) - 180.0;
        let (west, south) = (wrap(*bounds), *bounds.add(1));
        let (east, north) = (wrap(*bounds.add(2)), *bounds.add(3));
        let hit = AtomicBool::new(false);
        run_ranges(cells, share(cells, workers), |start, stop| {
            if hit.load(Ordering::Relaxed) { return; }
            for i in start..stop {
                let y = lat.get(i);
                if !(south <= y && y <= north) { continue; }
                let x = wrap(lon.get(i));
                let inside = if west <= east { west <= x && x <= east } else { west <= x || x <= east };
                if inside {
                    hit.store(true, Ordering::Relaxed);
                    break;
                }
            }
        });
        *out = u32::from(hit.into_inner());
        OK
    })
}
