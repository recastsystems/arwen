//! Hours held in memory by the process that computed them.
//!
//! A render that imports a frame and draws it in the same process wrote every plane compressed to a scratch store and
//! inflated each of them again to draw it. With [`hold`] on, an hour's 2-D planes stay in memory as the reader would
//! return them, bit for bit, and its file holds the header and the variable list alone, so every check of a run
//! (manifest, grid, times, variables) reads what it always read. A process that did not compute the hour finds no
//! planes in such a file and says so by the variable's name; a store that is kept is written in full, never this way.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::format::{RwsHourMeta, TILE_X, TILE_Y};

type Planes = Arc<HashMap<String, Arc<[f32]>>>;

#[derive(Default)]
struct Held {
    /// Bytes of planes that may be held; 0 holds none.
    most_bytes: u64,
    bytes: u64,
    hours: HashMap<(String, String, u16), Planes>,
}

fn held() -> MutexGuard<'static, Held> {
    static HELD: std::sync::LazyLock<Mutex<Held>> = std::sync::LazyLock::new(Default::default);
    HELD.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Hold the planes of the hours this process writes from now on, up to `most_bytes` of them together, until it ends;
/// an hour that no longer fits is written in full.
pub fn hold(most_bytes: u64) {
    held().most_bytes = most_bytes;
}

/// Whether hours are held: their store is this process's own scratch, so what only another reader wants (the sounding
/// volumes) need not be written.
pub fn holding() -> bool {
    held().most_bytes > 0
}

/// Bytes of planes this process may come to hold ([`hold`]): what an import leaves free beside its own.
pub fn held_at_most() -> u64 {
    held().most_bytes
}

/// Whether an hour of `planes` planes of `cells` cells fits, and room for it if so.
pub(crate) fn reserve(planes: usize, cells: usize) -> bool {
    let bytes = (planes as u64).saturating_mul(cells as u64).saturating_mul(4);
    let mut held = held();
    if held.bytes.saturating_add(bytes) > held.most_bytes {
        return false;
    }
    held.bytes += bytes;
    true
}

/// The planes of the hour `meta` describes, in the room [`reserve`]d for them; those of an earlier writing of it go.
pub(crate) fn keep(meta: &RwsHourMeta, planes: HashMap<String, Arc<[f32]>>) {
    let mut held = held();
    if let Some(before) = held.hours.insert((meta.model.clone(), meta.run.clone(), meta.forecast_hour), Arc::new(planes)) {
        held.bytes = held.bytes.saturating_sub(before.values().map(|plane| 4 * plane.len() as u64).sum());
    }
}

/// The planes held of the hour `meta` describes.
pub(crate) fn planes_of(meta: &RwsHourMeta) -> Option<Planes> {
    held().hours.get(&(meta.model.clone(), meta.run.clone(), meta.forecast_hour)).cloned()
}

/// `values` as a reader of the store returns them ([`crate::codec::encode_f32_tile`]): a tile with no finite value is
/// missing throughout, and one whose values all compare equal holds one of them.
pub(crate) fn as_read(values: &[f32], nx: usize, ny: usize) -> Arc<[f32]> {
    use rayon::prelude::*;
    let mut out: Arc<[f32]> = Arc::from(values);
    let Some(plane) = Arc::get_mut(&mut out) else { return out };
    plane.par_chunks_mut(TILE_Y * nx.max(1)).enumerate().for_each(|(ty, rows)| {
        for x0 in (0..nx).step_by(TILE_X) {
            let x1 = (x0 + TILE_X).min(nx);
            let (mut low, mut high, mut valid, mut missing) = (f32::INFINITY, f32::NEG_INFINITY, 0usize, false);
            for row in rows.chunks(nx) {
                for &value in &row[x0..x1] {
                    if value.is_finite() {
                        low = low.min(value);
                        high = high.max(value);
                        valid += 1;
                    } else {
                        missing = true;
                    }
                }
            }
            let one = match (valid, missing) {
                (0, _) => f32::NAN,
                // The zeros of a tile that holds both signs compare equal: the codec's own scan says which it keeps.
                (_, false) if low == high => {
                    let tile: Vec<f32> = rows.chunks(nx).flat_map(|row| row[x0..x1].iter().copied()).collect();
                    crate::codec::scan_values(&tile).valid_min
                }
                _ => continue,
            };
            debug_assert!(ty * TILE_Y < ny);
            rows.chunks_mut(nx).for_each(|row| row[x0..x1].fill(one));
        }
    });
    out
}
