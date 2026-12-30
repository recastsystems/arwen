//! What every map of one domain and one canvas has in common, made once and used by all of them: the grid's pixel
//! positions, the pixels the grid covers, the background with its fills, the base map's strokes.
//!
//! Products are drawn side by side, one a worker. Each worker used to keep its own copy, found again by hashing every
//! coordinate and every base map point for every map. Here a map finds the shared one by the identity of its lists
//! ([`SharedVec`]), or by their bits when a caller made them anew, and the first map to need a thing makes it while the
//! others wait for it.
//!
//! Work done here never runs on the rayon pool: a pool worker that waits on its own parallel job picks up another
//! map, and that map would then wait on the very thing the worker is making. It runs on threads of its own.

use crate::overlay::{MapExtent, ProjectedGrid};
use crate::shared::same_bits;
use image::RgbaImage;
use std::sync::{Arc, Mutex, OnceLock};

pub(crate) type PixelPoints = Arc<[Option<(f32, f32)>]>;

/// A small list of shared things, the last used at the end. Kept while their bytes stay under a bound; the newest is
/// kept whatever its size, because the maps being drawn hold it anyway.
pub(crate) struct Kept<T> {
    entries: Mutex<Vec<(Arc<T>, usize)>>,
    most: usize,
    most_bytes: usize,
}

impl<T> Kept<T> {
    pub(crate) const fn new(most: usize, most_bytes: usize) -> Self {
        Self { entries: Mutex::new(Vec::new()), most, most_bytes }
    }

    /// The entry `same` accepts, or the one `make` gives. `quick` is asked under the lock and must be cheap; `same`,
    /// which may read whole fields, is asked outside it.
    pub(crate) fn get_or(
        &self,
        quick: impl Fn(&T) -> bool,
        same: impl Fn(&T) -> bool,
        bytes: usize,
        make: impl FnOnce() -> T,
    ) -> Arc<T> {
        let others: Vec<Arc<T>> = {
            let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(at) = entries.iter().rposition(|(entry, _)| quick(entry)) {
                let entry = entries.remove(at);
                let found = Arc::clone(&entry.0);
                entries.push(entry);
                return found;
            }
            entries.iter().rev().map(|(entry, _)| Arc::clone(entry)).collect()
        };
        if let Some(found) = others.into_iter().find(|entry| same(entry)) {
            return found;
        }
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((found, _)) = entries.iter().rfind(|(entry, _)| quick(entry)) {
            return Arc::clone(found);
        }
        let made = Arc::new(make());
        entries.push((Arc::clone(&made), bytes));
        while entries.len() > 1
            && (entries.len() > self.most || entries.iter().map(|(_, bytes)| bytes).sum::<usize>() > self.most_bytes)
        {
            entries.remove(0);
        }
        made
    }
}

/// `count` items cut into runs, each run made by a thread of its own, joined in order.
pub(crate) fn on_own_threads<T: Send>(count: usize, least: usize, make: impl Fn(std::ops::Range<usize>) -> Vec<T> + Sync) -> Vec<T> {
    let threads = rayon::current_num_threads().clamp(1, 16).min(count / least.max(1)).max(1);
    if threads == 1 {
        return make(0..count);
    }
    let run = count.div_ceil(threads);
    let make = &make;
    std::thread::scope(|scope| {
        let parts: Vec<_> = (0..threads)
            .map(|k| crate::threads::spawn_scoped(scope, move || make((k * run).min(count)..((k + 1) * run).min(count))))
            .collect();
        let mut all = Vec::with_capacity(count);
        for part in parts {
            match part.join() {
                Ok(part) => all.extend(part),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        all
    })
}

/// One grid on one map rectangle.
pub(crate) struct GridOnMap {
    grid: ProjectedGrid,
    extent: MapExtent,
    map_w: u32,
    map_h: u32,
    pixels: OnceLock<PixelPoints>,
    coverage: OnceLock<Arc<RgbaImage>>,
    squares: OnceLock<Option<crate::rasterize::PixelSquares>>,
}

pub(crate) fn extent_bits(extent: &MapExtent) -> [u64; 4] {
    [extent.x_min.to_bits(), extent.x_max.to_bits(), extent.y_min.to_bits(), extent.y_max.to_bits()]
}

static GRIDS: Kept<GridOnMap> = Kept::new(if cfg!(test) { 256 } else { 4 }, 256 << 20);

/// `grid` on a map of `map_w` by `map_h` pixels showing `extent`: the one all maps of this size share.
pub(crate) fn grid_on_map(grid: &ProjectedGrid, extent: &MapExtent, map_w: u32, map_h: u32) -> Arc<GridOnMap> {
    let shape = |kept: &GridOnMap| {
        (kept.grid.nx, kept.grid.ny, kept.map_w, kept.map_h) == (grid.nx, grid.ny, map_w, map_h)
            && extent_bits(&kept.extent) == extent_bits(extent)
    };
    GRIDS.get_or(
        |kept| shape(kept) && kept.grid.x.is_same(&grid.x) && kept.grid.y.is_same(&grid.y),
        |kept| shape(kept) && same_bits(&kept.grid.x, &grid.x) && same_bits(&kept.grid.y, &grid.y),
        (grid.x.len() + grid.y.len()) * size_of::<f64>()
            + grid.x.len() * size_of::<Option<(f32, f32)>>()
            + map_w as usize * map_h as usize * (4 + crate::rasterize::PixelSquares::BYTES_A_PIXEL),
        || GridOnMap {
            grid: grid.clone(),
            extent: extent.clone(),
            map_w,
            map_h,
            pixels: OnceLock::new(),
            coverage: OnceLock::new(),
            squares: OnceLock::new(),
        },
    )
}

impl GridOnMap {
    /// Where each grid point lies on the map, `None` outside it.
    pub(crate) fn pixels(&self) -> &PixelPoints {
        self.pixels.get_or_init(|| {
            let (x, y) = (&self.grid.x[..], &self.grid.y[..]);
            on_own_threads(x.len().min(y.len()), 1 << 16, |run| {
                x[run.clone()]
                    .iter()
                    .zip(&y[run])
                    .map(|(&x, &y)| {
                        self.extent
                            .to_pixel(x, y, self.map_w, self.map_h)
                            .filter(|(px, py)| px.is_finite() && py.is_finite())
                            .map(|(px, py)| (px as f32, py as f32))
                    })
                    .collect()
            })
            .into()
        })
    }

    /// Each pixel's square of a grid that lies bent on the map; None where squares are folded or overlap.
    pub(crate) fn squares(&self) -> Option<&crate::rasterize::PixelSquares> {
        self.squares
            .get_or_init(|| {
                crate::rasterize::PixelSquares::new(self.grid.ny, self.grid.nx, self.pixels(), self.map_w, self.map_h)
            })
            .as_ref()
    }

    /// The pixels the grid's cells cover, whatever the values on them.
    pub(crate) fn coverage(&self) -> &Arc<RgbaImage> {
        self.coverage.get_or_init(|| {
            Arc::new(crate::rasterize::rasterize_projected_coverage_mask(
                self.grid.ny, self.grid.nx, self.pixels(), self.map_w, self.map_h,
            ))
        })
    }
}
