//! Large frames, a band of rows at a time.
//!
//! An import holds about a dozen 3-D fields of its frame at 8 bytes a point, and as many again while its products are
//! computed. A band of rows read as a file of its own ([`WrfFile::open_band`]) gives every product of its columns, so
//! a frame too large to hold is read and computed band by band and its 2-D planes are joined.
//!
//! THE BREAKAGE THIS PREVENTS (gpuwm-hex, 22 Dec 2026): the whole-globe view of a moving 3 km run is a frame of
//! 1582 x 792 x 59 points. Its import held 13 to 17 GB, two hours of it at once, and a host with 16 GB free ran out of
//! memory with everything else that ran on it.

use std::ops::Range;

use wrf_core::WrfFile;

/// Bytes one frame's import holds for each 3-D point (`wrf_process`, FrameBudget).
pub const FRAME_BYTES_PER_POINT: u64 = 352;
/// A frame priced at no more than this is imported whole.
const WHOLE_FRAME_BYTES: u64 = 512 << 20;
/// What the bands computed at once may be priced at together, by the host's free memory: the last row whose first
/// number (bytes free) is there. More bands at once never change a value, only the memory and the seconds.
/// The rows below [`SIDE_BY_SIDE_BYTES`] keep an import's peak under that of one band of 2 GiB after another, which
/// every host ran before: the bands, the chunks they share and the planes made beside them are held together.
/// MEASURED (700 x 630 x 49 points, all maps, peak of the program, 29 Dec 2026): 2634 MB before; 3117 MB with 1.5 GiB
/// here, 2518 with 1 GiB, 2263 with 768 MiB and 1862 with 512 MiB, at 77 to 85 CPU seconds each.
const AT_ONCE_BYTES: [(u64, u64); 4] = [(0, 1 << 29), (16 << 30, 3 << 28), (48 << 30, SIDE_BY_SIDE_BYTES), (96 << 30, 6 << 30)];
/// From this much for one frame's bands on, several frames in bands are imported side by side.
const SIDE_BY_SIDE_BYTES: u64 = 3 << 30;
/// MiB in place of the table's row.
const AT_ONCE_ENV: &str = "RUSTWX_IMPORT_AT_ONCE_MIB";
/// Decoded chunks held for the bands that share them, as a part of what those bands are priced at.
const SHARED_CHUNKS_PART: u64 = 2;
/// Bands computed at once at most: each is parallel inside, so more only narrow the bands and read more halo.
const MOST_AT_ONCE: usize = 8;
/// Rows read beyond each side of a band: the horizontal derivatives (vorticity, updraft helicity) read one.
const HALO_ROWS: usize = 2;
/// Bands narrower than this read more halo than frame.
const FEWEST_ROWS: usize = 16;
/// Bands are not cut narrower than this only to have more of them at once.
const NARROW_ROWS: usize = 24;
/// `0` imports every frame whole; another number is the rows of a band, whatever the frame's size.
pub const BAND_ROWS_ENV: &str = "RUSTWX_IMPORT_BAND_ROWS";

/// One band: the rows it answers for, and the rows it reads to do so.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Band {
    pub keep: Range<usize>,
    pub read: Range<usize>,
}

impl Band {
    /// The rows it answers for, counted from the first row it reads, as cells of a plane `nx` wide.
    pub fn kept_cells(&self, nx: usize) -> Range<usize> {
        (self.keep.start - self.read.start) * nx..(self.keep.end - self.read.start) * nx
    }
}

fn asked_rows() -> Option<usize> {
    std::env::var(BAND_ROWS_ENV).ok()?.trim().parse().ok()
}

fn frame_bytes(nx: usize, ny: usize, nz: usize) -> u64 {
    (nx as u64).saturating_mul(ny as u64).saturating_mul(nz.max(1) as u64).saturating_mul(FRAME_BYTES_PER_POINT)
}

/// What the bands of a frame may be priced at together on this host ([`AT_ONCE_BYTES`]), settled once.
fn at_once_bytes() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        if let Some(mib) = std::env::var(AT_ONCE_ENV).ok().and_then(|text| text.trim().parse::<u64>().ok()) {
            return mib << 20;
        }
        at_once_of(rusty_weather::host_memory::available_bytes().unwrap_or(0))
    })
}

/// The row of [`AT_ONCE_BYTES`] for a host with `free` bytes free.
fn at_once_of(free: u64) -> u64 {
    AT_ONCE_BYTES.iter().rev().find(|(least, _)| free >= *least).map_or(AT_ONCE_BYTES[0].1, |row| row.1)
}

/// Whether this host has room for several frames in bands beside each other; without it they go one after another.
pub fn frames_side_by_side() -> bool {
    at_once_bytes() >= SIDE_BY_SIDE_BYTES
}

/// How a frame is cut: the rows of a band and how many bands are computed at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Cut {
    rows: usize,
    at_once: usize,
}

/// The cut of a frame of this size, or `None` for a frame imported whole. As many bands at once as a third of the
/// threads (a band's own loops fill the rest, and wider bands read less halo), each at least [`FEWEST_ROWS`], together within `bytes`.
fn cut(nx: usize, ny: usize, nz: usize, asked: Option<usize>, threads: usize, bytes: u64) -> Option<Cut> {
    let room = ((bytes / frame_bytes(nx, 1, nz).max(1)) as usize).min(ny);
    let lanes = threads.div_ceil(3).min(MOST_AT_ONCE).min(room / (NARROW_ROWS + 2 * HALO_ROWS)).max(1);
    let rows = match asked {
        Some(rows) => rows,
        None if frame_bytes(nx, ny, nz) <= WHOLE_FRAME_BYTES => 0,
        None => (room / lanes).saturating_sub(2 * HALO_ROWS).max(FEWEST_ROWS),
    };
    (rows > 0 && rows < ny).then(|| Cut { rows, at_once: (room / (rows + 2 * HALO_ROWS)).clamp(1, lanes) })
}

fn cut_of(file: &WrfFile) -> Option<Cut> {
    if file.is_band() || file.column_sample().is_some() || file.ny_stag != file.ny + 1 {
        return None;
    }
    cut(file.nx, file.ny, file.nz, asked_rows(), rayon::current_num_threads(), at_once_bytes())
}

/// The bands of a frame of `ny` rows, of about `rows` rows each.
fn split(ny: usize, rows: usize) -> Vec<Band> {
    let count = ny.div_ceil(rows);
    (0..count)
        .map(|k| {
            let keep = ny * k / count..ny * (k + 1) / count;
            let read = keep.start.saturating_sub(HALO_ROWS)..(keep.end + HALO_ROWS).min(ny);
            Band { keep, read }
        })
        .collect()
}

/// The bands `file` is imported in, or `None` for one imported whole: a frame of an ordinary size, a column sample
/// or a band itself.
pub fn of(file: &WrfFile) -> Option<Vec<Band>> {
    cut_of(file).map(|cut| split(file.ny, cut.rows))
}

/// `work(index, band)` for every band of `bands`, the next one started as soon as one of the bands at once is done;
/// `done(index, result)` takes the results in the bands' order. The first failure ends it.
///
/// Called on a thread of the shared pool it takes the bands one after another: a pool thread that waited for other
/// bands' threads would be one the bands cannot use, and every one of them waiting would never end.
///
/// Each band has a thread of its own that waits while its parallel parts run on the shared pool, so the parts of a
/// band that run on one thread stand beside those of the others instead of holding every core.
pub fn run<T: Send>(
    file: &WrfFile,
    bands: &[Band],
    work: impl Fn(usize, &Band) -> Result<T, String> + Sync,
    done: impl FnMut(usize, T) -> Result<(), String> + Send,
) -> Result<(), String> {
    struct Joining<T, D> {
        done: D,
        next: usize,
        early: std::collections::BTreeMap<usize, T>,
        failed: Option<String>,
    }
    let on_the_pool = rayon::current_thread_index().is_some();
    let at_once = cut_of(file).filter(|_| !on_the_pool).map_or(1, |cut| cut.at_once).min(bands.len()).max(1);
    let taken = std::sync::atomic::AtomicUsize::new(0);
    let joining = std::sync::Mutex::new(Joining { done, next: 0, early: Default::default(), failed: None });
    let lock = || joining.lock().unwrap_or_else(|poison| poison.into_inner());
    let lane = || loop {
        let index = taken.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if index >= bands.len() || lock().failed.is_some() {
            return;
        }
        let result = work(index, &bands[index]);
        let joining = &mut *lock();
        match result {
            Ok(value) => {
                joining.early.insert(index, value);
            }
            Err(error) => {
                joining.failed.get_or_insert(error);
            }
        }
        while joining.failed.is_none() {
            let Some(value) = joining.early.remove(&joining.next) else { break };
            joining.failed = (joining.done)(joining.next, value).err();
            joining.next += 1;
        }
    };
    if at_once == 1 {
        lane();
    } else {
        std::thread::scope(|scope| -> Result<(), String> {
            for _ in 0..at_once {
                rustwx_render::threads::builder()
                    .name("rw-import-band".to_string())
                    .spawn_scoped(scope, || {
                        crate::wrf_process::lower_import_thread_priority();
                        lane()
                    })
                    .map_err(|error| format!("could not start a band's thread: {error}"))?;
            }
            Ok(())
        })?;
    }
    joining.into_inner().unwrap_or_else(|poison| poison.into_inner()).failed.map_or(Ok(()), Err)
}

/// Most bytes of decoded chunks held for bands that share them ([`WrfFile::share_chunks`]).
pub fn shared_chunk_bytes() -> usize {
    (at_once_bytes() / SHARED_CHUNKS_PART) as usize
}

/// What one import of a frame of `cells` columns and `levels` levels is budgeted: a frame imported in bands holds one
/// band's 3-D fields and the whole hour's planes (`HOUR_BYTES_PER_CELL`).
pub fn import_bytes(cells: usize, levels: usize, banded: bool) -> u64 {
    if !banded {
        return frame_bytes(cells, 1, levels);
    }
    at_once_bytes().saturating_add(at_once_bytes() / SHARED_CHUNKS_PART).saturating_add((cells as u64).saturating_mul(HOUR_BYTES_PER_CELL))
}

/// The finished hour of a frame, for each column: its 2-D planes, its 37-level volumes and what the shared recipes make
/// of them. MEASURED (1600 x 801 x 55 points, 225 fields, 22 Dec 2026): 4.9 GiB at the peak, bands included.
const HOUR_BYTES_PER_CELL: u64 = 2400;

/// `columns(file)`, planes of `file`'s columns one after another (`[planes, ny, nx]` in one list), for the whole frame:
/// computed band by band on a frame [`of`] splits, else on the file itself.
pub fn planes<F>(file: &WrfFile, columns: F) -> Result<Vec<f32>, String>
where
    F: Fn(&WrfFile) -> Result<Vec<f32>, String> + Sync,
{
    let Some(bands) = of(file) else {
        return columns(file);
    };
    let mut parts = Vec::with_capacity(bands.len());
    let read = |_: usize, band: &Band| {
        let part = file.open_band(band.read.clone()).map_err(|error| error.to_string())?;
        let values = columns(&part)?;
        let cells = part.ny * part.nx;
        if cells == 0 || values.len() % cells != 0 {
            return Err(format!("a band of {cells} columns gave {} values", values.len()));
        }
        Ok((band.kept_cells(file.nx), cells, values))
    };
    run(file, &bands, read, |_, part| {
        parts.push(part);
        Ok(())
    })?;
    let count = parts[0].2.len() / parts[0].1;
    if parts.iter().any(|(_, cells, values)| values.len() / cells != count) {
        return Err("the bands of one frame gave different planes".to_string());
    }
    let mut out = Vec::with_capacity(count * file.ny * file.nx);
    for plane in 0..count {
        for (kept, cells, values) in &parts {
            out.extend_from_slice(&values[plane * cells..][kept.clone()]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bands_cover_every_row_once_and_read_their_neighbours() {
        for (ny, rows) in [(792, 65), (100, 16), (17, 16), (33, 1)] {
            let bands = split(ny, rows);
            assert_eq!(bands.iter().flat_map(|band| band.keep.clone()).collect::<Vec<_>>(), (0..ny).collect::<Vec<_>>());
            for band in &bands {
                assert!(band.keep.len() <= rows);
                assert_eq!(band.read.start, band.keep.start.saturating_sub(HALO_ROWS));
                assert_eq!(band.read.end, (band.keep.end + HALO_ROWS).min(ny));
                assert_eq!(band.kept_cells(3).len(), 3 * band.keep.len());
            }
        }
    }

    #[test]
    fn a_large_frame_is_split_within_its_memory_and_a_small_one_is_not() {
        let gib = 1u64 << 30;
        let rows = |nx, ny, nz, asked, threads, bytes| cut(nx, ny, nz, asked, threads, bytes);
        // The whole-globe view of a 3 km run, 37.7 GB of a host at two hours before bands.
        for (threads, bytes) in [(1, 3 * gib / 4), (10, 3 * gib / 4), (24, 6 * gib)] {
            for (nx, ny, nz) in [(1582, 792, 59), (1799, 1059, 50), (700, 630, 49), (450, 369, 49)] {
                let cut = rows(nx, ny, nz, None, threads, bytes).unwrap();
                assert!(cut.rows >= FEWEST_ROWS && cut.at_once <= threads.div_ceil(3), "{cut:?}");
                assert!(cut.at_once as u64 * frame_bytes(nx, cut.rows + 2 * HALO_ROWS, nz) <= bytes, "{cut:?}");
            }
        }
        assert_eq!([0, 15, 16, 47, 48, 95, 96, 500].map(|free| at_once_of(free * gib) >> 20), [512, 512, 768, 768, 3072, 3072, 6144, 6144]);
        assert_eq!(rows(100, 100, 49, None, 10, gib), None);
        assert_eq!(import_bytes(300 * 300, 49, false), frame_bytes(300, 300, 49));
        assert_eq!(rows(1582, 792, 59, Some(0), 10, gib), None);
        assert_eq!(rows(300, 300, 49, Some(40), 10, gib).map(|cut| cut.rows), Some(40));
        assert_eq!(rows(300, 30, 49, Some(40), 10, gib), None);
    }
}
