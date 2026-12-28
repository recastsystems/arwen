//! Reading values: any regular selection of any variable, many cores, straight into the caller's memory.
//!
//! A request becomes jobs of a few MiB (a piece of a contiguous variable, a batch of rows, one chunk) that workers
//! take from one list, so a single large variable and many small ones both fill the cores. A chunk of which only a
//! part is wanted is kept decoded for the next read (levels read one by one from a compressed variable).

use super::hdf5::ZSTD;
use super::hdf5::{Heaps, Layout, H5};
use super::hdf5_index::ChunkMap;
use super::model::{NcFile, Place, StoredType, Var};
use super::{damaged, unsupported, ReadError, Result};
use crate::types::NcType;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Largest single read; also how far apart two rows may be and still share one read.
const PIECE: u64 = 4 << 20;
const GAP: u64 = 64 << 10;
/// Below this many bytes a request stays on the calling thread.
const ALONE: u64 = 512 << 10;
/// Decoded chunks kept for one file.
const CACHE_BYTES: usize = 256 << 20;

/// One selection of one variable: `start`, `count` and `stride` per dimension, row-major into `out`.
pub struct SlabRequest<'a> {
    pub var: usize,
    pub start: &'a [u64],
    pub count: &'a [u64],
    pub stride: &'a [u64],
    pub out: &'a mut [u8],
}

/// Turn stored bytes into the machine's own order, in place.
pub(crate) fn to_native(raw: &mut [u8], size: usize, big: bool) {
    if big == cfg!(target_endian = "big") {
        return;
    }
    macro_rules! swap {
        ($t:ty, $n:literal) => {
            for v in raw.chunks_exact_mut($n) {
                let x = <$t>::from_ne_bytes((&*v).try_into().unwrap()).swap_bytes();
                v.copy_from_slice(&x.to_ne_bytes());
            }
        };
    }
    match size {
        2 => swap!(u16, 2),
        4 => swap!(u32, 4),
        8 => swap!(u64, 8),
        _ => {}
    }
}

// ------------------------------------------------------------------- cache

type Key = (usize, u64);

#[derive(Default)]
pub(crate) struct ChunkCache {
    kept: Mutex<Kept>,
}

#[derive(Default)]
struct Kept {
    chunks: HashMap<Key, (u64, Arc<Vec<u8>>)>,
    bytes: usize,
    clock: u64,
}

impl ChunkCache {
    fn get(&self, key: Key) -> Option<Arc<Vec<u8>>> {
        let mut k = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        k.clock += 1;
        let now = k.clock;
        k.chunks.get_mut(&key).map(|slot| {
            slot.0 = now;
            slot.1.clone()
        })
    }

    fn put(&self, key: Key, chunk: Arc<Vec<u8>>) {
        if chunk.len() > CACHE_BYTES / 2 {
            return;
        }
        let mut k = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        k.clock += 1;
        let now = k.clock;
        k.bytes += chunk.len();
        if let Some((_, old)) = k.chunks.insert(key, (now, chunk)) {
            k.bytes -= old.len();
        }
        while k.bytes > CACHE_BYTES {
            let Some(oldest) = k.chunks.iter().min_by_key(|(_, v)| v.0).map(|(key, _)| *key) else { break };
            if let Some((_, old)) = k.chunks.remove(&oldest) {
                k.bytes -= old.len();
            }
        }
    }
}

// -------------------------------------------------------------------- jobs

#[derive(Clone, Copy)]
struct Out(*mut u8);
// Every job writes its own elements of the caller's array and nothing else.
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

/// Rows at a regular distance, one after the other in the output.
struct Rows {
    /// First byte in the file and how many bytes the job spans there.
    offset: u64,
    span: u64,
    /// Offset of each row inside the span.
    at: Vec<u64>,
    /// A row is `runs` pieces of `run` bytes, `step` bytes apart.
    runs: usize,
    run: usize,
    step: usize,
    out: Out,
    size: usize,
    big: bool,
}

struct ChunkJob {
    request: usize,
    number: u64,
    at: Vec<u64>,
}

enum Job {
    /// Contiguous here and there.
    Piece { offset: u64, len: usize, out: Out, size: usize, big: bool },
    Rows(Rows),
    Chunk(ChunkJob),
}

/// What the chunk jobs of one request share.
struct ChunkPlan<'a> {
    var_index: usize,
    var: &'a Var,
    layout: &'a super::hdf5::H5Layout,
    chunk: &'a [u64],
    map: &'a ChunkMap,
    start: Vec<u64>,
    /// Selected elements that exist on disk (an unlimited dimension may be longer than the variable).
    count: Vec<u64>,
    stride: Vec<u64>,
    out: Out,
    /// Bytes between neighbours along each axis of the output.
    out_step: Vec<usize>,
    element: usize,
    big: bool,
}

fn default_fill(ty: StoredType, element: usize) -> Vec<u8> {
    match ty {
        StoredType::Plain(t) => match t {
            NcType::Byte => vec![(-127i8) as u8],
            NcType::Char => vec![0],
            NcType::Short => (-32767i16).to_ne_bytes().to_vec(),
            NcType::Int => (-2147483647i32).to_ne_bytes().to_vec(),
            NcType::Float => 0x7cf00000u32.to_ne_bytes().to_vec(),
            NcType::Double => 0x479e000000000000u64.to_ne_bytes().to_vec(),
            NcType::UByte => vec![255],
            NcType::UShort => u16::MAX.to_ne_bytes().to_vec(),
            NcType::UInt => u32::MAX.to_ne_bytes().to_vec(),
            NcType::Int64 => (i64::MIN + 2).to_ne_bytes().to_vec(),
            NcType::UInt64 => (u64::MAX - 1).to_ne_bytes().to_vec(),
        },
        _ => vec![0; element],
    }
}

fn fill_all(out: &mut [u8], value: &[u8]) {
    if value.iter().all(|&b| b == value[0]) {
        out.fill(value[0]);
    } else {
        for v in out.chunks_exact_mut(value.len()) {
            v.copy_from_slice(value);
        }
    }
}

/// Copy `count` elements per axis between two strided layouts (steps in bytes).
///
/// # Safety
/// Both pointers must cover every element the counts and steps reach.
unsafe fn copy_nd(src: *const u8, src_step: &[usize], dst: *mut u8, dst_step: &[usize], count: &[u64], size: usize) {
    if count.contains(&0) {
        return;
    }
    let mut run = size;
    let mut k = count.len();
    while k > 0 && ((src_step[k - 1] == run && dst_step[k - 1] == run) || count[k - 1] == 1) {
        run *= count[k - 1] as usize;
        k -= 1;
    }
    if k == 0 {
        unsafe { std::ptr::copy_nonoverlapping(src, dst, run) };
        return;
    }
    let (n, s, d) = (count[k - 1] as usize, src_step[k - 1], dst_step[k - 1]);
    let mut at = vec![0u64; k - 1];
    let (mut from, mut to) = (0usize, 0usize);
    loop {
        unsafe {
            let (mut p, mut q) = (src.add(from), dst.add(to));
            macro_rules! each {
                ($t:ty) => {
                    for i in 0..n {
                        (q.add(i * d) as *mut $t).write_unaligned((p.add(i * s) as *const $t).read_unaligned());
                    }
                };
            }
            match run {
                1 => each!(u8),
                2 => each!(u16),
                4 => each!(u32),
                8 => each!(u64),
                _ => {
                    for i in 0..n {
                        std::ptr::copy_nonoverlapping(p, q, run);
                        if i + 1 < n {
                            p = p.add(s);
                            q = q.add(d);
                        }
                    }
                }
            }
        }
        let mut axis = k - 1;
        loop {
            if axis == 0 {
                return;
            }
            axis -= 1;
            at[axis] += 1;
            from += src_step[axis];
            to += dst_step[axis];
            if at[axis] < count[axis] {
                break;
            }
            from -= src_step[axis] * count[axis] as usize;
            to -= dst_step[axis] * count[axis] as usize;
            at[axis] = 0;
        }
    }
}

impl NcFile {
    fn check(&self, r: &SlabRequest<'_>) -> Result<(&Var, usize)> {
        let Some(var) = self.vars.get(r.var) else {
            return Err(ReadError::Usage(format!("{}: no variable number {}", self.name(), r.var)));
        };
        let element = match (&var.place, var.ty) {
            (_, StoredType::Other) => {
                return unsupported(format!(
                    "{}: variable {} holds a user-defined type, which this reader does not decode",
                    self.name(),
                    var.name
                ));
            }
            (Place::Hdf5(l), _) => l.element,
            (Place::Classic { .. }, ty) => ty.stored_size(),
        };
        let rank = var.shape.len();
        if r.start.len() != rank || r.count.len() != rank || r.stride.len() != rank {
            return Err(ReadError::Usage(format!("{}: variable {} has {rank} dimensions", self.name(), var.name)));
        }
        let mut bytes = element as u64;
        for axis in 0..rank {
            let (s, n, step, len) = (r.start[axis], r.count[axis], r.stride[axis], var.shape[axis]);
            let last = n.checked_sub(1).map_or(Some(0), |n| n.checked_mul(step).and_then(|v| v.checked_add(s)));
            if step == 0 || (n > 0 && last.is_none_or(|l| l >= len)) {
                return Err(ReadError::Usage(format!(
                    "{}: variable {} is {len} long in dimension {axis}; elements {s} to {} were asked for",
                    self.name(),
                    var.name,
                    last.map_or("2^64".into(), |l| l.to_string())
                )));
            }
            bytes = match bytes.checked_mul(n) {
                Some(b) => b,
                None => return Err(ReadError::Usage(format!("{}: a request of more than 2^64 bytes", self.name()))),
            };
        }
        if bytes != r.out.len() as u64 {
            return Err(ReadError::Usage(format!(
                "{}: variable {} needs {bytes} bytes of room, and there are {}",
                self.name(),
                var.name,
                r.out.len()
            )));
        }
        Ok((var, element))
    }

    pub(crate) fn hdf5(&self) -> Option<H5<'_>> {
        self.h5.map(|sup| H5 { storage: &self.storage, sup })
    }

    pub(crate) fn chunk_map<'a>(&'a self, var: &Var, layout: &'a super::hdf5::H5Layout) -> Result<&'a ChunkMap> {
        let made = layout.chunks.get_or_init(|| {
            let h = self.hdf5().ok_or_else(|| "not an HDF5 file".to_string())?;
            super::hdf5_index::chunk_map(&h, &var.name, layout).map_err(|e| e.to_string())
        });
        match made {
            Ok(map) => Ok(map),
            Err(message) => damaged(message.clone()),
        }
    }

    /// Read every request, on at most `threads` cores (0: all of them).
    pub fn read(&self, requests: &mut [SlabRequest<'_>], threads: usize) -> Result<()> {
        let mut jobs: Vec<Job> = Vec::new();
        let mut plans: Vec<Option<ChunkPlan<'_>>> = Vec::new();
        let mut bytes = 0u64;
        for r in requests.iter_mut() {
            let (var, element) = self.check(r)?;
            plans.push(None);
            if r.out.is_empty() {
                continue;
            }
            bytes += r.out.len() as u64;
            let out = Out(r.out.as_mut_ptr());
            match &var.place {
                Place::Classic { begin, record } => {
                    let mut step = vec![0u64; var.shape.len()];
                    let mut n = element as u64;
                    for axis in (0..step.len()).rev() {
                        step[axis] = if axis == 0 && *record { self.record_stride } else { n };
                        n *= var.shape[axis];
                    }
                    rows(r, *begin, &step, element, true, out, &mut jobs);
                }
                Place::Hdf5(l) => {
                    let unwritten = || l.fill.clone().unwrap_or_else(|| vec![0; element]);
                    match &l.layout {
                        Layout::Compact(data) => {
                            let need = super::hdf5::product(&var.shape).map(|n| n * element as u64);
                            if need != Some(data.len() as u64) {
                                return damaged(format!("{}: variable {} is not all there", self.name(), var.name));
                            }
                            let steps = row_steps(&var.shape, element);
                            let mut from = 0usize;
                            let mut src_step = Vec::new();
                            for axis in 0..steps.len() {
                                from += r.start[axis] as usize * steps[axis];
                                src_step.push(r.stride[axis] as usize * steps[axis]);
                            }
                            let to = row_steps(r.count, element);
                            unsafe { copy_nd(data.as_ptr().add(from), &src_step, out.0, &to, r.count, element) };
                            to_native(r.out, element, var.big_endian);
                        }
                        Layout::Contiguous { address, size } => {
                            if *address == super::hdf5::UNDEF {
                                let mut value = unwritten();
                                to_native(&mut value, element, var.big_endian);
                                fill_all(r.out, &value);
                                continue;
                            }
                            let need = super::hdf5::product(&var.shape).and_then(|n| n.checked_mul(element as u64));
                            if need.is_none_or(|n| n > *size) {
                                return damaged(format!(
                                    "{}: variable {} has {size} bytes where {} are due",
                                    self.name(),
                                    var.name,
                                    need.unwrap_or(u64::MAX)
                                ));
                            }
                            let step: Vec<u64> =
                                row_steps(&var.shape, element).into_iter().map(|s| s as u64).collect();
                            let base = self.h5.map_or(0, |s| s.base);
                            rows(r, base.saturating_add(*address), &step, element, var.big_endian, out, &mut jobs);
                        }
                        Layout::Chunked { chunk, .. } => {
                            let read = |id| [1, 2, 3, 32000].contains(&id) || (cfg!(feature = "zstd") && id == ZSTD);
                            if let Some(f) = l.filters.iter().find(|f| !read(f.id)) {
                                return unsupported(format!(
                                    "{}: variable {} is stored with the {} filter, which this reader does not decode \
                                     (it decodes deflate, zstd, shuffle, fletcher32 and lzf)",
                                    self.name(),
                                    var.name,
                                    f.name
                                ));
                            }
                            let mut count = r.count.to_vec();
                            for axis in 0..count.len() {
                                if r.start[axis] >= l.extent[axis] {
                                    count[axis] = 0;
                                } else {
                                    let there = (l.extent[axis] - r.start[axis]).div_ceil(r.stride[axis]);
                                    count[axis] = count[axis].min(there);
                                }
                            }
                            if count != r.count {
                                // Records this variable was never extended to.
                                let value = var.fill.clone().unwrap_or_else(|| default_fill(var.ty, element));
                                fill_all(r.out, &value);
                            }
                            if count.contains(&0) {
                                continue;
                            }
                            let map = self.chunk_map(var, l)?;
                            let plan = ChunkPlan {
                                var_index: r.var,
                                var,
                                layout: l.as_ref(),
                                chunk,
                                map,
                                start: r.start.to_vec(),
                                stride: r.stride.to_vec(),
                                out,
                                out_step: row_steps(r.count, element),
                                count,
                                element,
                                big: var.big_endian,
                            };
                            chunks(&plan, plans.len() - 1, &mut jobs);
                            *plans.last_mut().unwrap() = Some(plan);
                        }
                    }
                }
            }
        }
        run(self, &jobs, &plans, bytes, threads)
    }

    /// Text values (NC_STRING), one per selected element.
    pub fn read_text(&self, var: usize, start: &[u64], count: &[u64], stride: &[u64]) -> Result<Vec<Vec<u8>>> {
        let Some(v) = self.vars.get(var) else {
            return Err(ReadError::Usage(format!("{}: no variable number {var}", self.name())));
        };
        let element = match (&v.place, v.ty) {
            (Place::Hdf5(l), StoredType::Text | StoredType::FixedText(_)) => l.element,
            _ => return Err(ReadError::Usage(format!("{}: variable {} is not text", self.name(), v.name))),
        };
        let n = super::hdf5::product(count).unwrap_or(u64::MAX);
        if n > super::hdf5::product(&v.shape).unwrap_or(0) {
            return Err(ReadError::Usage(format!("{}: variable {} is smaller than that", self.name(), v.name)));
        }
        let mut raw = vec![0u8; n as usize * element];
        self.read(&mut [SlabRequest { var, start, count, stride, out: &mut raw }], 0)?;
        let h = self.hdf5().unwrap();
        let mut heaps = Heaps::default();
        raw.chunks_exact(element)
            .map(|d| match v.ty {
                StoredType::Text => h.vlen(d, &mut heaps),
                _ => Ok(d[..d.iter().position(|&b| b == 0).unwrap_or(d.len())].to_vec()),
            })
            .collect()
    }

    /// The stored bytes of one chunk, as they are on disk.
    pub(crate) fn stored_chunk(&self, address: u64, size: u64) -> Result<Vec<u8>> {
        let mut raw = vec![0u8; size as usize];
        self.storage.read_into(self.h5.map_or(0, |s| s.base) + address, &mut raw)?;
        Ok(raw)
    }
}

fn row_steps(shape: &[u64], element: usize) -> Vec<usize> {
    let mut step = vec![element; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        step[axis] = step[axis + 1] * shape[axis + 1].max(1) as usize;
    }
    step
}

/// Jobs for a variable whose elements lie at regular distances in the file.
fn rows(r: &SlabRequest<'_>, begin: u64, step: &[u64], size: usize, big: bool, out: Out, jobs: &mut Vec<Job>) {
    let rank = step.len();
    let mut run = size as u64;
    let mut k = rank;
    while k > 0 && ((step[k - 1] == run && r.stride[k - 1] == 1) || r.count[k - 1] == 1) {
        run *= r.count[k - 1];
        k -= 1;
    }
    let first = begin + (0..rank).map(|a| r.start[a] * step[a]).sum::<u64>();
    // The innermost axis that is not contiguous makes regular rows when its pieces are close together.
    let (mut runs, mut apart) = (1u64, run);
    if k > 0 && r.stride[k - 1] * step[k - 1] <= GAP + run {
        runs = r.count[k - 1];
        apart = r.stride[k - 1] * step[k - 1];
        k -= 1;
    }
    let most = if runs > 1 { (PIECE / apart).clamp(1, runs) } else { 1 };
    let total: u64 = r.count[..k].iter().product();
    let mut at = vec![0u64; k];
    let mut open: Option<Rows> = None;
    let mut done = 0usize;
    for _ in 0..total {
        let row = first + (0..k).map(|a| at[a] * r.stride[a] * step[a]).sum::<u64>();
        let mut from = 0u64;
        while from < runs {
            let n = most.min(runs - from);
            let offset = row + from * apart;
            let span = (n - 1) * apart + run;
            let bytes = (n * run) as usize;
            let to = Out(unsafe { out.0.add(done) });
            done += bytes;
            from += n;
            if n == 1 && run >= PIECE / 4 {
                jobs.extend(open.take().map(Job::Rows));
                let mut p = 0u64;
                while p < run {
                    let len = (run - p).min(PIECE);
                    let out = Out(unsafe { to.0.add(p as usize) });
                    jobs.push(Job::Piece { offset: offset + p, len: len as usize, out, size, big });
                    p += len;
                }
                continue;
            }
            if let Some(o) = &mut open {
                let end = o.offset + o.span;
                if offset >= end && offset - end <= GAP && offset + span - o.offset <= PIECE && o.runs == n as usize {
                    o.at.push(offset - o.offset);
                    o.span = offset + span - o.offset;
                    continue;
                }
            }
            jobs.extend(open.take().map(Job::Rows));
            open = Some(Rows {
                offset,
                span,
                at: vec![0],
                runs: n as usize,
                run: run as usize,
                step: apart as usize,
                out: to,
                size,
                big,
            });
        }
        for axis in (0..k).rev() {
            at[axis] += 1;
            if at[axis] < r.count[axis] {
                break;
            }
            at[axis] = 0;
        }
    }
    jobs.extend(open.map(Job::Rows));
}

/// One job per chunk the selection touches.
fn chunks(p: &ChunkPlan<'_>, request: usize, jobs: &mut Vec<Job>) {
    let rank = p.chunk.len();
    // Along each axis, the chunks that hold at least one selected element.
    let mut touched: Vec<Vec<u64>> = Vec::with_capacity(rank);
    for a in 0..rank {
        let mut list = Vec::new();
        if p.stride[a] <= p.chunk[a] {
            let first = p.start[a] / p.chunk[a];
            let last = (p.start[a] + (p.count[a] - 1) * p.stride[a]) / p.chunk[a];
            list.extend(first..=last);
        } else {
            list.extend((0..p.count[a]).map(|i| (p.start[a] + i * p.stride[a]) / p.chunk[a]));
        }
        touched.push(list);
    }
    let grid: Vec<u64> = p.layout.extent.iter().zip(p.chunk).map(|(e, c)| e.div_ceil(*c)).collect();
    let total: usize = touched.iter().map(|t| t.len()).product();
    let mut at = vec![0usize; rank];
    for _ in 0..total {
        let chunk: Vec<u64> = (0..rank).map(|a| touched[a][at[a]]).collect();
        let number = chunk.iter().zip(&grid).fold(0u64, |n, (c, g)| n * g + c);
        jobs.push(Job::Chunk(ChunkJob { request, number, at: chunk }));
        for axis in (0..rank).rev() {
            at[axis] += 1;
            if at[axis] < touched[axis].len() {
                break;
            }
            at[axis] = 0;
        }
    }
}

#[derive(Default)]
struct Worker {
    raw: Vec<u8>,
    a: Vec<u8>,
    b: Vec<u8>,
}

/// Cores this process may use.
pub(crate) fn cores() -> usize {
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CORES.get_or_init(|| {
        let own = std::env::var("GPUWM_NC_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok());
        let all = std::thread::available_parallelism().map_or(1, |n| n.get());
        own.filter(|&n| n > 0).unwrap_or(all)
    })
}

/// Hand `0..n` out to workers; the first error stops the rest.
pub(crate) fn parallel<W: Default>(
    n: usize,
    threads: usize,
    work: impl Fn(usize, &mut W) -> Result<()> + Sync,
) -> Result<()> {
    let threads = threads.min(n).max(1);
    if threads == 1 {
        let mut w = W::default();
        return (0..n).try_for_each(|i| work(i, &mut w));
    }
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let failed: Mutex<Option<ReadError>> = Mutex::new(None);
    let body = || {
        let mut w = W::default();
        while !stop.load(Ordering::Relaxed) {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                return;
            }
            if let Err(e) = work(i, &mut w) {
                stop.store(true, Ordering::Relaxed);
                failed.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(e);
            }
        }
    };
    std::thread::scope(|s| {
        for _ in 1..threads {
            // A process at its thread limit still reads, on the threads it has.
            if std::thread::Builder::new().name("nc-read".into()).spawn_scoped(s, &body).is_err() {
                break;
            }
        }
        body();
    });
    match failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn run(file: &NcFile, jobs: &[Job], plans: &[Option<ChunkPlan<'_>>], bytes: u64, threads: usize) -> Result<()> {
    if jobs.is_empty() {
        return Ok(());
    }
    // A small piece of a large chunk still costs the whole chunk.
    let mut cost = bytes;
    for p in plans.iter().flatten() {
        let n = jobs.len() as u64;
        cost = cost.max(n * p.chunk.iter().product::<u64>() * p.element as u64);
    }
    let threads = if cost < ALONE { 1 } else if threads == 0 { cores() } else { threads };
    parallel(jobs.len(), threads, |i, w: &mut Worker| match &jobs[i] {
        Job::Piece { offset, len, out, size, big } => {
            let to = unsafe { std::slice::from_raw_parts_mut(out.0, *len) };
            file.storage.read_into(*offset, to)?;
            to_native(to, *size, *big);
            Ok(())
        }
        Job::Rows(r) => {
            w.raw.resize(r.span as usize, 0);
            file.storage.read_into(r.offset, &mut w.raw)?;
            let row = r.runs * r.run;
            for (i, &at) in r.at.iter().enumerate() {
                let to = unsafe { r.out.0.add(i * row) };
                let from = unsafe { w.raw.as_ptr().add(at as usize) };
                unsafe { copy_nd(from, &[r.step], to, &[r.run], &[r.runs as u64], r.run) };
            }
            let to = unsafe { std::slice::from_raw_parts_mut(r.out.0, r.at.len() * row) };
            to_native(to, r.size, r.big);
            Ok(())
        }
        Job::Chunk(j) => chunk_job(file, plans[j.request].as_ref().unwrap(), j, w),
    })
}

fn chunk_job(file: &NcFile, p: &ChunkPlan<'_>, j: &ChunkJob, w: &mut Worker) -> Result<()> {
    let rank = p.chunk.len();
    let steps = row_steps(p.chunk, p.element);
    let (mut from, mut to) = (0usize, 0usize);
    let mut count = vec![0u64; rank];
    let mut src_step = vec![0usize; rank];
    let mut whole = true;
    for a in 0..rank {
        let low = j.at[a] * p.chunk[a];
        let high = low + p.chunk[a];
        // The first and one past the last selected index that falls in this chunk.
        let i0 = low.saturating_sub(p.start[a]).div_ceil(p.stride[a]);
        let i1 = (high - p.start[a]).div_ceil(p.stride[a]).min(p.count[a]);
        count[a] = i1 - i0;
        from += (p.start[a] + i0 * p.stride[a] - low) as usize * steps[a];
        to += i0 as usize * p.out_step[a];
        src_step[a] = p.stride[a] as usize * steps[a];
        whole &= count[a] == p.chunk[a].min(p.layout.extent[a] - low);
    }
    let bytes = p.chunk.iter().product::<u64>() as usize * p.element;
    let out = unsafe { p.out.0.add(to) };
    // Is this chunk one run of the output, so that it can be decoded in place?
    let mut in_place = from == 0 && (0..rank).all(|a| count[a] == p.chunk[a]);
    let mut run = p.element;
    for a in (0..rank).rev() {
        in_place &= count[a] == 1 || p.out_step[a] == run;
        run *= count[a] as usize;
    }
    let Some(c) = p.map.get(j.number) else {
        let mut value = p.layout.fill.clone().unwrap_or_else(|| vec![0; p.element]);
        to_native(&mut value, p.element, p.big);
        unsafe { copy_nd(value.as_ptr(), &vec![0; rank], out, &p.out_step, &count, p.element) };
        return Ok(());
    };
    let key = (p.var_index, j.number);
    if let Some(chunk) = if whole { None } else { file.cache.get(key) } {
        unsafe { copy_nd(chunk.as_ptr().add(from), &src_step, out, &p.out_step, &count, p.element) };
        return Ok(());
    }
    let base = file.h5.map_or(0, |s| s.base);
    let read = Read { file, var: p.var, layout: p.layout, mask: c.mask, bytes, element: p.element, big: p.big };
    if in_place {
        let to = unsafe { std::slice::from_raw_parts_mut(out, bytes) };
        if p.layout.filters.is_empty() {
            file.storage.read_into(base + c.address, to)?;
            to_native(to, p.element, p.big);
            return Ok(());
        }
        w.raw.resize(c.size as usize, 0);
        file.storage.read_into(base + c.address, &mut w.raw)?;
        return read.decode(w, to);
    }
    w.raw.resize(c.size as usize, 0);
    file.storage.read_into(base + c.address, &mut w.raw)?;
    let mut chunk = std::mem::take(&mut w.b);
    chunk.resize(bytes, 0);
    read.decode(w, &mut chunk)?;
    unsafe { copy_nd(chunk.as_ptr().add(from), &src_step, out, &p.out_step, &count, p.element) };
    if whole {
        w.b = chunk;
    } else {
        file.cache.put(key, Arc::new(chunk));
    }
    Ok(())
}

struct Read<'a> {
    file: &'a NcFile,
    var: &'a Var,
    layout: &'a super::hdf5::H5Layout,
    mask: u32,
    bytes: usize,
    element: usize,
    big: bool,
}

impl Read<'_> {
    fn wrong<T>(&self, why: &str) -> Result<T> {
        damaged(format!("{}: a chunk of variable {} is damaged: {why}", self.file.name(), self.var.name))
    }

    /// Undo the filters of the chunk in `w.raw` into `out`, which is exactly one chunk.
    fn decode(&self, w: &mut Worker, out: &mut [u8]) -> Result<()> {
        let filters: Vec<_> =
            self.layout.filters.iter().enumerate().filter(|(i, _)| self.mask & (1 << i) == 0).map(|(_, f)| f).collect();
        // Bytes before each filter ran, in the order they ran.
        let mut size = self.bytes;
        let mut sizes = Vec::with_capacity(filters.len());
        let mut known = true;
        for f in &filters {
            sizes.push(if known { Some(size) } else { None });
            match f.id {
                1 | 32000 | ZSTD => known = false,
                3 => size += 4,
                _ => {}
            }
        }
        for (i, f) in filters.iter().enumerate().rev() {
            // The filter that ran first is undone last, straight into `out`.
            let last = i == 0;
            let want = sizes[i];
            match f.id {
                1 => {
                    let Some(want) = want else { return self.wrong("two compressions, one on the other") };
                    let to = if last { &mut out[..] } else { sized(&mut w.a, want) };
                    self.inflate(&w.raw, to)?;
                }
                ZSTD => {
                    let Some(want) = want else { return self.wrong("two compressions, one on the other") };
                    let to = if last { &mut out[..] } else { sized(&mut w.a, want) };
                    self.zstd(&w.raw, to)?;
                }
                32000 => {
                    let Some(want) = want else { return self.wrong("two compressions, one on the other") };
                    let to = if last { &mut out[..] } else { sized(&mut w.a, want) };
                    if !lzf(&w.raw, to) {
                        return self.wrong("its lzf bytes do not decode");
                    }
                }
                2 => {
                    let element = f.values.first().map_or(self.element, |&v| v as usize).max(1);
                    let to = if last { &mut out[..] } else { sized(&mut w.a, w.raw.len()) };
                    if to.len() != w.raw.len() {
                        return self.wrong(&format!("{} bytes where {} are due", w.raw.len(), to.len()));
                    }
                    unshuffle(&w.raw, to, element);
                }
                3 => {
                    let Some(body) = w.raw.len().checked_sub(4) else { return self.wrong("too short") };
                    let stored = u32::from_le_bytes(w.raw[body..].try_into().unwrap());
                    let sum = fletcher32(&w.raw[..body]);
                    // HDF5 before 1.6.3 stored the two halves with their bytes the other way round.
                    let old = ((sum & 0x00ff_00ff) << 8) | ((sum >> 8) & 0x00ff_00ff);
                    if stored != sum && stored != old {
                        return self.wrong("it fails its checksum");
                    }
                    if last {
                        if body != out.len() {
                            return self.wrong(&format!("{body} bytes where {} are due", out.len()));
                        }
                        out.copy_from_slice(&w.raw[..body]);
                    } else {
                        w.raw.truncate(body);
                        continue;
                    }
                }
                _ => return unsupported(format!("{}: the {} filter", self.file.name(), f.name)),
            }
            if last {
                to_native(out, self.element, self.big);
                return Ok(());
            }
            std::mem::swap(&mut w.raw, &mut w.a);
        }
        // Every filter was skipped for this chunk.
        if w.raw.len() != out.len() {
            return self.wrong(&format!("{} bytes where {} are due", w.raw.len(), out.len()));
        }
        out.copy_from_slice(&w.raw);
        to_native(out, self.element, self.big);
        Ok(())
    }

    #[cfg(not(feature = "zstd"))]
    fn zstd(&self, _raw: &[u8], _out: &mut [u8]) -> Result<()> {
        unsupported(format!("{}: this program is built without the zstd filter", self.file.name()))
    }

    #[cfg(feature = "zstd")]
    fn zstd(&self, raw: &[u8], out: &mut [u8]) -> Result<()> {
        let mut decoder = ruzstd::decoding::FrameDecoder::new();
        match decoder.decode_all(raw, out) {
            Ok(n) if n == out.len() => {}
            Ok(n) => return self.wrong(&format!("its zstd stream holds {n} bytes where {} are due", out.len())),
            Err(e) => return self.wrong(&format!("its zstd stream does not decode ({e})")),
        }
        if decoder.get_checksum_from_data().is_some_and(|sum| decoder.get_calculated_checksum() != Some(sum)) {
            return self.wrong("its zstd stream fails its checksum");
        }
        Ok(())
    }

    fn inflate(&self, raw: &[u8], out: &mut [u8]) -> Result<()> {
        let mut z = flate2::Decompress::new(true);
        match z.decompress(raw, out, flate2::FlushDecompress::Finish) {
            Ok(flate2::Status::StreamEnd) if z.total_out() == out.len() as u64 => Ok(()),
            Ok(flate2::Status::StreamEnd) => {
                self.wrong(&format!("it inflates to {} bytes where {} are due", z.total_out(), out.len()))
            }
            Ok(_) => self.wrong(&format!("its deflate stream does not end within the {} bytes that are due", out.len())),
            Err(e) => self.wrong(&format!("its deflate stream does not decode ({e})")),
        }
    }
}

fn sized(v: &mut Vec<u8>, n: usize) -> &mut [u8] {
    v.resize(n, 0);
    v
}

fn unshuffle(raw: &[u8], out: &mut [u8], element: usize) {
    let n = raw.len() / element;
    let whole = n * element;
    macro_rules! planes {
        ($($p:ident $i:literal),*) => {{
            $(let $p = &raw[$i * n..($i + 1) * n];)*
            for (k, v) in out[..whole].chunks_exact_mut(element).enumerate() {
                $(v[$i] = $p[k];)*
            }
        }};
    }
    match element {
        1 => out[..whole].copy_from_slice(&raw[..whole]),
        2 => planes!(p0 0, p1 1),
        4 => unshuffle4(raw, &mut out[..whole], n),
        8 => planes!(p0 0, p1 1, p2 2, p3 3, p4 4, p5 5, p6 6, p7 7),
        _ => {
            for b in 0..element {
                for (k, v) in raw[b * n..(b + 1) * n].iter().enumerate() {
                    out[k * element + b] = *v;
                }
            }
        }
    }
    // Bytes after the last whole element were left where they were.
    out[whole..].copy_from_slice(&raw[whole..]);
}

/// Four-byte elements, 32 at a time in a form the compiler turns into byte shuffles.
fn unshuffle4(raw: &[u8], out: &mut [u8], n: usize) {
    let (p0, rest) = raw.split_at(n);
    let (p1, rest) = rest.split_at(n);
    let (p2, p3) = rest.split_at(n);
    const W: usize = 32;
    let blocks = n / W;
    for b in 0..blocks {
        let at = b * W;
        let a: &[u8; W] = p0[at..at + W].try_into().unwrap();
        let c: &[u8; W] = p1[at..at + W].try_into().unwrap();
        let d: &[u8; W] = p2[at..at + W].try_into().unwrap();
        let e: &[u8; W] = p3[at..at + W].try_into().unwrap();
        let to: &mut [u8; 4 * W] = (&mut out[4 * at..4 * at + 4 * W]).try_into().unwrap();
        for i in 0..W {
            let v = a[i] as u32 | (c[i] as u32) << 8 | (d[i] as u32) << 16 | (e[i] as u32) << 24;
            to[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    for i in blocks * W..n {
        out[4 * i..4 * i + 4].copy_from_slice(&[p0[i], p1[i], p2[i], p3[i]]);
    }
}

pub(crate) fn fletcher32(data: &[u8]) -> u32 {
    let (mut s1, mut s2) = (0u32, 0u32);
    let mut words = data.chunks_exact(2);
    let mut left = 360;
    for w in &mut words {
        s1 = s1.wrapping_add(u16::from_be_bytes([w[0], w[1]]) as u32);
        s2 = s2.wrapping_add(s1);
        left -= 1;
        if left == 0 {
            s1 = (s1 & 0xffff) + (s1 >> 16);
            s2 = (s2 & 0xffff) + (s2 >> 16);
            left = 360;
        }
    }
    s1 = (s1 & 0xffff) + (s1 >> 16);
    s2 = (s2 & 0xffff) + (s2 >> 16);
    if let [odd] = words.remainder() {
        s1 = s1.wrapping_add((*odd as u32) << 8);
        s2 = s2.wrapping_add(s1);
        s1 = (s1 & 0xffff) + (s1 >> 16);
        s2 = (s2 & 0xffff) + (s2 >> 16);
    }
    s1 = (s1 & 0xffff) + (s1 >> 16);
    s2 = (s2 & 0xffff) + (s2 >> 16);
    (s2 << 16) | s1
}

/// LZF, the compression h5py calls "lzf". True when `raw` fills `out` exactly.
fn lzf(raw: &[u8], out: &mut [u8]) -> bool {
    let (mut i, mut o) = (0usize, 0usize);
    while i < raw.len() {
        let c = raw[i] as usize;
        i += 1;
        if c < 32 {
            let n = c + 1;
            if i + n > raw.len() || o + n > out.len() {
                return false;
            }
            out[o..o + n].copy_from_slice(&raw[i..i + n]);
            i += n;
            o += n;
            continue;
        }
        let mut n = c >> 5;
        if n == 7 {
            let Some(&more) = raw.get(i) else { return false };
            n += more as usize;
            i += 1;
        }
        let Some(&low) = raw.get(i) else { return false };
        i += 1;
        let back = ((c & 31) << 8 | low as usize) + 1;
        n += 2;
        if back > o || o + n > out.len() {
            return false;
        }
        for k in 0..n {
            out[o + k] = out[o + k - back];
        }
        o += n;
    }
    o == out.len()
}
