//! Writing a whole NetCDF file from arrays in memory and from another open file: the general writer behind
//! `gpuwm/io/ncdata.py`, with every variable's own storage (chunks, deflate, shuffle, fletcher32, byte order).
//!
//! The history tape has its own writers (`writer`, `netcdf4_stream`), made for one frame at a time beside a running
//! forecast. This one takes a finished picture of a file, every dimension, attribute and variable, and writes it on
//! all cores: that is what lets definitions and values come in any order on the Python side. A variable that is only
//! carried over from another file keeps its stored chunks byte for byte when their form does not change.

use crate::error::{NcWriteError, Result};
use crate::hdf_checksum::jenkins_lookup3;
use crate::netcdf4::{
    attr, cstring_attr, datatype, descriptor, int_attr, object, scalar_int_attr, space, text_attr, u16v, u64v, Heap,
};
use crate::netcdf4_stream::{bound_leading_axes, encode_btree, Stored};
use crate::read::hdf5::{Layout, UNDEF};
use crate::read::model::{NcFile, Place, StoredType};
use crate::read::slab::{cores, fletcher32, parallel, to_native, SlabRequest};
use crate::read::ReadError;
use crate::types::NcType;
use std::collections::HashSet;
use std::fs::File;
use std::path::Path;

const PIECE: u64 = 4 << 20;
/// Raw bytes compressed before the first of them is written.
const BATCH: u64 = 512 << 20;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Cdf1,
    Cdf2,
    Cdf5,
    Netcdf4,
    Netcdf4Classic,
}

pub struct BuildDim {
    pub name: String,
    pub len: u64,
    pub unlimited: bool,
}

pub enum BuildValue {
    /// NC_CHAR text, or numbers in the machine's byte order.
    Plain(NcType, Vec<u8>),
    Text(Vec<Vec<u8>>),
}

pub struct BuildAttr {
    pub name: String,
    pub value: BuildValue,
}

/// Where the values of a variable come from.
pub enum Values<'a> {
    /// Never assigned: the fill value everywhere.
    Unwritten,
    /// Native byte order, row-major.
    Memory(&'a [u8]),
    Text(Vec<Vec<u8>>),
    File(&'a NcFile, usize),
    /// One record's values; the other records are those of an open file, and fill where there is none.
    Record { record: u64, raw: &'a [u8], others: Option<(&'a NcFile, usize)> },
}

/// Bytes left free between a classic header and the first value.
#[derive(Clone, Copy)]
pub enum Spare {
    Bytes(u64),
    /// As many as put the first value on a multiple of this (netCDF-C's `v_align` of `nc__enddef`).
    Align(u64),
}

pub enum Shape {
    /// The writer chooses: one piece, or chunks where the variable must have them.
    Free,
    Contiguous,
    Chunks(Vec<u64>),
}

pub struct BuildVar<'a> {
    pub name: String,
    /// `None`: variable-length text.
    pub ty: Option<NcType>,
    pub dims: Vec<usize>,
    pub attrs: Vec<BuildAttr>,
    pub deflate: Option<u32>,
    pub shuffle: bool,
    pub fletcher32: bool,
    pub big_endian: bool,
    pub shape: Shape,
    /// Native bytes of one element.
    pub fill: Option<Vec<u8>>,
    pub no_fill: bool,
    pub values: Values<'a>,
}

pub struct Build<'a> {
    pub kind: Kind,
    pub dims: Vec<BuildDim>,
    pub attrs: Vec<BuildAttr>,
    pub vars: Vec<BuildVar<'a>>,
}

fn bad<T>(message: impl Into<String>) -> Result<T> {
    Err(NcWriteError::Usage(message.into()))
}

impl From<ReadError> for NcWriteError {
    fn from(e: ReadError) -> Self {
        NcWriteError::Usage(e.to_string())
    }
}

fn as_read(e: NcWriteError) -> ReadError {
    match e {
        NcWriteError::Io(e) => ReadError::Io(format!("write failed: {e}")),
        other => ReadError::Usage(other.to_string()),
    }
}

#[cfg(unix)]
pub(crate) fn pwrite(file: &File, bytes: &[u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, bytes, offset)
}

#[cfg(windows)]
pub(crate) fn pwrite(file: &File, mut bytes: &[u8], mut offset: u64) -> std::io::Result<()> {
    while !bytes.is_empty() {
        let n = std::os::windows::fs::FileExt::seek_write(file, bytes, offset)?;
        bytes = &bytes[n..];
        offset += n as u64;
    }
    Ok(())
}

fn put(file: &File, bytes: &[u8], offset: u64) -> std::result::Result<(), ReadError> {
    pwrite(file, bytes, offset).map_err(|e| ReadError::Io(format!("write failed: {e}")))
}

pub(crate) fn default_fill(ty: NcType) -> Vec<u8> {
    match ty {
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
    }
}

/// A run of a row-major array that is also a regular selection: `start` and `count` per axis, and its byte range.
struct Piece {
    start: Vec<u64>,
    count: Vec<u64>,
    at: u64,
    len: u64,
}

/// Cut `count` elements from `start` (whole along every axis but the first) into pieces of about `PIECE` bytes.
fn pieces(shape: &[u64], element: u64) -> Vec<Piece> {
    if shape.contains(&0) {
        return Vec::new();
    }
    let mut below = element;
    let mut axis = shape.len();
    while axis > 0 && below * shape[axis - 1] <= PIECE {
        below *= shape[axis - 1];
        axis -= 1;
    }
    if axis == 0 {
        return vec![Piece { start: vec![0; shape.len()], count: shape.to_vec(), at: 0, len: below }];
    }
    let axis = axis - 1;
    let each = (PIECE / below).max(1);
    let outer: u64 = shape[..axis].iter().product();
    let mut out = Vec::new();
    let mut position = vec![0u64; axis];
    let mut at = 0u64;
    for _ in 0..outer {
        let mut from = 0u64;
        while from < shape[axis] {
            let n = each.min(shape[axis] - from);
            let mut start = position.clone();
            start.push(from);
            start.resize(shape.len(), 0);
            let mut count = vec![1u64; axis];
            count.push(n);
            count.extend_from_slice(&shape[axis + 1..]);
            out.push(Piece { start, count, at, len: n * below });
            at += n * below;
            from += n;
        }
        for a in (0..axis).rev() {
            position[a] += 1;
            if position[a] < shape[a] {
                break;
            }
            position[a] = 0;
        }
    }
    out
}

impl BuildVar<'_> {
    fn fill_word(&self, ty: NcType) -> Vec<u8> {
        match &self.fill {
            Some(f) if f.len() == ty.size() => f.clone(),
            _ if self.no_fill => vec![0; ty.size()],
            _ => default_fill(ty),
        }
    }

    /// Native values of a selection (row-major). `at` is its byte offset when it is one run of the whole array.
    fn fetch(
        &self,
        ty: NcType,
        shape: &[u64],
        start: &[u64],
        count: &[u64],
        at: Option<u64>,
        out: &mut [u8],
    ) -> std::result::Result<(), ReadError> {
        match &self.values {
            Values::Memory(raw) => {
                if let Some(at) = at {
                    out.copy_from_slice(&raw[at as usize..at as usize + out.len()]);
                    return Ok(());
                }
                gather(raw, shape, start, count, ty.size(), out, count);
                Ok(())
            }
            Values::Unwritten => {
                let word = self.fill_word(ty);
                for v in out.chunks_exact_mut(word.len()) {
                    v.copy_from_slice(&word);
                }
                Ok(())
            }
            Values::File(file, var) => {
                let ones = vec![1u64; start.len()];
                let have = &file.vars[*var].shape;
                if (0..start.len()).all(|a| start[a] + count[a] <= have[a]) {
                    return file.read(&mut [SlabRequest { var: *var, start, count, stride: &ones, out }], 1);
                }
                let word = self.fill_word(ty);
                for v in out.chunks_exact_mut(word.len()) {
                    v.copy_from_slice(&word);
                }
                let some: Vec<u64> = (0..start.len()).map(|a| have[a].saturating_sub(start[a]).min(count[a])).collect();
                if some.contains(&0) {
                    return Ok(());
                }
                let mut part = vec![0u8; some.iter().product::<u64>() as usize * ty.size()];
                file.read(&mut [SlabRequest { var: *var, start, count: &some, stride: &ones, out: &mut part }], 1)?;
                gather(&part, &some, &vec![0; some.len()], &some, ty.size(), out, count);
                Ok(())
            }
            Values::Record { record, raw, others } => {
                let one = out.len() / (count[0].max(1) as usize);
                if one == 0 {
                    return Ok(());
                }
                let word = self.fill_word(ty);
                let (mut from, mut n) = (start.to_vec(), count.to_vec());
                n[0] = 1;
                for (k, part) in out.chunks_exact_mut(one).enumerate() {
                    from[0] = start[0] + k as u64;
                    if from[0] == *record {
                        let mut within = from.clone();
                        within[0] = 0;
                        gather(raw, shape, &within, &n, ty.size(), part, &n);
                        continue;
                    }
                    match others {
                        Some((file, var)) if from[0] < file.vars[*var].shape[0] => {
                            let ones = vec![1u64; n.len()];
                            file.read(&mut [SlabRequest { var: *var, start: &from, count: &n, stride: &ones, out: part }], 1)?;
                        }
                        _ => part.chunks_exact_mut(word.len()).for_each(|v| v.copy_from_slice(&word)),
                    }
                }
                Ok(())
            }
            Values::Text(_) => Err(ReadError::Usage(format!("{}: text where numbers are due", self.name))),
        }
    }
}

/// Copy the box `start`/`count` of `raw` (row-major `shape`) into the corner of a `room`-shaped array.
fn gather(raw: &[u8], shape: &[u64], start: &[u64], count: &[u64], size: usize, out: &mut [u8], room: &[u64]) {
    let rank = shape.len();
    if rank == 0 {
        out[..size].copy_from_slice(&raw[..size]);
        return;
    }
    if count.contains(&0) {
        return;
    }
    let last = rank - 1;
    let step = |dims: &[u64]| -> Vec<usize> {
        let mut s = vec![size; rank];
        for a in (0..last).rev() {
            s[a] = s[a + 1] * dims[a + 1] as usize;
        }
        s
    };
    let (from_step, to_step) = (step(shape), step(room));
    let run = count[last] as usize * size;
    let mut at = vec![0u64; last];
    let rows: u64 = count[..last].iter().product();
    for _ in 0..rows {
        let mut from = start[last] as usize * size;
        let mut to = 0usize;
        for a in 0..last {
            from += (start[a] + at[a]) as usize * from_step[a];
            to += at[a] as usize * to_step[a];
        }
        out[to..to + run].copy_from_slice(&raw[from..from + run]);
        for a in (0..last).rev() {
            at[a] += 1;
            if at[a] < count[a] {
                break;
            }
            at[a] = 0;
        }
    }
}

impl Build<'_> {
    fn shape(&self, v: &BuildVar<'_>) -> Vec<u64> {
        v.dims.iter().map(|&d| self.dims[d].len).collect()
    }

    fn check(&self) -> Result<()> {
        let mut seen = HashSet::new();
        for d in &self.dims {
            if d.name.is_empty() || !seen.insert(&d.name) {
                return bad(format!("dimension {:?} is defined twice or has no name", d.name));
            }
            if d.len == 0 && !d.unlimited && !matches!(self.kind, Kind::Netcdf4 | Kind::Netcdf4Classic) {
                return bad(format!("dimension {} has length 0 and is not the unlimited one", d.name));
            }
        }
        let mut seen = HashSet::new();
        for v in &self.vars {
            if v.name.is_empty() || !seen.insert(&v.name) {
                return bad(format!("variable {:?} is defined twice or has no name", v.name));
            }
            let shape = self.shape(v);
            let Some(n) = shape.iter().try_fold(1u64, |a, &d| a.checked_mul(d)) else {
                return bad(format!("variable {} has more than 2^64 elements", v.name));
            };
            let good = match (&v.values, v.ty) {
                (Values::Unwritten, _) => true,
                (Values::Memory(raw), Some(ty)) => n.checked_mul(ty.size() as u64) == Some(raw.len() as u64),
                (Values::Record { record, raw, others }, Some(ty)) => {
                    v.dims.first().is_some_and(|&d| self.dims[d].unlimited && *record < self.dims[d].len)
                        && shape[1..].iter().product::<u64>() * ty.size() as u64 == raw.len() as u64
                        && others.is_none_or(|(file, var)| {
                            file.vars.get(var).is_some_and(|w| {
                                w.ty == StoredType::Plain(ty) && w.shape.len() == shape.len() && w.shape[1..] == shape[1..]
                            })
                        })
                }
                (Values::Text(words), None) => words.len() as u64 == n,
                (Values::File(file, var), ty) => file.vars.get(*var).is_some_and(|w| {
                    let same = match (w.ty, ty) {
                        (StoredType::Plain(a), Some(b)) => a == b,
                        (StoredType::Text | StoredType::FixedText(_), None) => true,
                        _ => false,
                    };
                    // The file may be shorter along an unlimited dimension that has grown since: the rest is fill.
                    same && w.shape.len() == shape.len()
                        && (0..shape.len()).all(|a| {
                            w.shape[a] == shape[a] || (w.shape[a] < shape[a] && self.dims[v.dims[a]].unlimited)
                        })
                }),
                _ => false,
            };
            if !good {
                return bad(format!("variable {}: its values do not have the shape {shape:?} or the type", v.name));
            }
        }
        Ok(())
    }

    /// Write the file. `slack` leaves that many spare bytes after a classic header.
    pub fn write(&self, path: &Path, slack: u64, threads: usize) -> Result<()> {
        self.write_spaced(path, Spare::Bytes(slack), threads)
    }

    /// Write the file, `spare` saying where the first value of a classic file goes. The bytes are with the operating
    /// system when this returns, as after netCDF's own close; a caller that needs them on the disk syncs the file
    /// (syncing every file here made the 60 km start's write 5.9 s for 0.9 s on a busy disk).
    pub fn write_spaced(&self, path: &Path, spare: Spare, threads: usize) -> Result<()> {
        self.check()?;
        let threads = if threads == 0 { cores() } else { threads };
        let file = File::create(path)?;
        match self.kind {
            Kind::Cdf1 | Kind::Cdf2 | Kind::Cdf5 => self.classic(&file, spare, threads)?,
            _ => self.hdf5(&file, threads)?,
        }
        Ok(())
    }

    // --------------------------------------------------------- classic files

    fn classic(&self, file: &File, spare: Spare, threads: usize) -> Result<()> {
        let record_dim = self.dims.iter().position(|d| d.unlimited);
        if self.dims.iter().filter(|d| d.unlimited).count() > 1 {
            return bad("a classic file has one unlimited dimension at most");
        }
        struct Placed {
            ty: NcType,
            record: bool,
            slab: u64,
            begin: u64,
            shape: Vec<u64>,
        }
        let pad = |n: u64| (n + 3) & !3;
        let mut placed = Vec::with_capacity(self.vars.len());
        for v in &self.vars {
            let Some(ty) = v.ty else {
                return bad(format!("variable {} holds variable-length text, which a classic file cannot", v.name));
            };
            if ty.is_cdf5_only() && self.kind != Kind::Cdf5 {
                return bad(format!("variable {} is {}, which only a 64-bit data (CDF-5) file holds", v.name, ty.name()));
            }
            let record = record_dim.is_some() && v.dims.first().copied() == record_dim;
            if v.dims.iter().skip(1).any(|&d| Some(d) == record_dim) {
                return bad(format!("variable {} has the unlimited dimension after its first", v.name));
            }
            let shape = self.shape(v);
            let slab = shape[record as usize..].iter().product::<u64>() * ty.size() as u64;
            placed.push(Placed { ty, record, slab, begin: 0, shape });
        }
        let records = record_dim.map_or(0, |d| self.dims[d].len);
        let one = placed.iter().filter(|p| p.record).count() == 1;
        let head = |placed: &[Placed]| -> Result<Vec<u8>> {
            let wide = self.kind == Kind::Cdf5;
            let mut b: Vec<u8> = match self.kind {
                Kind::Cdf1 => b"CDF\x01".to_vec(),
                Kind::Cdf2 => b"CDF\x02".to_vec(),
                _ => b"CDF\x05".to_vec(),
            };
            let count = |b: &mut Vec<u8>, n: u64| -> Result<()> {
                if wide {
                    b.extend_from_slice(&n.to_be_bytes());
                } else {
                    let Ok(n) = u32::try_from(n) else {
                        return bad(format!("a count of {n} does not fit this classic format; use a CDF-5 file"));
                    };
                    b.extend_from_slice(&n.to_be_bytes());
                }
                Ok(())
            };
            let name = |b: &mut Vec<u8>, s: &str| -> Result<()> {
                count(b, s.len() as u64)?;
                b.extend_from_slice(s.as_bytes());
                b.resize(b.len().div_ceil(4) * 4, 0);
                Ok(())
            };
            let list = |b: &mut Vec<u8>, tag: u32, n: usize| -> Result<()> {
                b.extend_from_slice(&if n == 0 { 0 } else { tag }.to_be_bytes());
                count(b, n as u64)
            };
            let attrs = |b: &mut Vec<u8>, attrs: &[BuildAttr]| -> Result<()> {
                list(b, 0x0c, attrs.len())?;
                for a in attrs {
                    let BuildValue::Plain(ty, raw) = &a.value else {
                        return bad(format!("attribute {} is a list of texts, which a classic file cannot hold", a.name));
                    };
                    if ty.is_cdf5_only() && !wide {
                        return bad(format!("attribute {} is {}, which only a CDF-5 file holds", a.name, ty.name()));
                    }
                    name(b, &a.name)?;
                    b.extend_from_slice(&ty.code().to_be_bytes());
                    count(b, (raw.len() / ty.size()) as u64)?;
                    let mut raw = raw.clone();
                    to_native(&mut raw, ty.size(), true);
                    b.extend_from_slice(&raw);
                    b.resize(b.len().div_ceil(4) * 4, 0);
                }
                Ok(())
            };
            count(&mut b, records)?;
            list(&mut b, 0x0a, self.dims.len())?;
            for d in &self.dims {
                name(&mut b, &d.name)?;
                count(&mut b, if d.unlimited { 0 } else { d.len })?;
            }
            attrs(&mut b, &self.attrs)?;
            list(&mut b, 0x0b, self.vars.len())?;
            for (v, p) in self.vars.iter().zip(placed) {
                name(&mut b, &v.name)?;
                count(&mut b, v.dims.len() as u64)?;
                for &d in &v.dims {
                    count(&mut b, d as u64)?;
                }
                attrs(&mut b, &v.attrs)?;
                b.extend_from_slice(&p.ty.code().to_be_bytes());
                let size = pad(p.slab);
                if wide {
                    b.extend_from_slice(&size.to_be_bytes());
                } else {
                    b.extend_from_slice(&u32::try_from(size).unwrap_or(u32::MAX).to_be_bytes());
                }
                if self.kind == Kind::Cdf1 {
                    let Ok(begin) = u32::try_from(p.begin).map(|b| b as i64).and_then(i32::try_from) else {
                        return bad(format!(
                            "variable {} would start past 2 GiB, which a NETCDF3_CLASSIC file cannot say; use \
                             NETCDF3_64BIT_OFFSET or NETCDF3_64BIT_DATA",
                            v.name
                        ));
                    };
                    b.extend_from_slice(&begin.to_be_bytes());
                } else {
                    b.extend_from_slice(&p.begin.to_be_bytes());
                }
            }
            Ok(b)
        };
        let header = head(&placed)?.len() as u64;
        let slack = match spare {
            Spare::Bytes(n) => n,
            Spare::Align(n) => header.next_multiple_of(n.max(4)) - header,
        };
        let mut at = pad(header + slack);
        for p in placed.iter_mut().filter(|p| !p.record) {
            p.begin = at;
            at += pad(p.slab);
        }
        let mut stride = 0u64;
        for p in placed.iter_mut().filter(|p| p.record) {
            p.begin = at + stride;
            stride += if one { p.slab } else { pad(p.slab) };
        }
        if self.kind != Kind::Cdf5 {
            // One variable may pass 4 GiB: the last fixed one when there are no records, or the last of a record.
            let last = placed.iter().rposition(|p| p.record).or(placed.iter().rposition(|p| !p.record));
            for (i, (v, p)) in self.vars.iter().zip(&placed).enumerate() {
                if p.slab > u32::MAX as u64 - 3 && Some(i) != last {
                    return bad(format!(
                        "variable {} has {} bytes, more than this classic format allows (4 GiB); use a \
                         NETCDF3_64BIT_DATA file",
                        v.name, p.slab
                    ));
                }
            }
        }
        let end = at + stride * records;
        file.set_len(end)?;
        let mut raw = head(&placed)?;
        raw.resize(placed.iter().map(|p| p.begin).min().unwrap_or(header).max(header).min(pad(header + slack)) as usize, 0);
        pwrite(file, &raw, 0)?;

        enum Job {
            Piece { var: usize, piece: Piece, offset: u64 },
            Records { from: u64, count: u64 },
        }
        let mut jobs = Vec::new();
        for (i, p) in placed.iter().enumerate() {
            if !p.record {
                for piece in pieces(&p.shape, p.ty.size() as u64) {
                    jobs.push(Job::Piece { var: i, offset: p.begin + piece.at, piece });
                }
            } else if stride > PIECE {
                for r in 0..records {
                    for mut piece in pieces(&p.shape[1..], p.ty.size() as u64) {
                        piece.start.insert(0, r);
                        piece.count.insert(0, 1);
                        let offset = p.begin + r * stride + piece.at;
                        piece.at += r * p.slab;
                        jobs.push(Job::Piece { var: i, offset, piece });
                    }
                }
            }
        }
        if stride > 0 && stride <= PIECE {
            let each = PIECE / stride;
            let mut from = 0;
            while from < records {
                let count = each.min(records - from);
                jobs.push(Job::Records { from, count });
                from += count;
            }
        }
        let record_base = at;
        parallel(jobs.len(), threads, |i, buffer: &mut Vec<u8>| match &jobs[i] {
            Job::Piece { var, piece, offset } => {
                let p = &placed[*var];
                buffer.resize(piece.len as usize, 0);
                self.vars[*var].fetch(p.ty, &p.shape, &piece.start, &piece.count, Some(piece.at), buffer)?;
                to_native(buffer, p.ty.size(), true);
                put(file, buffer, *offset)
            }
            Job::Records { from, count } => {
                buffer.clear();
                buffer.resize((stride * count) as usize, 0);
                let mut slab = Vec::new();
                for (v, p) in self.vars.iter().zip(&placed).filter(|(_, p)| p.record && p.slab > 0) {
                    slab.resize((p.slab * count) as usize, 0);
                    let mut start = vec![0u64; p.shape.len()];
                    start[0] = *from;
                    let mut n = p.shape.clone();
                    n[0] = *count;
                    v.fetch(p.ty, &p.shape, &start, &n, Some(from * p.slab), &mut slab)?;
                    to_native(&mut slab, p.ty.size(), true);
                    for (r, one) in slab.chunks_exact(p.slab as usize).enumerate() {
                        let to = (r as u64 * stride + p.begin - record_base) as usize;
                        buffer[to..to + one.len()].copy_from_slice(one);
                    }
                }
                put(file, buffer, record_base + from * stride)
            }
        })?;
        Ok(())
    }

    // -------------------------------------------------------- NetCDF-4 files

    fn hdf5(&self, file: &File, threads: usize) -> Result<()> {
        struct Plan {
            shape: Vec<u64>,
            /// `None`: one contiguous piece.
            chunk: Option<Vec<u64>>,
            element: usize,
            address: u64,
            size: u64,
            root: u64,
            stored: Vec<Stored>,
        }
        let strict = self.kind == Kind::Netcdf4Classic;
        if strict && self.dims.iter().filter(|d| d.unlimited).count() > 1 {
            return bad("a NETCDF4_CLASSIC file has one unlimited dimension at most");
        }
        let mut heap = Heap::default();
        let mut texts: Vec<Vec<Option<usize>>> = Vec::new();
        let mut plans = Vec::new();
        for v in &self.vars {
            let shape = self.shape(v);
            let element = v.ty.map_or(16, |t| t.size());
            let filtered = v.deflate.is_some() || v.fletcher32 || v.shuffle;
            let unlimited = v.dims.iter().any(|&d| self.dims[d].unlimited);
            let chunk = match &v.shape {
                _ if v.dims.is_empty() => None,
                Shape::Chunks(c) => {
                    let fits = c.len() == shape.len()
                        && c.iter().zip(&v.dims).all(|(&c, &d)| {
                            c > 0 && (self.dims[d].unlimited || c <= self.dims[d].len.max(1))
                        });
                    if !fits {
                        return bad(format!("variable {}: chunks {c:?} do not fit its shape {shape:?}", v.name));
                    }
                    Some(c.clone())
                }
                Shape::Contiguous if filtered || unlimited => {
                    return bad(format!(
                        "variable {} cannot be contiguous: it is compressed or has an unlimited dimension",
                        v.name
                    ));
                }
                Shape::Free if filtered || unlimited => Some(default_chunks(
                    &v.dims.iter().map(|&d| (self.dims[d].len, self.dims[d].unlimited)).collect::<Vec<_>>(),
                    element,
                )),
                _ => None,
            };
            if chunk.as_ref().is_some_and(|c| c.iter().product::<u64>().saturating_mul(element as u64) > u32::MAX as u64)
            {
                return bad(format!("variable {}: a chunk of more than 4 GiB", v.name));
            }
            let words = match (&v.values, v.ty) {
                (Values::Text(w), _) => Some(w.clone()),
                (Values::File(f, var), None) => {
                    let ones = vec![1u64; shape.len()];
                    let zeros = vec![0u64; shape.len()];
                    let have = &f.vars[*var].shape;
                    let words = f.read_text(*var, &zeros, have, &ones)?;
                    let mut all = vec![Vec::new(); shape.iter().product::<u64>() as usize];
                    for (i, w) in words.into_iter().enumerate() {
                        let (mut n, mut to, mut step) = (i as u64, 0u64, 1u64);
                        for a in (0..shape.len()).rev() {
                            to += n % have[a] * step;
                            n /= have[a];
                            step *= shape[a];
                        }
                        all[to as usize] = w;
                    }
                    Some(all)
                }
                _ => None,
            };
            texts.push(words.map_or(Vec::new(), |w| {
                w.into_iter().map(|w| (!w.is_empty()).then(|| heap.insert(w))).collect()
            }));
            let size = shape.iter().product::<u64>() * element as u64;
            plans.push(Plan { shape, chunk, element, address: UNDEF, size, root: UNDEF, stored: Vec::new() });
        }
        // The superblock is written last: until then no reader takes the file for a whole one.
        pwrite(file, &[0u8; 96], 0)?;
        let mut end = 96u64;

        // Contiguous variables: their places are known at once.
        let mut jobs = Vec::new();
        for (i, (v, p)) in self.vars.iter().zip(plans.iter_mut()).enumerate() {
            if p.chunk.is_none() && p.size > 0 && v.ty.is_some() && !matches!(v.values, Values::Unwritten) {
                end = (end + 7) & !7;
                p.address = end;
                for piece in pieces(&p.shape, p.element as u64) {
                    jobs.push((i, p.address + piece.at, piece));
                }
                end += p.size;
            }
        }
        parallel(jobs.len(), threads, |i, buffer: &mut Vec<u8>| {
            let (var, offset, piece) = &jobs[i];
            let (v, p) = (&self.vars[*var], &plans[*var]);
            let ty = v.ty.unwrap();
            buffer.resize(piece.len as usize, 0);
            v.fetch(ty, &p.shape, &piece.start, &piece.count, Some(piece.at), buffer)?;
            to_native(buffer, p.element, v.big_endian);
            put(file, buffer, *offset)
        })?;

        // Chunks: carried over as they are stored where their form stays, compressed otherwise.
        enum Chunk {
            Make { var: usize, at: Vec<u64> },
            Carry { var: usize, at: Vec<u64>, address: u64, size: u64, mask: u32 },
        }
        let mut chunks = Vec::new();
        for (i, (v, p)) in self.vars.iter().zip(&plans).enumerate() {
            let Some(chunk) = &p.chunk else { continue };
            if p.shape.contains(&0) || v.ty.is_none() || matches!(v.values, Values::Unwritten) {
                continue;
            }
            let grid: Vec<u64> = p.shape.iter().zip(chunk).map(|(s, c)| s.div_ceil(*c)).collect();
            let place = |mut n: u64| -> Vec<u64> {
                let mut at = vec![0u64; grid.len()];
                for a in (0..grid.len()).rev() {
                    at[a] = (n % grid[a]) * chunk[a];
                    n /= grid[a];
                }
                at
            };
            if let Some((source, layout)) = carried(v, chunk) {
                let var = match &v.values {
                    Values::File(_, var) => &source.vars[*var],
                    _ => unreachable!(),
                };
                let map = source.chunk_map(var, layout)?;
                // Numbers in the source count over its own extent, which may be shorter.
                let own: Vec<u64> = layout.extent.iter().zip(chunk).map(|(s, c)| s.div_ceil(*c)).collect();
                for c in &map.chunks {
                    let mut n = c.number;
                    let mut at = vec![0u64; own.len()];
                    for a in (0..own.len()).rev() {
                        at[a] = (n % own[a]) * chunk[a];
                        n /= own[a];
                    }
                    chunks.push(Chunk::Carry { var: i, at, address: c.address, size: c.size, mask: c.mask });
                }
                continue;
            }
            for n in 0..grid.iter().product::<u64>() {
                chunks.push(Chunk::Make { var: i, at: place(n) });
            }
        }
        let weight = |c: &Chunk| match c {
            Chunk::Make { var, .. } => plans[*var].chunk.as_ref().unwrap().iter().product::<u64>() * plans[*var].element as u64,
            Chunk::Carry { size, .. } => *size,
        };
        let mut done: Vec<(usize, Stored)> = Vec::with_capacity(chunks.len());
        let mut from = 0usize;
        while from < chunks.len() {
            let mut to = from;
            let mut bytes = 0u64;
            while to < chunks.len() && (to == from || bytes + weight(&chunks[to]) <= BATCH) {
                bytes += weight(&chunks[to]);
                to += 1;
            }
            let batch = &chunks[from..to];
            let made: Vec<std::sync::Mutex<Vec<u8>>> = batch.iter().map(|_| Default::default()).collect();
            parallel(batch.len(), threads, |i, w: &mut Scratch| {
                let bytes = match &batch[i] {
                    Chunk::Carry { var, address, size, .. } => match &self.vars[*var].values {
                        Values::File(source, _) => source.stored_chunk(*address, *size)?,
                        _ => unreachable!(),
                    },
                    Chunk::Make { var, at } => {
                        let (v, p) = (&self.vars[*var], &plans[*var]);
                        make_chunk(v, &p.shape, p.chunk.as_ref().unwrap(), at, w)?
                    }
                };
                *made[i].lock().unwrap() = bytes;
                Ok(())
            })?;
            let made: Vec<Vec<u8>> = made.into_iter().map(|m| m.into_inner().unwrap()).collect();
            let mut places = Vec::with_capacity(made.len());
            for (c, bytes) in batch.iter().zip(&made) {
                places.push(end);
                let (var, at, mask) = match c {
                    Chunk::Make { var, at } => (*var, at.clone(), 0),
                    Chunk::Carry { var, at, mask, .. } => (*var, at.clone(), *mask),
                };
                let Ok(size) = u32::try_from(bytes.len()) else {
                    return bad(format!("variable {}: a stored chunk of more than 4 GiB", self.vars[var].name));
                };
                done.push((var, Stored { offsets: at, address: end, size, mask }));
                end += bytes.len() as u64;
            }
            parallel(made.len(), threads, |i, _: &mut ()| put(file, &made[i], places[i]))?;
            from = to;
        }
        for (var, stored) in done {
            plans[var].stored.push(stored);
        }

        // Everything after the data is built in memory: chunk indexes, then object headers and the text heap.
        let mut tail: Vec<u8> = Vec::new();
        end = (end + 7) & !7;
        let tail_at = end;
        for (v, p) in self.vars.iter().zip(plans.iter_mut()) {
            if let (Some(chunk), false) = (&p.chunk, p.stored.is_empty()) {
                p.stored.sort_by(|a, b| a.offsets.cmp(&b.offsets));
                let (root, bytes) = encode_btree(&p.stored, chunk, p.element as u64, tail_at + tail.len() as u64);
                p.root = root;
                tail.extend(bytes);
            }
            let _ = v;
        }
        tail.resize((tail.len() + 7) & !7, 0);

        // Text values: descriptors go in after the heap has its place.
        for (i, words) in texts.iter().enumerate() {
            if !words.is_empty() {
                plans[i].address = tail_at + tail.len() as u64;
                tail.resize(tail.len() + words.len() * 16, 0);
            }
        }
        for (i, words) in texts.iter().enumerate() {
            let (Some(chunk), false) = (plans[i].chunk.clone(), words.is_empty()) else { continue };
            // Text along an unlimited dimension: one chunk that covers everything there is.
            let _ = chunk;
            let whole: Vec<u64> = plans[i].shape.iter().map(|&s| s.max(1)).collect();
            let stored = Stored {
                offsets: vec![0; whole.len()],
                address: plans[i].address,
                size: (words.len() * 16) as u32,
                mask: 0,
            };
            let (root, bytes) = encode_btree(&[stored], &whole, 16, tail_at + tail.len() as u64);
            plans[i].root = root;
            plans[i].chunk = Some(whole);
            tail.extend(bytes);
        }
        tail.resize((tail.len() + 7) & !7, 0);

        struct Object<'a> {
            name: String,
            var: Option<usize>,
            dims: Vec<usize>,
            scale: Option<usize>,
            attrs: &'a [BuildAttr],
        }
        let mut objects: Vec<Object<'_>> = Vec::new();
        let mut scales = vec![usize::MAX; self.dims.len()];
        for (i, v) in self.vars.iter().enumerate() {
            let same = self.dims.iter().position(|d| d.name == v.name);
            let scale = same.filter(|&d| v.dims == [d]);
            if let Some(d) = scale {
                scales[d] = objects.len();
            }
            // A variable that shares a dimension's name without being its coordinate is stored under a marked name.
            let name = if same.is_some() && scale.is_none() { format!("_nc4_non_coord_{}", v.name) } else { v.name.clone() };
            objects.push(Object { name, var: Some(i), dims: v.dims.clone(), scale, attrs: &v.attrs });
        }
        for (d, dim) in self.dims.iter().enumerate() {
            if scales[d] == usize::MAX {
                scales[d] = objects.len();
                objects.push(Object { name: dim.name.clone(), var: None, dims: vec![d], scale: Some(d), attrs: &[] });
            }
        }
        let references: Vec<_> = objects
            .iter()
            .map(|o| crate::netcdf4::axis_entries(&mut heap, if o.scale.is_some() { 0 } else { o.dims.len() }))
            .collect();
        let mut words_of = |attrs: &[BuildAttr]| -> Vec<Vec<Option<usize>>> {
            attrs
                .iter()
                .map(|a| match &a.value {
                    BuildValue::Text(words) => {
                        words.iter().map(|w| (!w.is_empty()).then(|| heap.insert(w.clone()))).collect()
                    }
                    _ => Vec::new(),
                })
                .collect()
        };
        let global_words = words_of(&self.attrs);
        let object_words: Vec<_> = objects.iter().map(|o| words_of(o.attrs)).collect();

        let attr_messages = |attrs: &[BuildAttr], words: &[Vec<Option<usize>>], refs: &[(u64, u32)]| -> Result<Vec<(u8, Vec<u8>)>> {
            let mut out = Vec::new();
            for (a, ids) in attrs.iter().zip(words) {
                let limit = |r: Result<Vec<u8>>| {
                    r.and_then(|b| if b.len() > 65000 { Err(NcWriteError::Usage(String::new())) } else { Ok(b) }).map_err(|_| {
                        NcWriteError::Usage(format!(
                            "attribute {} is larger than the 65000 bytes this writer puts in one NetCDF-4 attribute",
                            a.name
                        ))
                    })
                };
                out.push((12u8, match &a.value {
                    BuildValue::Plain(NcType::Char, raw) if raw.is_empty() => empty_text(&a.name)?,
                    BuildValue::Plain(NcType::Char, raw) => limit(text_attr(&a.name, raw))?,
                    BuildValue::Plain(ty, raw) => limit(attr(&a.name, datatype(*ty), &[raw.len() / ty.size()], raw))?,
                    BuildValue::Text(_) => {
                        let BuildValue::Text(list) = &a.value else { unreachable!() };
                        let mut b = Vec::new();
                        for (w, id) in list.iter().zip(ids) {
                            b.extend(word(w.len(), *id, refs)?);
                        }
                        limit(attr(&a.name, text_type(), &[ids.len()], &b))?
                    }
                }));
            }
            Ok(out)
        };
        let header = |k: usize, addresses: &[u64], refs: &[(u64, u32)]| -> Result<Vec<u8>> {
            let o = &objects[k];
            let shape: Vec<usize> = o.dims.iter().map(|&d| self.dims[d].len as usize).collect();
            let unlimited: Vec<bool> = o.dims.iter().map(|&d| self.dims[d].unlimited).collect();
            let mut sp = space(&shape)?;
            if unlimited.contains(&true) {
                sp[2] = 1;
                for (&n, &u) in shape.iter().zip(&unlimited) {
                    u64v(&mut sp, if u { UNDEF } else { n as u64 });
                }
            }
            let mut m: Vec<(u8, Vec<u8>)> = vec![(1, sp)];
            match o.var {
                Some(i) => {
                    let (v, p) = (&self.vars[i], &plans[i]);
                    let mut dt = v.ty.map_or_else(text_type, datatype);
                    if v.big_endian && v.ty.is_some_and(|t| t != NcType::Char) {
                        dt[1] |= 1;
                    }
                    m.push((3, dt));
                    // Version 2: allocation time, fill time "if set", defined, size, value.
                    let mut fill = vec![2, if p.chunk.is_some() { 3 } else { 2 }, 2, 1];
                    let value = match v.ty {
                        Some(_) if v.no_fill && v.fill.is_none() => Vec::new(),
                        Some(ty) => {
                            let mut raw = v.fill_word(ty);
                            to_native(&mut raw, ty.size(), v.big_endian);
                            raw
                        }
                        None => vec![0; 16],
                    };
                    if value.is_empty() {
                        fill[3] = 0;
                    } else {
                        fill.extend_from_slice(&(value.len() as u32).to_le_bytes());
                        fill.extend(value);
                    }
                    m.push((5, fill));
                    match &p.chunk {
                        Some(chunk) => {
                            let mut l = vec![3, 2, (chunk.len() + 1) as u8];
                            u64v(&mut l, p.root);
                            for &c in chunk {
                                l.extend_from_slice(&(c as u32).to_le_bytes());
                            }
                            l.extend_from_slice(&(p.element as u32).to_le_bytes());
                            m.push((8, l));
                            let filters = filters_of(v, p.element);
                            if v.ty.is_some() && !filters.is_empty() {
                                let mut f = vec![2, filters.len() as u8];
                                for (id, value) in filters {
                                    f.extend_from_slice(&id.to_le_bytes());
                                    f.extend_from_slice(&if id == 3 { 0u16 } else { 1 }.to_le_bytes());
                                    f.extend_from_slice(&(value.is_some() as u16).to_le_bytes());
                                    if let Some(value) = value {
                                        f.extend_from_slice(&value.to_le_bytes());
                                    }
                                }
                                m.push((11, f));
                            }
                        }
                        None => {
                            let mut l = vec![3, 1];
                            u64v(&mut l, p.address);
                            u64v(&mut l, p.size);
                            m.push((8, l));
                        }
                    }
                    if !v.dims.is_empty() {
                        let ids: Vec<i32> = v.dims.iter().map(|&d| d as i32).collect();
                        m.push((12, int_attr("_Netcdf4Coordinates", &ids)?));
                    }
                }
                None => {
                    m.push((3, datatype(NcType::Float)));
                    let chunked = unlimited.contains(&true);
                    m.push((5, vec![2, if chunked { 3 } else { 2 }, 2, 0]));
                    let mut l = vec![3, if chunked { 2 } else { 1 }];
                    if chunked {
                        l.push(2);
                        u64v(&mut l, UNDEF);
                        l.extend_from_slice(&1u32.to_le_bytes());
                        l.extend_from_slice(&4u32.to_le_bytes());
                    } else {
                        u64v(&mut l, UNDEF);
                        u64v(&mut l, shape.iter().product::<usize>() as u64 * 4);
                    }
                    m.push((8, l));
                }
            }
            m.extend(attr_messages(o.attrs, &object_words[k], refs)?);
            if let Some(d) = o.scale {
                m.push((12, cstring_attr("CLASS", "DIMENSION_SCALE")?));
                let label = match o.var {
                    Some(_) => o.name.clone(),
                    None => format!("This is a netCDF dimension but not a netCDF variable.{:>10}", self.dims[d].len),
                };
                m.push((12, cstring_attr("NAME", &label)?));
                m.push((12, scalar_int_attr("_Netcdf4Dimid", d as i32)?));
                let users: Vec<_> = objects
                    .iter()
                    .enumerate()
                    .filter(|(_, o)| o.scale.is_none())
                    .flat_map(|(j, o)| o.dims.iter().enumerate().map(move |(axis, &on)| (j, axis, on)))
                    .filter(|&(_, _, on)| on == d)
                    .map(|(j, axis, _)| (addresses[j], axis as u32))
                    .collect();
                m.extend(crate::netcdf4::reference_list(&users)?.map(|b| (12, b)));
            } else if !o.dims.is_empty() {
                let mut b = Vec::new();
                for &id in &references[k] {
                    b.extend(descriptor(1, id, refs)?);
                }
                m.push((12, attr("DIMENSION_LIST", crate::netcdf4::vlen_type(false), &[o.dims.len()], &b)?));
            }
            object(m)
        };
        let root = |addresses: &[u64], refs: &[(u64, u32)]| -> Result<Vec<u8>> {
            let mut info = vec![0, 1];
            u64v(&mut info, objects.len() as u64);
            u64v(&mut info, UNDEF);
            u64v(&mut info, UNDEF);
            let mut m = vec![(2, info), (10, vec![0, 0])];
            m.extend(attr_messages(&self.attrs, &global_words, refs)?);
            if strict {
                m.push((12, scalar_int_attr("_nc3_strict", 1)?));
            }
            for (j, o) in objects.iter().enumerate() {
                let mut b = vec![1, 0x15];
                u64v(&mut b, j as u64);
                b.push(1); // UTF-8
                u16v(&mut b, o.name.len())?;
                b.extend_from_slice(o.name.as_bytes());
                u64v(&mut b, addresses[j]);
                m.push((6, b));
            }
            object(m)
        };
        // Lengths do not depend on addresses: lay out once with empty ones, then write with the real ones.
        let start = tail_at + tail.len() as u64;
        let mut addresses = vec![0u64; objects.len()];
        let empty = vec![(0u64, 1u32); heap.objects.len()];
        let mut at = start + root(&addresses, &empty)?.len() as u64;
        for k in 0..objects.len() {
            addresses[k] = at;
            at += header(k, &addresses, &empty)?.len() as u64;
        }
        at = (at + 7) & !7;
        for (o, ids) in objects.iter().zip(&references) {
            for (&d, &id) in o.dims.iter().zip(ids) {
                heap.objects[id] = addresses[scales[d]].to_le_bytes().to_vec();
            }
        }
        let (refs, blocks, eof) = heap.layout(at);
        for (i, words) in texts.iter().enumerate() {
            let mut to = (plans[i].address.wrapping_sub(tail_at)) as usize;
            for id in words {
                let n = id.map_or(0, |id| heap.objects[id].len());
                tail[to..to + 16].copy_from_slice(&word(n, *id, &refs)?);
                to += 16;
            }
        }
        tail.extend(root(&addresses, &refs)?);
        for k in 0..objects.len() {
            tail.extend(header(k, &addresses, &refs)?);
        }
        tail.resize((at - tail_at) as usize, 0);
        for (_, b) in blocks {
            tail.extend(b);
        }
        pwrite(file, &tail, tail_at)?;
        file.set_len(eof)?;
        let mut sb = b"\x89HDF\r\n\x1a\n".to_vec();
        sb.extend_from_slice(&[0, 0, 0, 0, 0, 8, 8, 0]);
        sb.extend_from_slice(&4u16.to_le_bytes());
        sb.extend_from_slice(&16u16.to_le_bytes());
        sb.extend_from_slice(&0u32.to_le_bytes());
        for n in [0, UNDEF, eof, UNDEF, 0, start] {
            sb.extend_from_slice(&n.to_le_bytes());
        }
        sb.extend_from_slice(&[0; 24]);
        pwrite(file, &sb, 0)?;
        let _ = jenkins_lookup3;
        Ok(())
    }
}

/// Chunks for a variable nobody chose them for: along an unlimited dimension one record (a few KiB for a plain
/// series), the rest whole, cut from the front until a chunk is at most 4 MiB.
fn default_chunks(dims: &[(u64, bool)], element: usize) -> Vec<u64> {
    if let [(_, true)] = dims {
        return vec![(4096 / element as u64).max(1)];
    }
    let mut chunk: Vec<u64> = dims.iter().map(|&(n, unlimited)| if unlimited { 1 } else { n.max(1) }).collect();
    bound_leading_axes(&mut chunk, element);
    for axis in 0..chunk.len() {
        let bytes = chunk.iter().product::<u64>() * element as u64;
        if bytes <= PIECE {
            break;
        }
        let rest = (bytes / chunk[axis]).max(1);
        chunk[axis] = (PIECE / rest).clamp(1, chunk[axis]);
    }
    chunk
}

/// `(id, client value)` of the filters of a variable, in the order they run.
fn filters_of(v: &BuildVar<'_>, element: usize) -> Vec<(u16, Option<u32>)> {
    let mut out = Vec::new();
    if v.shuffle {
        out.push((2, Some(element as u32)));
    }
    if v.fletcher32 {
        out.push((3, None));
    }
    if let Some(level) = v.deflate {
        out.push((1, Some(level.min(9))));
    }
    out
}

/// The source of a variable whose stored chunks can be taken as they are.
fn carried<'a>(v: &BuildVar<'a>, chunk: &[u64]) -> Option<(&'a NcFile, &'a crate::read::hdf5::H5Layout)> {
    let Values::File(file, var) = &v.values else { return None };
    let file: &'a NcFile = file;
    let source = &file.vars[*var];
    let Place::Hdf5(layout) = &source.place else { return None };
    let Layout::Chunked { chunk: have, .. } = &layout.layout else { return None };
    let filters = filters_of(v, layout.element);
    let same = have == chunk
        && source.big_endian == v.big_endian
        && layout.filters.len() == filters.len()
        && layout.filters.iter().zip(&filters).all(|(a, (id, value))| {
            a.id == *id && (*id != 2 || a.values.first().copied() == *value)
        });
    same.then_some((file, layout.as_ref()))
}

#[derive(Default)]
struct Scratch {
    raw: Vec<u8>,
    part: Vec<u8>,
}

fn make_chunk(
    v: &BuildVar<'_>,
    shape: &[u64],
    chunk: &[u64],
    at: &[u64],
    w: &mut Scratch,
) -> std::result::Result<Vec<u8>, ReadError> {
    let ty = v.ty.ok_or_else(|| ReadError::Usage(format!("{}: text in chunks", v.name)))?;
    let size = ty.size();
    let count: Vec<u64> = (0..shape.len()).map(|a| chunk[a].min(shape[a] - at[a])).collect();
    let bytes = chunk.iter().product::<u64>() as usize * size;
    let whole = count == chunk;
    w.raw.clear();
    w.raw.resize(bytes, 0);
    if !whole {
        let word = v.fill_word(ty);
        if word.iter().any(|&b| b != 0) {
            for e in w.raw.chunks_exact_mut(size) {
                e.copy_from_slice(&word);
            }
        }
    }
    match &v.values {
        Values::Memory(raw) => gather(raw, shape, at, &count, size, &mut w.raw, chunk),
        _ if whole => v.fetch(ty, shape, at, &count, None, &mut w.raw)?,
        _ => {
            w.part.resize(count.iter().product::<u64>() as usize * size, 0);
            v.fetch(ty, shape, at, &count, None, &mut w.part)?;
            let zero = vec![0u64; count.len()];
            gather(&w.part, &count, &zero, &count, size, &mut w.raw, chunk);
        }
    }
    to_native(&mut w.raw, size, v.big_endian);
    if v.shuffle && size > 1 {
        w.part.resize(bytes, 0);
        shuffle(&w.raw, &mut w.part, size);
        std::mem::swap(&mut w.raw, &mut w.part);
    }
    if v.fletcher32 {
        let sum = fletcher32(&w.raw);
        w.raw.extend_from_slice(&sum.to_le_bytes());
    }
    let Some(level) = v.deflate else { return Ok(w.raw.clone()) };
    let mut z = flate2::write::ZlibEncoder::new(Vec::with_capacity(bytes / 2 + 64), flate2::Compression::new(level.min(9)));
    std::io::Write::write_all(&mut z, &w.raw).map_err(|e| ReadError::Io(e.to_string()))?;
    z.finish().map_err(|e| ReadError::Io(e.to_string()))
}

fn shuffle(raw: &[u8], out: &mut [u8], size: usize) {
    let n = raw.len() / size;
    for b in 0..size {
        let plane = &mut out[b * n..(b + 1) * n];
        for (v, e) in plane.iter_mut().zip(raw.chunks_exact(size)) {
            *v = e[b];
        }
    }
}

/// The datatype of variable-length text, as HDF5 stores it: 16 bytes in the file, NUL-terminated, UTF-8.
fn text_type() -> Vec<u8> {
    let mut b = vec![0x19, 1, 1, 0, 16, 0, 0, 0];
    b.extend(datatype(NcType::UByte));
    b
}

/// One text descriptor. An empty text points at nothing.
fn word(len: usize, id: Option<usize>, refs: &[(u64, u32)]) -> Result<Vec<u8>> {
    match id {
        Some(id) => descriptor(len, id, refs),
        None => Ok(vec![0; 16]),
    }
}

fn empty_text(name: &str) -> Result<Vec<u8>> {
    let dt = datatype(NcType::Char);
    let ds: [u8; 4] = [2, 0, 0, 2];
    let mut b = vec![1, 0];
    u16v(&mut b, name.len() + 1)?;
    u16v(&mut b, dt.len())?;
    u16v(&mut b, ds.len())?;
    b.extend_from_slice(name.as_bytes());
    b.push(0);
    b.resize((b.len() + 7) & !7, 0);
    b.extend_from_slice(&dt);
    b.extend_from_slice(&ds);
    b.resize((b.len() + 7) & !7, 0);
    Ok(b)
}

/// Put whole variables into an existing file where their values lie. `Unsupported` when the file keeps them in
/// chunks: then the file has to be written anew.
pub(crate) fn overwrite(file: &NcFile, path: &Path, slabs: &[(usize, &[u8])], threads: usize) -> std::result::Result<(), ReadError> {
    let threads = if threads == 0 { cores() } else { threads };
    let mut jobs: Vec<(u64, &[u8], usize, bool)> = Vec::new();
    for &(number, raw) in slabs {
        let Some(var) = file.vars.get(number) else { return Err(ReadError::Usage("no such variable".into())) };
        let StoredType::Plain(ty) = var.ty else {
            return Err(ReadError::Unsupported(format!("{} is not numbers", var.name)));
        };
        if raw.len() as u64 != var.elements() * ty.size() as u64 {
            return Err(ReadError::Usage(format!("{}: {} bytes do not fill it", var.name, raw.len())));
        }
        let mut whole = |offset: u64, raw| {
            let raw: &[u8] = raw;
            for (i, part) in raw.chunks(PIECE as usize).enumerate() {
                jobs.push((offset + i as u64 * PIECE, part, ty.size(), var.big_endian));
            }
        };
        match &var.place {
            Place::Classic { begin, record: false } => whole(*begin, raw),
            Place::Classic { begin, record: true } => {
                let slab = var.shape[1..].iter().product::<u64>() as usize * ty.size();
                if slab > 0 {
                    for (r, one) in raw.chunks_exact(slab).enumerate() {
                        whole(begin + r as u64 * file.record_stride, one);
                    }
                }
            }
            Place::Hdf5(l) => match &l.layout {
                Layout::Contiguous { address, .. } if *address != UNDEF => {
                    whole(file.h5.map_or(0, |s| s.base) + address, raw)
                }
                _ => return Err(ReadError::Unsupported(format!("{} is stored in chunks", var.name))),
            },
        }
    }
    let to = std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .map_err(|e| ReadError::Io(format!("cannot write {}: {e}", path.display())))?;
    let have = to.metadata().map(|m| m.len()).unwrap_or(0);
    if have != file.len_bytes() {
        return Err(ReadError::Damaged(format!(
            "{} changed while it was open: it was {} bytes long and is {have} now",
            path.display(),
            file.len_bytes()
        )));
    }
    parallel(jobs.len(), threads, |i, buffer: &mut Vec<u8>| {
        let (offset, raw, size, big) = jobs[i];
        buffer.clear();
        buffer.extend_from_slice(raw);
        to_native(buffer, size, big);
        put(&to, buffer, offset)
    })
}

/// Put a file written beside another in its place; its bytes are on the disk before the old ones go.
pub(crate) fn replace(beside: &Path, path: &Path) -> std::io::Result<()> {
    File::open(beside)?.sync_all()?;
    std::fs::rename(beside, path)
}

pub(crate) fn refusal(e: NcWriteError) -> ReadError {
    as_read(e)
}
