//! NumPy archives (`.npz`) and plain slabs of files, written and read on all cores.
//!
//! A checkpoint, a prepared start and most of the tables are `.npz` files: a zip archive with one `.npy` member per
//! array. Written plain, the archive is byte for byte the one `np.savez` writes; written packed, every member is a
//! deflate stream made of pieces that were packed side by side, and only where packing halves a piece. Read, every
//! member is checked against its size and its CRC-32: a damaged or cut-off archive is refused, never read as numbers.

use crate::read::capi::{fail, guarded};
use crate::read::storage::Storage;
use crate::read::{damaged, unsupported, ReadError, Result};
use flate2::{Compress, Compression, Crc, Decompress, FlushCompress, FlushDecompress, Status};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::mem::MaybeUninit;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

const PIECE: usize = 8 << 20;
const DEFLATE_PIECE: usize = 1 << 20;
const TRIAL: usize = 32 << 10;
const ZIP64_LIMIT: u64 = (1 << 31) - 1;
const LOCAL: usize = 30;
const LOCAL_EXTRA: usize = 20;
#[cfg(windows)]
const SYSTEM: u8 = 0;
#[cfg(not(windows))]
const SYSTEM: u8 = 3;

/// One array: the member's name, the `.npy` header, and the values where they are.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NpzMember {
    name: *const u8,
    name_len: u64,
    header: *const u8,
    header_len: u64,
    data: *const u8,
    data_len: u64,
}

/// Byte dimensions of one padded array. All zeroes mean a contiguous member.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NpzRows {
    width: u64,
    stride: u64,
    span: u64,
}

struct Padded<'a> {
    // Row padding may never have been written. Only the first width bytes of each row can be read.
    storage: &'a [MaybeUninit<u8>],
    width: usize,
    stride: usize,
    len: usize,
}

struct Member<'a> {
    name: &'a [u8],
    header: &'a [u8],
    data: &'a [u8],
    padded: Option<Padded<'a>>,
}

impl Member<'_> {
    fn len(&self) -> usize {
        self.padded.as_ref().map_or(self.data.len(), |p| p.len)
    }

    /// Gather at most one piece on a worker, even when a piece ends halfway through a row.
    fn piece(&self, begin: usize, end: usize) -> Cow<'_, [u8]> {
        let Some(p) = &self.padded else { return Cow::Borrowed(&self.data[begin..end]) };
        let mut bytes = Vec::with_capacity(end - begin);
        let mut at = begin;
        while at < end {
            let column = at % p.width;
            let count = (end - at).min(p.width - column);
            let offset = at / p.width * p.stride + column;
            let live = &p.storage[offset..offset + count];
            // SAFETY: this span is inside the initialized part of a row, checked at the archive boundary.
            bytes.extend_from_slice(unsafe { std::slice::from_raw_parts(live.as_ptr().cast::<u8>(), count) });
            at += count;
        }
        Cow::Owned(bytes)
    }
}

struct Done {
    offset: u64,
    size: u64,
    kept: u64,
    crc: u32,
    method: u16,
}

pub(crate) fn io(what: &str, e: std::io::Error) -> ReadError {
    ReadError::Io(format!("{what}: {e}"))
}

pub(crate) fn slice<'a>(p: *const u8, n: u64) -> &'a [u8] {
    if n == 0 { &[] } else { unsafe { std::slice::from_raw_parts(p, n as usize) } }
}

fn put16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// The header before a member, as Python's `zipfile` writes it with `force_zip64`: 1 January 1980, sizes in the extra.
fn local_header(name: &[u8], d: &Done) -> Vec<u8> {
    let mut out = Vec::with_capacity(LOCAL + name.len() + LOCAL_EXTRA);
    out.extend_from_slice(b"PK\x03\x04");
    out.extend_from_slice(&[45, 0]);
    put16(&mut out, 0);
    put16(&mut out, d.method);
    put16(&mut out, 0);
    put16(&mut out, 33);
    put32(&mut out, d.crc);
    put32(&mut out, u32::MAX);
    put32(&mut out, u32::MAX);
    put16(&mut out, name.len() as u16);
    put16(&mut out, LOCAL_EXTRA as u16);
    out.extend_from_slice(name);
    put16(&mut out, 1);
    put16(&mut out, 16);
    put64(&mut out, d.size);
    put64(&mut out, d.kept);
    out
}

fn central_header(out: &mut Vec<u8>, name: &[u8], d: &Done, limit: u64) {
    let mut extra = Vec::new();
    let big = d.size > limit || d.kept > limit;
    if big {
        put64(&mut extra, d.size);
        put64(&mut extra, d.kept);
    }
    if d.offset > limit {
        put64(&mut extra, d.offset);
    }
    if !extra.is_empty() {
        let mut head = Vec::new();
        put16(&mut head, 1);
        put16(&mut head, extra.len() as u16);
        head.append(&mut extra);
        extra = head;
    }
    out.extend_from_slice(b"PK\x01\x02");
    out.extend_from_slice(&[45, SYSTEM, 45, 0]);
    put16(out, 0);
    put16(out, d.method);
    put16(out, 0);
    put16(out, 33);
    put32(out, d.crc);
    put32(out, if big { u32::MAX } else { d.kept as u32 });
    put32(out, if big { u32::MAX } else { d.size as u32 });
    put16(out, name.len() as u16);
    put16(out, extra.len() as u16);
    put16(out, 0);
    put16(out, 0);
    put16(out, 0);
    put32(out, 0o600 << 16);
    put32(out, if d.offset > limit { u32::MAX } else { d.offset as u32 });
    out.extend_from_slice(name);
    out.extend_from_slice(&extra);
}

fn tail(members: &[Member<'_>], done: &[Done], start: u64, limit: u64) -> Vec<u8> {
    let mut out = Vec::new();
    for (m, d) in members.iter().zip(done) {
        central_header(&mut out, m.name, d, limit);
    }
    let size = out.len() as u64;
    let n = done.len() as u64;
    if n > u16::MAX as u64 || start > limit || size > limit {
        out.extend_from_slice(b"PK\x06\x06");
        put64(&mut out, 44);
        put16(&mut out, 45);
        put16(&mut out, 45);
        put32(&mut out, 0);
        put32(&mut out, 0);
        put64(&mut out, n);
        put64(&mut out, n);
        put64(&mut out, size);
        put64(&mut out, start);
        out.extend_from_slice(b"PK\x06\x07");
        put32(&mut out, 0);
        put64(&mut out, start + size);
        put32(&mut out, 1);
    }
    out.extend_from_slice(b"PK\x05\x06");
    put16(&mut out, 0);
    put16(&mut out, 0);
    put16(&mut out, n.min(u16::MAX as u64) as u16);
    put16(&mut out, n.min(u16::MAX as u64) as u16);
    put32(&mut out, size.min(u32::MAX as u64) as u32);
    put32(&mut out, start.min(u32::MAX as u64) as u32);
    put16(&mut out, 0);
    out
}

fn crc_of(parts: &[&[u8]]) -> Crc {
    let mut crc = Crc::new();
    for p in parts {
        crc.update(p);
    }
    crc
}

/// Run `n` jobs on `workers` threads; the first error ends them.
fn each(n: usize, workers: usize, job: impl Fn(usize) -> Result<()> + Sync) -> Result<()> {
    if n <= 1 || workers <= 1 {
        return (0..n).try_for_each(job);
    }
    let next = AtomicUsize::new(0);
    let failed: Mutex<Option<ReadError>> = Mutex::new(None);
    std::thread::scope(|s| {
        for _ in 0..workers.min(n) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        return;
                    }
                    if let Err(e) = job(i) {
                        next.store(n, Ordering::Relaxed);
                        failed.lock().unwrap().get_or_insert(e);
                        return;
                    }
                }
            });
        }
    });
    match failed.into_inner().unwrap() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

pub(crate) fn cores(asked: usize) -> usize {
    if asked > 0 { asked } else { std::thread::available_parallelism().map_or(1, |n| n.get()).min(16) }
}

/// The plain archive: one ordered stream of writes from this thread, the CRCs beside it.
fn write_plain<W: Write + Seek>(out: &mut W, members: &[Member<'_>], workers: usize, limit: u64) -> Result<u64> {
    let base = out.stream_position().map_err(|e| io("the archive", e))?;
    let mut done = Vec::with_capacity(members.len());
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    let mut offset = 0u64;
    for (i, m) in members.iter().enumerate() {
        let size = (m.header.len() + m.data.len()) as u64;
        done.push(Done { offset, size, kept: size, crc: 0, method: 0 });
        offset += (LOCAL + m.name.len() + LOCAL_EXTRA) as u64 + size;
        pieces.extend((0..m.data.len()).step_by(PIECE).map(|at| (i, at)));
    }
    let crcs: Vec<Mutex<Crc>> = pieces.iter().map(|_| Mutex::new(Crc::new())).collect();
    let mut written = Ok(());
    std::thread::scope(|s| {
        let sum = s.spawn(|| {
            each(pieces.len(), workers, |k| {
                let (i, at) = pieces[k];
                let data = members[i].data;
                *crcs[k].lock().unwrap() = crc_of(&[&data[at..(at + PIECE).min(data.len())]]);
                Ok(())
            })
        });
        written = (|| {
            for m in members {
                out.write_all(&vec![0u8; LOCAL + m.name.len() + LOCAL_EXTRA])?;
                out.write_all(m.header)?;
                for part in m.data.chunks(PIECE) {
                    out.write_all(part)?;
                }
            }
            Ok(())
        })()
        .map_err(|e| io("the archive could not be written", e));
        let _ = sum.join();
    });
    written?;
    let mut sums: Vec<Crc> = members.iter().map(|m| crc_of(&[m.header])).collect();
    for (k, &(i, _)) in pieces.iter().enumerate() {
        sums[i].combine(&crcs[k].lock().unwrap());
    }
    for (d, c) in done.iter_mut().zip(&sums) {
        d.crc = c.sum();
    }
    finish(out, members, &done, base, offset, limit)
}

fn finish<W: Write + Seek>(
    out: &mut W,
    members: &[Member<'_>],
    done: &[Done],
    base: u64,
    end: u64,
    limit: u64,
) -> Result<u64> {
    let end_records = tail(members, done, end, limit);
    let total = end + end_records.len() as u64;
    (|| {
        out.write_all(&end_records)?;
        for (m, d) in members.iter().zip(done) {
            out.seek(SeekFrom::Start(base + d.offset))?;
            out.write_all(&local_header(m.name, d))?;
        }
        out.seek(SeekFrom::Start(base + total))?;
        out.flush()
    })()
    .map_err(|e| io("the archive could not be written", e))?;
    Ok(total)
}

/// Raw deflate of `parts`; every piece but the last ends on a byte boundary, so that the pieces of a member follow one
/// another as one stream.
fn deflate(parts: &[&[u8]], last: bool, level: u32) -> Result<Vec<u8>> {
    let mut packer = Compress::new(Compression::new(level), false);
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut out = Vec::with_capacity(total / if level == 0 { 1 } else { 2 } + 1024);
    let bad = |e: flate2::CompressError| ReadError::Io(format!("deflate failed: {e}"));
    for part in parts {
        let begin = packer.total_in();
        while ((packer.total_in() - begin) as usize) < part.len() {
            if out.capacity() - out.len() < 4096 {
                out.reserve(out.capacity() / 2 + 65536);
            }
            let at = (packer.total_in() - begin) as usize;
            packer.compress_vec(&part[at..], &mut out, FlushCompress::None).map_err(bad)?;
        }
    }
    let flush = if last { FlushCompress::Finish } else { FlushCompress::Sync };
    loop {
        if out.capacity() - out.len() < 4096 {
            out.reserve(out.capacity() / 2 + 65536);
        }
        let status = packer.compress_vec(&[], &mut out, flush).map_err(bad)?;
        if last {
            if status == Status::StreamEnd {
                break;
            }
        } else if out.len() < out.capacity() {
            break;
        }
    }
    Ok(out)
}

fn worth_deflating(member: &Member<'_>, piece: &Piece) -> bool {
    let begin = piece.begin + (piece.end - piece.begin).saturating_sub(TRIAL) / 2;
    let sample = member.piece(begin, (begin + TRIAL).min(piece.end));
    !sample.is_empty() && deflate(&[&sample], true, 1).is_ok_and(|p| p.len() * 2 < sample.len())
}

struct Piece {
    member: usize,
    begin: usize,
    end: usize,
    last: bool,
    pack: bool,
}

/// Workers gather padded rows and optionally pack pieces. One thread writes in order, with at most four pieces
/// per worker in flight. A plain archive of contiguous arrays keeps the direct write path.
fn write_pieces_in_order<W: Write + Seek>(
    out: &mut W,
    members: &[Member<'_>],
    packed: bool,
    workers: usize,
    limit: u64,
) -> Result<u64> {
    let base = out.stream_position().map_err(|e| io("the archive", e))?;
    let mut pieces: Vec<Piece> = Vec::new();
    for (i, m) in members.iter().enumerate() {
        let n = m.len();
        for begin in (0..n.max(1)).step_by(DEFLATE_PIECE) {
            let end = (begin + DEFLATE_PIECE).min(n);
            pieces.push(Piece { member: i, begin, end, last: end == n, pack: false });
        }
    }
    let trials: Vec<AtomicUsize> = pieces.iter().map(|_| AtomicUsize::new(0)).collect();
    if packed {
        each(pieces.len(), workers, |k| {
            let p = &pieces[k];
            trials[k].store(worth_deflating(&members[p.member], p) as usize, Ordering::Relaxed);
            Ok(())
        })?;
    }
    let mut packs = vec![(0usize, 0usize); members.len()];
    for (p, t) in pieces.iter_mut().zip(&trials) {
        p.pack = t.load(Ordering::Relaxed) == 1;
        packs[p.member].0 += p.pack as usize;
        packs[p.member].1 += 1;
    }
    // A member with hardly a piece to pack is stored, and reads back at full speed.
    let deflated: Vec<bool> = packs.iter().map(|&(yes, all)| 8 * yes >= all).collect();

    struct State {
        next: usize,
        written: usize,
        ready: BTreeMap<usize, Result<(Option<Vec<u8>>, Crc)>>,
        stop: bool,
    }
    let state = Mutex::new(State { next: 0, written: 0, ready: BTreeMap::new(), stop: false });
    let wake = Condvar::new();
    let header = |p: &Piece| -> &[u8] { if p.begin == 0 { members[p.member].header } else { &[] } };
    let work = || {
        loop {
            let k = {
                let mut s = state.lock().unwrap();
                loop {
                    if s.stop || s.next >= pieces.len() {
                        return;
                    }
                    if s.next < s.written + 4 * workers {
                        break;
                    }
                    s = wake.wait(s).unwrap();
                }
                s.next += 1;
                s.next - 1
            };
            let p = &pieces[k];
            let data = members[p.member].piece(p.begin, p.end);
            let parts = [header(p), data.as_ref()];
            let result = if deflated[p.member] {
                deflate(&parts, p.last, p.pack as u32).map(|v| (Some(v), crc_of(&parts)))
            } else {
                let sum = crc_of(&parts);
                // Pass an already gathered piece to the writer. Contiguous arrays stay where they are.
                let gathered = match data {
                    Cow::Owned(bytes) => Some(bytes),
                    Cow::Borrowed(_) => None,
                };
                Ok((gathered, sum))
            };
            state.lock().unwrap().ready.insert(k, result);
            wake.notify_all();
        }
    };
    let mut done: Vec<Done> = Vec::with_capacity(members.len());
    let mut offset = 0u64;
    let mut outcome = Ok(());
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(work);
        }
        outcome = (|| {
            let mut crc = Crc::new();
            for (k, p) in pieces.iter().enumerate() {
                let (prepared, sum) = {
                    let mut s = state.lock().unwrap();
                    loop {
                        if let Some(r) = s.ready.remove(&k) {
                            break r;
                        }
                        s = wake.wait(s).unwrap();
                    }
                }?;
                let write = |out: &mut W, b: &[u8]| out.write_all(b).map_err(|e| io("the archive could not be written", e));
                if p.begin == 0 {
                    crc = Crc::new();
                    let head = LOCAL + members[p.member].name.len() + LOCAL_EXTRA;
                    write(out, &vec![0u8; head])?;
                    done.push(Done { offset, size: 0, kept: 0, crc: 0, method: if deflated[p.member] { 8 } else { 0 } });
                    offset += head as u64;
                }
                crc.combine(&sum);
                let d = done.last_mut().unwrap();
                d.size += (header(p).len() + (p.end - p.begin)) as u64;
                if !deflated[p.member] {
                    write(out, header(p))?;
                    d.kept += header(p).len() as u64;
                }
                let bytes = prepared.as_deref().unwrap_or_else(|| &members[p.member].data[p.begin..p.end]);
                write(out, bytes)?;
                d.kept += bytes.len() as u64;
                if p.last {
                    d.crc = crc.sum();
                    offset += d.kept;
                }
                state.lock().unwrap().written = k + 1;
                wake.notify_all();
            }
            Ok(())
        })();
        state.lock().unwrap().stop = true;
        wake.notify_all();
    });
    outcome?;
    finish(out, members, &done, base, offset, limit)
}

fn archive_member<'a>(m: &'a NpzMember, layout: NpzRows) -> Result<Member<'a>> {
    let NpzRows { width, stride, span } = layout;
    let invalid = || ReadError::Usage("invalid archive member dimensions or padded row bounds".into());
    if m.name_len > u16::MAX as u64
        || m.header_len > isize::MAX as u64
        || m.data_len > isize::MAX as u64
        || (m.name_len != 0 && m.name.is_null())
        || (m.header_len != 0 && m.header.is_null())
        || (m.data_len != 0 && m.data.is_null())
    {
        return Err(invalid());
    }
    let (data, padded) = if width == 0 && stride == 0 && span == 0 {
        (slice(m.data, m.data_len), None)
    } else {
        if width == 0 || stride < width || span > isize::MAX as u64 || m.data_len == 0 || !m.data_len.is_multiple_of(width) {
            return Err(invalid());
        }
        let rows = m.data_len / width;
        if (rows - 1).checked_mul(stride).and_then(|offset| offset.checked_add(width)) != Some(span)
            || stride > isize::MAX as u64
            || (m.data as usize).checked_add(span as usize).is_none()
        {
            return Err(invalid());
        }
        // SAFETY: the caller supplies the full allocation, including any uninitialized padding.
        let storage = unsafe { std::slice::from_raw_parts(m.data.cast::<MaybeUninit<u8>>(), span as usize) };
        let padded = Padded { storage, width: width as usize, stride: stride as usize, len: m.data_len as usize };
        (&[][..], Some(padded))
    };
    Ok(Member { name: slice(m.name, m.name_len), header: slice(m.header, m.header_len), data, padded })
}

fn archive_members<'a>(
    members: &'a [NpzMember],
    layouts: Option<&[NpzRows]>,
) -> Result<Vec<Member<'a>>> {
    members
        .iter()
        .enumerate()
        .map(|(i, m)| archive_member(m, layouts.map_or_else(NpzRows::default, |all| all[i])))
        .collect()
}

fn write_archive<W: Write + Seek>(
    out: &mut W,
    members: &[Member<'_>],
    packed: bool,
    workers: usize,
    limit: u64,
) -> Result<u64> {
    if packed || members.iter().any(|m| m.padded.is_some()) {
        write_pieces_in_order(out, members, packed, workers, limit)
    } else {
        write_plain(out, members, workers, limit)
    }
}

struct Entry {
    name: String,
    method: u16,
    crc: u32,
    kept: u64,
    size: u64,
    /// Where the member's bytes begin.
    at: u64,
}

/// An archive open for reading.
pub struct Archive {
    storage: Storage,
    entries: Vec<Entry>,
    listing: String,
}

fn u16_at(b: &[u8], at: usize) -> u64 {
    u16::from_le_bytes(b[at..at + 2].try_into().unwrap()) as u64
}
fn u32_at(b: &[u8], at: usize) -> u64 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as u64
}
fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

impl Archive {
    pub fn open(path: &Path) -> Result<Archive> {
        Archive::load(Storage::open(path)?)
    }

    fn load(storage: Storage) -> Result<Archive> {
        let name = storage.name().to_string();
        let len = storage.len();
        let back = len.min(65557) as usize;
        let end = storage.meta(len - back as u64, back)?;
        let Some(at) = (0..(back + 1).saturating_sub(22)).rev().find(|&i| {
            &end[i..i + 4] == b"PK\x05\x06" && i + 22 + u16_at(&end, i + 20) as usize == back
        }) else {
            return damaged(format!(
                "{name} is cut off or damaged: it is {len} bytes long and has no end-of-archive record"
            ));
        };
        let (mut count, mut size, mut start) = (u16_at(&end, at + 10), u32_at(&end, at + 12), u32_at(&end, at + 16));
        let mut directory_end = len - back as u64 + at as u64;
        if count == u16::MAX as u64 || size == u32::MAX as u64 || start == u32::MAX as u64 || directory_end >= 20 {
            if directory_end >= 20 {
                // Also where the sizes would fit: zipfile writes the 64-bit records from 2 GiB on.
                let locator = storage.meta(directory_end - 20, 20)?;
                if &locator[..4] == b"PK\x06\x07" {
                    let record_at = u64_at(&locator, 8);
                    let record = storage.meta(record_at, 56)?;
                    if &record[..4] != b"PK\x06\x06" {
                        return damaged(format!("{name}: the end records of the archive do not agree"));
                    }
                    count = u64_at(&record, 32);
                    size = u64_at(&record, 40);
                    start = u64_at(&record, 48);
                    directory_end = record_at;
                }
            }
        }
        if start.checked_add(size) != Some(directory_end) {
            return damaged(format!(
                "{name} is cut off or damaged: its directory should end at byte {directory_end}, and its own records \
                 say {}",
                start.saturating_add(size)
            ));
        }
        let raw = storage.meta(start, size as usize)?;
        let mut entries = Vec::new();
        let mut at = 0usize;
        for _ in 0..count {
            if at + 46 > raw.len() || &raw[at..at + 4] != b"PK\x01\x02" {
                return damaged(format!("{name}: the archive's directory is damaged"));
            }
            let flags = u16_at(&raw, at + 8);
            let method = u16_at(&raw, at + 10) as u16;
            let crc = u32_at(&raw, at + 16) as u32;
            let (mut kept, mut size, mut offset) = (u32_at(&raw, at + 20), u32_at(&raw, at + 24), u32_at(&raw, at + 42));
            let (n, x, c) = (u16_at(&raw, at + 28) as usize, u16_at(&raw, at + 30) as usize, u16_at(&raw, at + 32) as usize);
            let next = at + 46 + n + x + c;
            if next > raw.len() {
                return damaged(format!("{name}: the archive's directory is damaged"));
            }
            let member = String::from_utf8_lossy(&raw[at + 46..at + 46 + n]).into_owned();
            let mut extra = &raw[at + 46 + n..at + 46 + n + x];
            while extra.len() >= 4 {
                let (id, l) = (u16_at(extra, 0), u16_at(extra, 2) as usize);
                if 4 + l > extra.len() {
                    break;
                }
                if id == 1 {
                    let mut words = extra[4..4 + l].chunks_exact(8).map(|w| u64::from_le_bytes(w.try_into().unwrap()));
                    for field in [&mut size, &mut kept, &mut offset] {
                        if *field == u32::MAX as u64 {
                            match words.next() {
                                Some(v) => *field = v,
                                None => return damaged(format!("{name}: member {member} has no 64-bit sizes")),
                            }
                        }
                    }
                }
                extra = &extra[4 + l..];
            }
            if flags & 1 != 0 {
                return unsupported(format!("{name}: member {member} is encrypted"));
            }
            let local = storage.meta(offset, LOCAL)?;
            if &local[..4] != b"PK\x03\x04" {
                return damaged(format!("{name}: member {member} is not where the directory says"));
            }
            let begin = offset + LOCAL as u64 + u16_at(&local, 26) + u16_at(&local, 28);
            if begin.checked_add(kept).is_none_or(|e| e > start) {
                return damaged(format!("{name}: member {member} runs into the archive's directory; the file is damaged"));
            }
            if method == 0 && kept != size {
                return damaged(format!("{name}: member {member} is stored as it is, with two different sizes"));
            }
            entries.push(Entry { name: member, method, crc, kept, size, at: begin });
            at = next;
        }
        let mut listing = String::new();
        for e in &entries {
            // Tab and line end cannot be in a member name this library lists.
            if e.name.contains(['\t', '\n']) {
                return unsupported(format!("{name}: a member name with a tab or a line end"));
            }
            listing.push_str(&format!("{}\t{}\t{}\n", e.name, e.size, e.method));
        }
        Ok(Archive { storage, entries, listing })
    }

    fn bad(&self, e: &Entry, what: &str) -> ReadError {
        ReadError::Damaged(format!("{}: member {} {what}; the file is damaged", self.storage.name(), e.name))
    }

    /// The first bytes of a member (its `.npy` header).
    fn head(&self, index: usize, out: &mut [u8]) -> Result<usize> {
        let e = &self.entries[index];
        let want = (e.size as usize).min(out.len());
        if e.method == 0 {
            self.storage.read_into(e.at, &mut out[..want])?;
            return Ok(want);
        }
        let mut sink = Inflate::new(self, e)?;
        sink.fill(&mut out[..want])?;
        Ok(want)
    }
}

struct Inflate<'a> {
    archive: &'a Archive,
    entry: &'a Entry,
    unpacker: Decompress,
    input: Vec<u8>,
    have: usize,
    used: usize,
    read: u64,
    ended: bool,
}

impl<'a> Inflate<'a> {
    fn new(archive: &'a Archive, entry: &'a Entry) -> Result<Inflate<'a>> {
        if entry.method != 8 {
            return unsupported(format!(
                "{}: member {} is packed with zip method {}; this reader takes plain and deflated members",
                archive.storage.name(),
                entry.name,
                entry.method
            ));
        }
        Ok(Inflate {
            archive,
            entry,
            unpacker: Decompress::new(false),
            input: vec![0; (entry.kept as usize).clamp(1, 1 << 20)],
            have: 0,
            used: 0,
            read: 0,
            ended: false,
        })
    }

    fn fill(&mut self, out: &mut [u8]) -> Result<()> {
        let mut done = 0;
        while done < out.len() {
            if self.ended {
                return Err(self.archive.bad(self.entry, "is shorter than the directory says"));
            }
            done += self.step(&mut out[done..])?;
        }
        Ok(())
    }

    fn step(&mut self, out: &mut [u8]) -> Result<usize> {
        if self.used == self.have && self.read < self.entry.kept {
            let n = (self.entry.kept - self.read).min(self.input.len() as u64) as usize;
            self.archive.storage.read_into(self.entry.at + self.read, &mut self.input[..n])?;
            self.read += n as u64;
            self.have = n;
            self.used = 0;
        }
        let (before_in, before_out) = (self.unpacker.total_in(), self.unpacker.total_out());
        let status = self
            .unpacker
            .decompress(&self.input[self.used..self.have], out, FlushDecompress::None)
            .map_err(|e| self.archive.bad(self.entry, &format!("does not unpack ({e})")))?;
        let took = (self.unpacker.total_in() - before_in) as usize;
        let gave = (self.unpacker.total_out() - before_out) as usize;
        self.used += took;
        if status == Status::StreamEnd {
            self.ended = true;
        } else if took == 0 && gave == 0 && self.used == self.have && self.read == self.entry.kept && !out.is_empty() {
            return Err(self.archive.bad(self.entry, "ends in the middle of its packed data"));
        }
        Ok(gave)
    }
}

/// One member to read: its first `skip` bytes are left out, the rest goes to `out`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NpzJob {
    index: u64,
    skip: u64,
    out: *mut u8,
    out_len: u64,
}

unsafe impl Send for NpzJob {}
unsafe impl Sync for NpzJob {}

fn read_members(archive: &Archive, jobs: &[NpzJob], workers: usize) -> Result<()> {
    // Plain members in pieces, packed members whole.
    enum Work {
        Plain { job: usize, piece: usize, at: u64, len: usize },
        Packed(usize),
    }
    let mut work = Vec::new();
    let mut n_pieces = vec![0usize; jobs.len()];
    for (j, job) in jobs.iter().enumerate() {
        let Some(e) = archive.entries.get(job.index as usize) else {
            return Err(ReadError::Usage(format!("no member {} in the archive", job.index)));
        };
        if job.skip.checked_add(job.out_len) != Some(e.size) {
            return Err(archive.bad(e, &format!("holds {} bytes, and its header asks for {}", e.size,
                                               job.skip.saturating_add(job.out_len))));
        }
        if e.method != 0 {
            work.push(Work::Packed(j));
            continue;
        }
        let mut at = 0u64;
        while at < job.out_len {
            let len = (job.out_len - at).min(PIECE as u64) as usize;
            work.push(Work::Plain { job: j, piece: n_pieces[j], at, len });
            n_pieces[j] += 1;
            at += len as u64;
        }
    }
    let sums: Vec<Vec<Mutex<Crc>>> =
        n_pieces.iter().map(|&n| (0..n).map(|_| Mutex::new(Crc::new())).collect()).collect();
    each(work.len(), workers, |k| {
        match work[k] {
            Work::Plain { job: j, piece, at, len } => {
                let (job, e) = (&jobs[j], &archive.entries[jobs[j].index as usize]);
                let out = unsafe { std::slice::from_raw_parts_mut(job.out.add(at as usize), len) };
                archive.storage.read_into(e.at + job.skip + at, out)?;
                *sums[j][piece].lock().unwrap() = crc_of(&[out]);
            }
            Work::Packed(j) => {
                let (job, e) = (&jobs[j], &archive.entries[jobs[j].index as usize]);
                let mut from = Inflate::new(archive, e)?;
                let mut head = vec![0u8; job.skip as usize];
                from.fill(&mut head)?;
                let mut crc = crc_of(&[&head]);
                let mut at = 0usize;
                while at < job.out_len as usize {
                    let len = (job.out_len as usize - at).min(1 << 18);
                    let out = unsafe { std::slice::from_raw_parts_mut(job.out.add(at), len) };
                    from.fill(out)?;
                    crc.update(out);
                    at += len;
                }
                while !from.ended {
                    if from.step(&mut [0u8; 64])? != 0 {
                        return Err(archive.bad(e, "is longer than the directory says"));
                    }
                }
                if crc.sum() != e.crc {
                    return Err(archive.bad(e, "fails its CRC-32"));
                }
            }
        }
        Ok(())
    })?;
    for (j, job) in jobs.iter().enumerate() {
        let e = &archive.entries[job.index as usize];
        if e.method != 0 {
            continue;
        }
        let mut head = vec![0u8; job.skip as usize];
        archive.storage.read_into(e.at, &mut head)?;
        let mut crc = crc_of(&[&head]);
        for s in &sums[j] {
            crc.combine(&s.lock().unwrap());
        }
        if crc.sum() != e.crc {
            return Err(archive.bad(e, "fails its CRC-32"));
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ C ABI

pub(crate) fn path_of(raw: &[u8]) -> PathBuf {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        PathBuf::from(std::ffi::OsStr::from_bytes(raw))
    }
    #[cfg(not(unix))]
    {
        PathBuf::from(String::from_utf8_lossy(raw).into_owned())
    }
}

/// Run `body` on a new file at `path` (`target` 0) or on the caller's open file `file` (1), which stays open.
fn onto<T>(path: &[u8], file: i64, target: u32, body: impl FnOnce(&mut File) -> Result<T>) -> Result<T> {
    if target != 1 {
        let path = path_of(path);
        let mut out = File::create(&path).map_err(|e| io(&format!("cannot write {}", path.display()), e))?;
        return body(&mut out);
    }
    #[cfg(unix)]
    let mut out = std::mem::ManuallyDrop::new(unsafe {
        <File as std::os::fd::FromRawFd>::from_raw_fd(file as std::os::fd::RawFd)
    });
    #[cfg(windows)]
    let mut out = std::mem::ManuallyDrop::new(unsafe {
        <File as std::os::windows::io::FromRawHandle>::from_raw_handle(file as usize as *mut std::ffi::c_void)
    });
    body(&mut out)
}

/// Write one `.npy` file: its header, then the values. `target` and `file` as in [`gpuwm_npz_write`].
///
/// # Safety
/// The pointers must hold their lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_npy_write(
    path: *const u8,
    path_len: usize,
    file: i64,
    target: u32,
    header: *const u8,
    header_len: u64,
    data: *const u8,
    data_len: u64,
) -> i32 {
    guarded(|| {
        let result = onto(slice(path, path_len as u64), file, target, |out| {
            out.write_all(slice(header, header_len))
                .and_then(|()| out.write_all(slice(data, data_len)))
                .map_err(|e| io("cannot write the array", e))
        });
        match result {
            Ok(()) => 0,
            Err(e) => fail(&e),
        }
    })
}

/// Write an archive. `target` 0: a new file at `path`; 1: the open file whose descriptor (Windows: handle) is `file`,
/// from where it stands. `packed` 1 deflates where it pays. `workers` 0 means all cores, at most 16. `zip64_from` is the
/// size from which 64-bit records are written, 0 for zipfile's own (a test lowers it).
///
/// # Safety
/// `members` must hold `n` members whose pointers hold their lengths; `size` one number.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_npz_write(
    path: *const u8,
    path_len: usize,
    file: i64,
    target: u32,
    members: *const NpzMember,
    n: usize,
    packed: u32,
    workers: usize,
    zip64_from: u64,
    size: *mut u64,
) -> i32 {
    unsafe {
        gpuwm_npz_write_rows(path, path_len, file, target, members, n, std::ptr::null(), packed, workers, zip64_from, size)
    }
}

/// Write as in [`gpuwm_npz_write`], with optional row dimensions for each member. The member's data length
/// counts only the live bytes. Its span includes padding between rows and ends with the last live byte.
///
/// # Safety
/// The same as [`gpuwm_npz_write`]. `layouts` is null or holds `n` records. Each padded member must have
/// `span` bytes in a single allocation, immutable for this call, with the live part of each row initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_npz_write_rows(
    path: *const u8,
    path_len: usize,
    file: i64,
    target: u32,
    members: *const NpzMember,
    n: usize,
    layouts: *const NpzRows,
    packed: u32,
    workers: usize,
    zip64_from: u64,
    size: *mut u64,
) -> i32 {
    guarded(|| {
        if n > u16::MAX as usize {
            return fail(&ReadError::Usage(format!("an archive of {n} members; the format holds 65,535")));
        }
        if (n != 0 && members.is_null()) || size.is_null() {
            return fail(&ReadError::Usage("missing archive members or output size".into()));
        }
        let members = if n == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(members, n) } };
        let layouts = if layouts.is_null() { None } else { Some(unsafe { std::slice::from_raw_parts(layouts, n) }) };
        let members = match archive_members(members, layouts) {
            Ok(m) => m,
            Err(e) => return fail(&e),
        };
        let limit = if zip64_from == 0 { ZIP64_LIMIT } else { zip64_from };
        let result = onto(slice(path, path_len as u64), file, target, |out| {
            write_archive(out, &members, packed != 0, cores(workers), limit)
        });
        match result {
            Ok(total) => {
                unsafe { *size = total };
                0
            }
            Err(e) => fail(&e),
        }
    })
}

/// Open the archive at `path` (`data` null) or in memory (`path` is then its name in messages).
///
/// # Safety
/// The pointers must hold their lengths and `out` one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_npz_open(
    path: *const u8,
    path_len: usize,
    data: *const u8,
    len: usize,
    out: *mut *mut Archive,
) -> i32 {
    guarded(|| {
        let raw = slice(path, path_len as u64);
        let opened = if data.is_null() {
            Archive::open(&path_of(raw))
        } else {
            Archive::load(Storage::memory(&String::from_utf8_lossy(raw), slice(data, len as u64).to_vec()))
        };
        match opened {
            Ok(a) => {
                unsafe { *out = Box::into_raw(Box::new(a)) };
                0
            }
            Err(e) => fail(&e),
        }
    })
}

/// # Safety
/// `archive` must come from [`gpuwm_npz_open`] and must not be used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_npz_close(archive: *mut Archive) {
    if !archive.is_null() {
        guarded(|| {
            drop(unsafe { Box::from_raw(archive) });
            0
        });
    }
}

/// The members, one a line: name, tab, bytes, tab, zip method. Valid until the archive is closed.
///
/// # Safety
/// `archive` must be open; `text` and `len` must hold one value each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_npz_list(archive: *const Archive, text: *mut *const u8, len: *mut usize) -> i32 {
    guarded(|| {
        let a = unsafe { &*archive };
        unsafe {
            *text = a.listing.as_ptr();
            *len = a.listing.len();
        }
        0
    })
}

/// The first bytes of member `index`, at most `cap`; returns how many, or a negative code.
///
/// # Safety
/// `archive` must be open and `out` have room for `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_npz_head(archive: *const Archive, index: usize, out: *mut u8, cap: usize) -> i64 {
    let mut n = 0usize;
    let code = guarded(|| {
        let a = unsafe { &*archive };
        if index >= a.entries.len() {
            return fail(&ReadError::Usage(format!("no member {index} in the archive")));
        }
        match a.head(index, unsafe { std::slice::from_raw_parts_mut(out, cap) }) {
            Ok(v) => {
                n = v;
                0
            }
            Err(e) => fail(&e),
        }
    });
    if code == 0 { n as i64 } else { -(code as i64) }
}

/// Read members into the memory each job names, checked against size and CRC-32.
///
/// # Safety
/// `archive` must be open; `jobs` must hold `n` jobs whose buffers have room for their lengths and do not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_npz_read(archive: *const Archive, jobs: *const NpzJob, n: usize, workers: usize) -> i32 {
    guarded(|| {
        let jobs = if n == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(jobs, n) } };
        match read_members(unsafe { &*archive }, jobs, cores(workers)) {
            Ok(()) => 0,
            Err(e) => fail(&e),
        }
    })
}

/// Fill `out` with the bytes of a file from `offset`, on all cores.
///
/// # Safety
/// `path` must hold `path_len` bytes and `out` have room for `len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_file_read(path: *const u8, path_len: usize, offset: u64, out: *mut u8, len: u64) -> i32 {
    guarded(|| {
        let result = Storage::open(&path_of(slice(path, path_len as u64))).and_then(|s| {
            let at = out as usize;
            let n = len.div_ceil(PIECE as u64) as usize;
            each(n, cores(0), |k| {
                let from = k as u64 * PIECE as u64;
                let size = (len - from).min(PIECE as u64) as usize;
                s.read_into(offset + from, unsafe {
                    std::slice::from_raw_parts_mut((at as *mut u8).add(from as usize), size)
                })
            })
        });
        match result {
            Ok(()) => 0,
            Err(e) => fail(&e),
        }
    })
}

/// Bytes of a new file, piece after piece, wherever they lie in memory.
#[repr(C)]
pub struct FilePiece {
    pub data: *const u8,
    pub len: u64,
}

/// SHA-256 of everything in `pieces` (where `all`), and of each `block` bytes of it (0: none) into `sums`, 32 bytes each.
fn digests(pieces: &[&[u8]], all: bool, block: u64, sums: usize, threads: usize) -> Result<[u8; 32]> {
    use sha2::{Digest, Sha256};
    let total: u64 = pieces.iter().map(|p| p.len() as u64).sum();
    let n = if block == 0 { 0 } else { total.div_ceil(block) };
    std::thread::scope(|scope| {
        let whole = scope.spawn(|| {
            let mut sum = Sha256::new();
            pieces.iter().filter(|_| all).for_each(|piece| sum.update(piece));
            sum.finalize()
        });
        each(n as usize, cores(threads), |k| {
            let (from, to) = (k as u64 * block, ((k as u64 + 1) * block).min(total));
            let (mut sum, mut at) = (Sha256::new(), 0u64);
            for piece in pieces {
                let end = at + piece.len() as u64;
                if end > from && at < to {
                    sum.update(&piece[(from.max(at) - at) as usize..(to.min(end) - at) as usize]);
                }
                at = end;
            }
            // Every job has 32 bytes of its own.
            unsafe { std::ptr::copy_nonoverlapping(sum.finalize().as_ptr(), (sums as *mut u8).add(k * 32), 32) };
            Ok(())
        })?;
        whole.join().map(Into::into).map_err(|_| ReadError::Io("cannot take a SHA-256".into()))
    })
}

/// Write `pieces` one after another as the new file `path`, on several cores, and give the file's [`digests`], which
/// are taken from the same words beside the write. The bytes are on the disk when this returns if `durable` is 1.
fn write_pieces(path: &Path, pieces: &[&[u8]], durable: bool, threads: usize, block: u64, sums: usize) -> Result<[u8; 32]> {
    let wrong = |e| io(&format!("cannot write {}", path.display()), e);
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(path).map_err(wrong)?;
    let (mut jobs, mut at) = (Vec::new(), 0u64);
    for piece in pieces {
        for part in piece.chunks(PIECE) {
            jobs.push((at, part));
            at += part.len() as u64;
        }
    }
    file.set_len(at).map_err(wrong)?;
    let digest = std::thread::scope(|scope| {
        let sum = scope.spawn(|| digests(pieces, true, block, sums, threads));
        each(jobs.len(), cores(threads), |k| {
            let (at, part) = jobs[k];
            #[cfg(unix)]
            let done = std::os::unix::fs::FileExt::write_all_at(&file, part, at);
            #[cfg(windows)]
            let done = (|| {
                let mut from = 0;
                while from < part.len() {
                    from += std::os::windows::fs::FileExt::seek_write(&file, &part[from..], at + from as u64)?;
                }
                Ok(())
            })();
            done.map_err(wrong)
        })?;
        sum.join().map_err(|_| ReadError::Io(format!("cannot take the SHA-256 of {}", path.display())))?
    })?;
    if durable {
        file.sync_all().map_err(wrong)?;
    }
    Ok(digest)
}

/// SHA-256 of a file's bytes into `sum`: one thread reads while another counts.
///
/// # Safety
/// `path` must hold `path_len` bytes and `sum` have room for 32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_file_sha256(path: *const u8, path_len: usize, sum: *mut u8) -> i32 {
    guarded(|| {
        let path = path_of(slice(path, path_len as u64));
        let what = |doing: &str, e: std::io::Error| match e.kind() {
            std::io::ErrorKind::NotFound => ReadError::Missing(format!("no such file: {}", path.display())),
            _ => io(&format!("cannot {doing} {}", path.display()), e),
        };
        let result = File::open(&path).map_err(|e| what("open", e)).and_then(|mut file| {
            use sha2::Digest;
            let mut hash = sha2::Sha256::new();
            let (full, filled) = std::sync::mpsc::sync_channel::<std::io::Result<Vec<u8>>>(3);
            let (used, empty) = std::sync::mpsc::channel::<Vec<u8>>();
            std::thread::scope(|scope| {
                scope.spawn(move || {
                    loop {
                        let mut block = empty.try_recv().unwrap_or_default();
                        block.resize(4 << 20, 0);
                        let mut held = 0;
                        while held < block.len() {
                            match std::io::Read::read(&mut file, &mut block[held..]) {
                                Ok(0) => break,
                                Ok(n) => held += n,
                                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                                Err(e) => {
                                    let _ = full.send(Err(e));
                                    return;
                                }
                            }
                        }
                        let last = held < block.len();
                        block.truncate(held);
                        if full.send(Ok(block)).is_err() || last {
                            return;
                        }
                    }
                });
                for block in filled {
                    let block = block.map_err(|e| what("read", e))?;
                    hash.update(&block);
                    let _ = used.send(block);
                }
                Ok(hash.finalize())
            })
        });
        match result {
            Ok(found) => {
                unsafe { std::slice::from_raw_parts_mut(sum, 32) }.copy_from_slice(&found);
                0
            }
            Err(e) => fail(&e),
        }
    })
}

/// SHA-256 of `len` bytes of memory into `sum` (null: not taken), and of each `block` bytes of them (0: none) into `sums`.
///
/// # Safety
/// `data` must hold `len` bytes, `sum` 32 bytes and `sums` 32 for every block.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_sha256(data: *const u8, len: u64, block: u64, sum: *mut u8, sums: *mut u8) -> i32 {
    guarded(|| match digests(&[slice(data, len)], !sum.is_null(), block, sums as usize, 0) {
        Ok(digest) => {
            if !sum.is_null() {
                unsafe { std::ptr::copy_nonoverlapping(digest.as_ptr(), sum, 32) };
            }
            0
        }
        Err(e) => fail(&e),
    })
}

/// Write a new file from pieces of memory; `sum` takes its SHA-256 (32 bytes), `sums` that of every `block` bytes.
///
/// # Safety
/// `path` must hold `path_len` bytes, `pieces` `n` entries whose memory stays as it is, `sum` 32 bytes and `sums` 32
/// for every block (`block` 0: none).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_file_write(
    path: *const u8,
    path_len: usize,
    pieces: *const FilePiece,
    n: usize,
    durable: i32,
    threads: usize,
    block: u64,
    sum: *mut u8,
    sums: *mut u8,
) -> i32 {
    guarded(|| {
        let given = if n == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(pieces, n) } };
        let parts: Vec<&[u8]> = given.iter().map(|p| slice(p.data, p.len)).collect();
        match write_pieces(&path_of(slice(path, path_len as u64)), &parts, durable != 0, threads, block, sums as usize) {
            Ok(digest) => {
                unsafe { std::ptr::copy_nonoverlapping(digest.as_ptr(), sum, 32) };
                0
            }
            Err(e) => fail(&e),
        }
    })
}

/// A SHA-256 to be counted on with [`gpuwm_sha256_more`] and ended with [`gpuwm_sha256_end`].
#[unsafe(no_mangle)]
pub extern "C" fn gpuwm_sha256_begin() -> *mut sha2::Sha256 {
    Box::into_raw(Box::default())
}

/// Count `n` pieces of memory, one after another, into the running SHA-256.
///
/// # Safety
/// `hash` must come from [`gpuwm_sha256_begin`], and `pieces` hold `n` entries whose memory stays as it is.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_sha256_more(hash: *mut sha2::Sha256, pieces: *const FilePiece, n: usize) -> i32 {
    guarded(|| {
        let given = if n == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(pieces, n) } };
        let hash = unsafe { &mut *hash };
        given.iter().for_each(|piece| sha2::Digest::update(hash, slice(piece.data, piece.len)));
        0
    })
}

/// The 32 bytes of the running SHA-256 as it stands; it can be counted on after.
///
/// # Safety
/// `rows` pieces of `bytes` bytes that begin every `step` bytes from `data`: the rows of a field that is padded.
///
/// `hash` must come from [`gpuwm_sha256_begin`], and the rows stay as they are until this returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_sha256_rows(hash: *mut sha2::Sha256, data: *const u8, rows: u64, bytes: u64, step: u64) -> i32 {
    guarded(|| {
        let hash = unsafe { &mut *hash };
        for row in 0..rows {
            sha2::Digest::update(hash, slice(unsafe { data.add((row * step) as usize) }, bytes));
        }
        0
    })
}

/// `hash` must come from [`gpuwm_sha256_begin`], and `sum` have room for 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_sha256_so_far(hash: *const sha2::Sha256, sum: *mut u8) -> i32 {
    guarded(|| {
        let done = sha2::Digest::finalize(unsafe { &*hash }.clone());
        unsafe { std::ptr::copy_nonoverlapping(done.as_ptr(), sum, 32) };
        0
    })
}

/// Count up to `len` bytes of the open file `file` from `at` on into the running SHA-256, one thread reading ahead of the
/// one that counts; `got` takes how many there were, fewer than `len` only where the file ends.
///
/// # Safety
/// `hash` must come from [`gpuwm_sha256_begin`], `file` be an open file and `got` hold one number.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_sha256_file(hash: *mut sha2::Sha256, file: i64, at: u64, len: u64, got: *mut u64) -> i32 {
    guarded(|| {
        let (hash, file) = (unsafe { &mut *hash }, crate::open::borrowed(file));
        let (full, filled) = std::sync::mpsc::sync_channel::<std::io::Result<Vec<u8>>>(3);
        let (used, empty) = std::sync::mpsc::channel::<Vec<u8>>();
        let mut counted = 0;
        let done = std::thread::scope(|scope| {
            let file = &file;
            scope.spawn(move || {
                let mut from = 0;
                while from < len {
                    let want = (len - from).min(4 << 20) as usize;
                    let mut block = empty.try_recv().unwrap_or_default();
                    block.resize(want, 0);
                    let read = crate::open::read_at(file, &mut block, at + from);
                    let held = *read.as_ref().unwrap_or(&0);
                    block.truncate(held);
                    from += held as u64;
                    if full.send(read.map(|_| block)).is_err() || held < want {
                        return;
                    }
                }
            });
            for block in filled {
                let block = block?;
                sha2::Digest::update(&mut *hash, &block);
                counted += block.len() as u64;
                let _ = used.send(block);
            }
            Ok(())
        });
        unsafe { *got = counted };
        done.map_or_else(|e| fail(&io("cannot read the open file", e)), |()| 0)
    })
}

/// End the running SHA-256 and free it; `sum` takes its 32 bytes (null: they are not wanted).
///
/// # Safety
/// `hash` must come from [`gpuwm_sha256_begin`] and is gone after this; `sum` must have room for 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_sha256_end(hash: *mut sha2::Sha256, sum: *mut u8) -> i32 {
    guarded(|| {
        let done = sha2::Digest::finalize(*unsafe { Box::from_raw(hash) });
        if !sum.is_null() {
            unsafe { std::ptr::copy_nonoverlapping(done.as_ptr(), sum, 32) };
        }
        0
    })
}

/// Unpack a gzip file whole; the block is freed with `gpuwm_ncread_free`.
///
/// # Safety
/// `path` must hold `path_len` bytes; `out` and `size` one value each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_gzip_read(path: *const u8, path_len: usize, out: *mut *mut u8, size: *mut usize) -> i32 {
    guarded(|| {
        let path = path_of(slice(path, path_len as u64));
        let result = File::open(&path)
            .map_err(|e| match e.kind() {
                std::io::ErrorKind::NotFound => ReadError::Missing(format!("no such file: {}", path.display())),
                _ => io(&format!("cannot open {}", path.display()), e),
            })
            .and_then(|f| {
                let mut bytes = Vec::new();
                flate2::read::MultiGzDecoder::new(std::io::BufReader::with_capacity(1 << 20, f))
                    .read_to_end(&mut bytes)
                    .map_err(|e| ReadError::Damaged(format!("{} does not unpack: {e}", path.display())))?;
                Ok(bytes)
            });
        match result {
            Ok(bytes) => {
                let block = bytes.into_boxed_slice();
                unsafe {
                    *size = block.len();
                    *out = Box::into_raw(block) as *mut u8;
                }
                0
            }
            Err(e) => fail(&e),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn members(arrays: &[(&'static str, Vec<u8>)]) -> Vec<NpzMember> {
        arrays
            .iter()
            .map(|(n, d)| NpzMember {
                name: n.as_ptr(),
                name_len: n.len() as u64,
                header: b"HEAD".as_ptr(),
                header_len: 4,
                data: d.as_ptr(),
                data_len: d.len() as u64,
            })
            .collect()
    }

    #[test]
    fn padded_rows_match_contiguous_arrays_across_piece_boundaries() {
        let (width, stride, rows) = (225 * 4, 256 * 4, 2500);
        let mut storage = vec![0xabu8; stride * rows];
        let mut flat = Vec::new();
        for (row, bytes) in storage.chunks_exact_mut(stride).enumerate() {
            bytes[..width].fill(row as u8);
            flat.extend_from_slice(&bytes[..width]);
        }
        let arrays = [("field.npy", flat), ("other.npy", vec![3u8; 16]), ("empty.npy", Vec::new())];
        let original = members(&arrays);
        let mut views = original.clone();
        views[0].data = storage.as_ptr();
        let mut layouts = [NpzRows::default(); 3];
        layouts[0] = NpzRows { width: width as u64, stride: stride as u64, span: ((rows - 1) * stride + width) as u64 };
        let direct = archive_members(&original, None).unwrap();
        let padded = archive_members(&views, Some(&layouts)).unwrap();
        for packed in [false, true] {
            let mut want = std::io::Cursor::new(Vec::new());
            let mut got = std::io::Cursor::new(Vec::new());
            write_archive(&mut want, &direct, packed, 2, 1 << 20).unwrap();
            write_archive(&mut got, &padded, packed, 2, 1 << 20).unwrap();
            assert!(got.into_inner() == want.into_inner());
        }
    }

    #[test]
    fn padded_row_dimensions_are_checked_before_reading() {
        let arrays = [("field.npy", vec![0u8; 64])];
        let mut field = members(&arrays)[0];
        field.data_len = 24;
        let valid = NpzRows { width: 8, stride: 16, span: 40 };
        assert!(archive_member(&field, valid).is_ok());
        for layout in [
            NpzRows { width: 0, ..valid },
            NpzRows { width: 7, ..valid },
            NpzRows { stride: 7, ..valid },
            NpzRows { stride: u64::MAX, ..valid },
            NpzRows { span: 39, ..valid },
            NpzRows { span: u64::MAX, ..valid },
        ] {
            assert!(archive_member(&field, layout).is_err());
        }
        field.data = std::ptr::null();
        assert!(archive_member(&field, valid).is_err());
    }

    #[test]
    fn both_archives_read_back_and_damage_is_refused() {
        let noise: Vec<u8> = (0..3_000_001u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let arrays = [("zero.npy", vec![0u8; 5_000_000]), ("noise.npy", noise), ("empty.npy", Vec::new())];
        for packed in [false, true] {
            let mut file = std::io::Cursor::new(Vec::new());
            let fields = members(&arrays);
            let total = write_archive(&mut file, &archive_members(&fields, None).unwrap(), packed, 4, ZIP64_LIMIT).unwrap();
            let bytes = file.into_inner();
            assert_eq!(total as usize, bytes.len());
            assert!(!packed || bytes.len() < 3_100_000);
            let a = Archive::load(Storage::memory("mem", bytes.clone())).unwrap();
            let mut outs: Vec<Vec<u8>> = arrays.iter().map(|(_, d)| vec![7u8; d.len()]).collect();
            let jobs: Vec<NpzJob> = outs
                .iter_mut()
                .enumerate()
                .map(|(i, o)| NpzJob { index: i as u64, skip: 4, out: o.as_mut_ptr(), out_len: o.len() as u64 })
                .collect();
            read_members(&a, &jobs, 3).unwrap();
            for ((_, want), got) in arrays.iter().zip(&outs) {
                assert!(want == got);
            }
            for cut in [0, 1, 21, 5000, bytes.len() / 2, bytes.len() - 1] {
                assert!(Archive::load(Storage::memory("mem", bytes[..cut].to_vec())).is_err());
            }
            let mut flipped = bytes.clone();
            let at = flipped.len() / 2;
            flipped[at] ^= 4;
            let a = Archive::load(Storage::memory("mem", flipped)).unwrap();
            assert!(read_members(&a, &jobs, 3).is_err());
        }
    }
}
