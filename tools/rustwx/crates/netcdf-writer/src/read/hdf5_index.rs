//! Where the chunks of a dataset are (all five chunk indexes HDF5 writes), and the fractal heaps and version 2
//! B-trees that hold many links or attributes.

use super::hdf5::{ChunkIndexKind, Cur, H5Layout, Layout, H5, UNDEF};
use super::{damaged, unsupported, Result};

#[derive(Clone, Copy, Debug)]
pub(crate) struct ChunkAt {
    /// Row-major number of the chunk in the grid over the dataset's extent.
    pub number: u64,
    pub address: u64,
    pub size: u64,
    /// Bit `i` set: filter `i` was skipped for this chunk.
    pub mask: u32,
}

/// The chunks that exist, sorted by number. One that is absent was never written and reads as the fill value.
#[derive(Debug, Default)]
pub(crate) struct ChunkMap {
    pub chunks: Vec<ChunkAt>,
}

impl ChunkMap {
    pub fn get(&self, number: u64) -> Option<&ChunkAt> {
        self.chunks.binary_search_by_key(&number, |c| c.number).ok().map(|i| &self.chunks[i])
    }
}

struct Builder<'a, 'b> {
    h: &'a H5<'b>,
    what: &'a str,
    extent: &'a [u64],
    max_extent: &'a [u64],
    chunk: &'a [u64],
    chunk_bytes: u64,
    filtered: bool,
    out: Vec<ChunkAt>,
}

pub(crate) fn chunk_map(h: &H5<'_>, what: &str, l: &H5Layout) -> Result<ChunkMap> {
    let Layout::Chunked { address, chunk, index } = &l.layout else {
        return Ok(ChunkMap::default());
    };
    let chunk_bytes = match super::hdf5::product(chunk).and_then(|n| n.checked_mul(l.element as u64)) {
        Some(n) if n <= u32::MAX as u64 || l.filters.is_empty() => n,
        _ => return damaged(format!("{}: variable {what} has chunks of more than 4 GiB", h.name())),
    };
    let mut b = Builder {
        h,
        what,
        extent: &l.extent,
        max_extent: &l.max_extent,
        chunk,
        chunk_bytes,
        filtered: !l.filters.is_empty(),
        out: Vec::new(),
    };
    if *address != UNDEF && !l.extent.contains(&0) {
        match index {
            ChunkIndexKind::BTree1 => b.btree1(*address, None)?,
            ChunkIndexKind::Single { size, mask } => {
                let size = size.unwrap_or(chunk_bytes);
                b.out.push(ChunkAt { number: 0, address: *address, size, mask: *mask });
            }
            ChunkIndexKind::Implicit => b.implicit(*address)?,
            ChunkIndexKind::FixedArray => b.fixed_array(*address)?,
            ChunkIndexKind::ExtensibleArray => b.extensible_array(*address)?,
            ChunkIndexKind::BTree2 => b.btree2(*address)?,
        }
    }
    let mut chunks = b.out;
    chunks.sort_by_key(|c| c.number);
    if chunks.windows(2).any(|w| w[0].number == w[1].number) {
        return damaged(format!("{}: variable {what} has two chunks at one place; the file is damaged", h.name()));
    }
    let room = h.storage.len() - h.sup.base;
    for c in &chunks {
        if c.address.checked_add(c.size).is_none_or(|end| end > room) {
            return damaged(format!(
                "{} is cut off or damaged: a chunk of variable {what} needs the file to reach byte {}, and it is {} \
                 bytes long",
                h.name(),
                c.address.saturating_add(c.size).saturating_add(h.sup.base),
                h.storage.len()
            ));
        }
        if !l.filters.is_empty() {
            continue;
        }
        if c.size != chunk_bytes {
            return damaged(format!(
                "{}: a chunk of variable {what} has {} bytes where {chunk_bytes} are due",
                h.name(),
                c.size
            ));
        }
    }
    Ok(ChunkMap { chunks })
}

fn grid(extent: &[u64], chunk: &[u64]) -> Vec<u64> {
    extent.iter().zip(chunk).map(|(e, c)| e.div_ceil(*c)).collect()
}

impl Builder<'_, '_> {
    /// Add the chunk at grid position `at`; one outside the extent is left from a time the dataset was larger.
    fn add(&mut self, at: &[u64], address: u64, size: u64, mask: u32) {
        if address == UNDEF {
            return;
        }
        let mut number = 0u64;
        for ((&g, &e), &c) in at.iter().zip(self.extent).zip(self.chunk) {
            let n = e.div_ceil(c);
            if g >= n {
                return;
            }
            number = number.wrapping_mul(n).wrapping_add(g);
        }
        self.out.push(ChunkAt { number, address, size, mask });
    }

    fn btree1(&mut self, address: u64, parent_level: Option<u8>) -> Result<()> {
        let o = self.h.sup.offset_size;
        let rank = self.chunk.len();
        let head = self.h.read(address, 8 + 2 * o)?;
        if &head[..4] != b"TREE" || head[4] != 1 {
            return damaged(format!(
                "{}: no chunk index at byte {address} for variable {}; the file is damaged",
                self.h.name(),
                self.what
            ));
        }
        let level = head[5];
        if parent_level.is_some_and(|p| p != level + 1) {
            return damaged(format!("{}: the chunk index of variable {} is damaged", self.h.name(), self.what));
        }
        let n = u16::from_le_bytes([head[6], head[7]]) as usize;
        let key = 8 + 8 * (rank + 1);
        let raw = self.h.read(address + 8 + 2 * o as u64, n * (key + o))?;
        let mut at = vec![0u64; rank];
        for entry in raw.chunks_exact(key + o) {
            let mut c = Cur::new(entry, "a chunk index");
            let size = c.u32()? as u64;
            let mask = c.u32()?;
            for (a, &extent) in at.iter_mut().zip(self.chunk) {
                let offset = c.uint(8)?;
                if offset % extent != 0 {
                    return damaged(format!(
                        "{}: a chunk of variable {} starts off the chunk grid; the file is damaged",
                        self.h.name(),
                        self.what
                    ));
                }
                *a = offset / extent;
            }
            c.skip(8)?;
            let child = c.address(o)?;
            if level == 0 {
                self.add(&at, child, size, mask);
            } else {
                self.btree1(child, Some(level))?;
            }
        }
        Ok(())
    }

    /// Grid counts over the maximum extents, which number the chunks of an array index.
    fn max_grid(&self) -> Vec<u64> {
        let max: Vec<u64> =
            self.max_extent.iter().zip(self.extent).map(|(&m, &e)| if m == UNDEF { e } else { m }).collect();
        grid(&max, self.chunk)
    }

    fn implicit(&mut self, address: u64) -> Result<()> {
        let counts = self.max_grid();
        let have = grid(self.extent, self.chunk);
        let total: u64 = super::hdf5::product(&have).unwrap_or(u64::MAX);
        if total.saturating_mul(self.chunk_bytes) > self.h.storage.len() {
            return damaged(format!("{} is cut off: variable {} is not all there", self.h.name(), self.what));
        }
        let mut at = vec![0u64; have.len()];
        for _ in 0..total {
            let index = at.iter().zip(&counts).fold(0u64, |n, (g, c)| n * c + g);
            self.add(&at.clone(), address + index * self.chunk_bytes, self.chunk_bytes, 0);
            step(&mut at, &have);
        }
        Ok(())
    }

    /// Elements of an array index: an address, and for filtered chunks a size and a filter mask.
    fn element(&self, raw: &[u8]) -> Result<(u64, u64, u32)> {
        let o = self.h.sup.offset_size;
        let mut c = Cur::new(raw, "a chunk entry");
        let address = c.address(o)?;
        if !self.filtered {
            return Ok((address, self.chunk_bytes, 0));
        }
        let size = c.uint(raw.len().saturating_sub(o + 4))?;
        Ok((address, size, c.u32()?))
    }

    fn array_element(&self, entry: usize) -> Result<()> {
        let o = self.h.sup.offset_size;
        let good = if self.filtered { entry > o + 4 && entry <= o + 12 } else { entry == o };
        if good {
            return Ok(());
        }
        damaged(format!("{}: the chunk index of variable {} has entries of {entry} bytes", self.h.name(), self.what))
    }

    fn fixed_array(&mut self, address: u64) -> Result<()> {
        let (o, l) = (self.h.sup.offset_size, self.h.sup.length_size);
        let head = self.h.checked(address, 8 + l + o + 4, b"FAHD")?;
        let mut c = Cur::new(&head[6..], "a fixed array");
        let entry = c.u8()? as usize;
        let page_bits = c.u8()? as u32;
        let total = c.uint(l)?;
        let block = c.address(o)?;
        self.array_element(entry)?;
        let counts = self.max_grid();
        if super::hdf5::product(&counts) != Some(total) || page_bits > 40 {
            return damaged(format!("{}: the chunk index of variable {} is damaged", self.h.name(), self.what));
        }
        if block == UNDEF {
            return Ok(());
        }
        if total.saturating_mul(entry as u64) > self.h.storage.len() {
            return damaged(format!("{}: the chunk index of variable {} is cut off", self.h.name(), self.what));
        }
        let page = 1u64 << page_bits;
        let before = 6 + o;
        let mut at = vec![0u64; counts.len()];
        if total <= page {
            let raw = self.h.checked(block, before + total as usize * entry + 4, b"FADB")?;
            for e in raw[before..raw.len() - 4].chunks_exact(entry) {
                let (address, size, mask) = self.element(e)?;
                self.add(&at.clone(), address, size, mask);
                step(&mut at, &counts);
            }
            return Ok(());
        }
        let pages = total.div_ceil(page);
        let bitmap = pages.div_ceil(8) as usize;
        let raw = self.h.checked(block, before + bitmap + 4, b"FADB")?;
        let bits = raw[before..before + bitmap].to_vec();
        let mut from = block + (before + bitmap + 4) as u64;
        for p in 0..pages {
            let n = page.min(total - p * page);
            let len = n as usize * entry + 4;
            if bits[(p / 8) as usize] & (0x80 >> (p % 8)) != 0 {
                let raw = self.page(from, len)?;
                for e in raw[..len - 4].chunks_exact(entry) {
                    let (address, size, mask) = self.element(e)?;
                    self.add(&at.clone(), address, size, mask);
                    step(&mut at, &counts);
                }
            } else {
                for _ in 0..n {
                    step(&mut at, &counts);
                }
            }
            from += page * entry as u64 + 4;
        }
        Ok(())
    }

    /// A page of an array index: entries, then a checksum.
    fn page(&self, address: u64, len: usize) -> Result<Vec<u8>> {
        let raw = self.h.read(address, len)?;
        let stored = u32::from_le_bytes(raw[len - 4..].try_into().unwrap());
        if crate::hdf_checksum::jenkins_lookup3(&raw[..len - 4]) != stored {
            return damaged(format!(
                "{}: the chunk index of variable {} fails its checksum; the file is damaged",
                self.h.name(),
                self.what
            ));
        }
        Ok(raw)
    }

    fn extensible_array(&mut self, address: u64) -> Result<()> {
        let (o, l) = (self.h.sup.offset_size, self.h.sup.length_size);
        let head = self.h.checked(address, 12 + 6 * l + o + 4, b"EAHD")?;
        let mut c = Cur::new(&head[6..], "an extensible array");
        let entry = c.u8()? as usize;
        let max_bits = c.u8()? as u32;
        let in_index = c.u8()? as u64;
        let min_block = c.u8()? as u64;
        let min_pointers = c.u8()? as u64;
        let page_bits = c.u8()? as u32;
        c.skip(4 * l)?;
        let used = c.uint(l)?;
        c.skip(l)?;
        let index_block = c.address(o)?;
        self.array_element(entry)?;
        if min_block == 0
            || !min_block.is_power_of_two()
            || !min_pointers.is_power_of_two()
            || min_pointers < 2
            || max_bits > 64
            || page_bits > 40
            || used.saturating_mul(entry as u64) > self.h.storage.len().saturating_mul(1024)
        {
            return damaged(format!("{}: the chunk index of variable {} is damaged", self.h.name(), self.what));
        }
        if index_block == UNDEF {
            return Ok(());
        }
        // The array counts chunks with the unlimited dimension moved to the front.
        let unlimited = self.max_extent.iter().position(|&m| m == UNDEF).unwrap_or(0);
        let rank = self.chunk.len();
        let mut axes = vec![unlimited];
        axes.extend((0..rank).filter(|&a| a != unlimited));
        let max = self.max_grid();
        let counts: Vec<u64> = axes.iter().map(|&a| if a == unlimited { u64::MAX } else { max[a] }).collect();
        let mut below = vec![1u64; rank];
        for i in (0..rank.saturating_sub(1)).rev() {
            below[i] = below[i + 1].saturating_mul(counts[i + 1].max(1));
        }
        let place = |mut index: u64| -> Vec<u64> {
            let mut at = vec![0u64; rank];
            for (i, &a) in axes.iter().enumerate() {
                at[a] = index / below[i];
                index %= below[i];
            }
            at
        };
        let first = 2 * min_pointers.trailing_zeros() as u64;
        let supers = 1 + (max_bits as u64).saturating_sub(min_block.trailing_zeros() as u64);
        let direct = 2 * (min_pointers - 1);
        let more = supers.saturating_sub(first);
        let before = 6 + o;
        let len = before + in_index as usize * entry + (direct + more) as usize * o + 4;
        let raw = self.h.checked(index_block, len, b"EAIB")?;
        let mut c = Cur::new(&raw[before..raw.len() - 4], "an extensible array");
        for i in 0..in_index {
            let e = c.take(entry)?.to_vec();
            if i < used {
                let (address, size, mask) = self.element(&e)?;
                self.add(&place(i), address, size, mask);
            }
        }
        let offset_width = (max_bits as usize).div_ceil(8);
        let page = 1u64 << page_bits;
        let mut start = in_index;
        let mut blocks: Vec<(u64, u64, u64, Option<Vec<u8>>)> = Vec::new();
        let mut pointers = Vec::new();
        for _ in 0..direct {
            pointers.push(c.address(o)?);
        }
        let mut pointers = pointers.into_iter();
        for s in 0..supers {
            let count = 1u64 << (s / 2);
            let size = (1u64 << s.div_ceil(2)).saturating_mul(min_block);
            if s < first {
                for _ in 0..count {
                    let Some(address) = pointers.next() else { break };
                    blocks.push((address, start, size, None));
                    start += size;
                }
                continue;
            }
            let address = c.address(o)?;
            if address == UNDEF || start >= used {
                start = start.saturating_add(count.saturating_mul(size));
                continue;
            }
            let pages = if size > page { size / page } else { 0 };
            let bitmap = pages.div_ceil(8) as usize;
            let len = before + offset_width + count as usize * (bitmap + o) + 4;
            let raw = self.h.checked(address, len, b"EASB")?;
            let bits = &raw[before + offset_width..before + offset_width + count as usize * bitmap];
            let mut p = Cur::new(&raw[before + offset_width + count as usize * bitmap..], "an extensible array");
            for k in 0..count as usize {
                let own = (pages > 0).then(|| bits[k * bitmap..(k + 1) * bitmap].to_vec());
                blocks.push((p.address(o)?, start, size, own));
                start += size;
            }
        }
        for (address, start, size, bits) in blocks {
            if address == UNDEF || start >= used {
                continue;
            }
            let before = before + offset_width;
            if size <= page {
                let raw = self.h.checked(address, before + size as usize * entry + 4, b"EADB")?;
                for (i, e) in raw[before..raw.len() - 4].chunks_exact(entry).enumerate() {
                    if start + i as u64 >= used {
                        break;
                    }
                    let (address, bytes, mask) = self.element(e)?;
                    self.add(&place(start + i as u64), address, bytes, mask);
                }
                continue;
            }
            self.h.checked(address, before + 4, b"EADB")?;
            let mut from = address + before as u64 + 4;
            let len = page as usize * entry + 4;
            for p in 0..size / page {
                let there = bits.as_ref().is_none_or(|b| b[(p / 8) as usize] & (0x80 >> (p % 8)) != 0);
                let base = start + p * page;
                if there && base < used {
                    let raw = self.page(from, len)?;
                    for (i, e) in raw[..len - 4].chunks_exact(entry).enumerate() {
                        if base + i as u64 >= used {
                            break;
                        }
                        let (address, bytes, mask) = self.element(e)?;
                        self.add(&place(base + i as u64), address, bytes, mask);
                    }
                }
                from += len as u64;
            }
        }
        Ok(())
    }

    fn btree2(&mut self, address: u64) -> Result<()> {
        let o = self.h.sup.offset_size;
        let rank = self.chunk.len();
        let kind = if self.filtered { 11 } else { 10 };
        for record in btree2_records(self.h, address, kind)? {
            let mut c = Cur::new(&record, "a chunk record");
            let address = c.address(o)?;
            let (size, mask) = if self.filtered {
                let width = record.len().saturating_sub(o + 4 + 8 * rank);
                (c.uint(width)?, c.u32()?)
            } else {
                (self.chunk_bytes, 0)
            };
            let mut at = vec![0u64; rank];
            for a in at.iter_mut() {
                *a = c.uint(8)?;
            }
            self.add(&at, address, size, mask);
        }
        Ok(())
    }
}

/// Advance a row-major position.
fn step(at: &mut [u64], counts: &[u64]) {
    for axis in (0..at.len()).rev() {
        at[axis] += 1;
        if at[axis] < counts[axis] {
            return;
        }
        at[axis] = 0;
    }
}

// --------------------------------------------------------- version 2 B-trees

fn width_of(n: u64) -> usize {
    (64 - n.max(1).leading_zeros() as usize).div_ceil(8)
}

/// Every record of a version 2 B-tree, in order.
pub(crate) fn btree2_records(h: &H5<'_>, address: u64, kind: u8) -> Result<Vec<Vec<u8>>> {
    let (o, l) = (h.sup.offset_size, h.sup.length_size);
    let head = h.checked(address, 16 + o + 2 + l + 4, b"BTHD")?;
    let bad = || format!("{}: the index at byte {address} is damaged", h.name());
    let mut c = Cur::new(&head[4..], "a B-tree");
    let version = c.u8()?;
    let found = c.u8()?;
    let node = c.u32()? as usize;
    let record = c.u16()? as usize;
    let depth = c.u16()? as usize;
    c.skip(2)?;
    let root = c.address(o)?;
    let in_root = c.u16()? as usize;
    let total = c.uint(l)?;
    if version != 0 || found != kind || record == 0 || node < 10 + record || depth > 32 {
        return damaged(bad());
    }
    if total.saturating_mul(record as u64) > h.storage.len() {
        return damaged(bad());
    }
    let mut out = Vec::new();
    if root == UNDEF || total == 0 {
        return Ok(out);
    }
    // Records a node can hold and records below it, by height: these set the widths of the child pointers.
    let leaf = (node - 10) / record;
    let count_width = width_of(leaf as u64);
    let mut below = vec![leaf as u64];
    let mut total_width = vec![0usize];
    for d in 1..=depth {
        let pointer = o + count_width + total_width[d - 1];
        let most = (node - 10 - pointer) / (record + pointer);
        below.push((most as u64 + 1).saturating_mul(below[d - 1]).saturating_add(most as u64));
        total_width.push(width_of(below[d]));
    }
    struct Walk<'a, 'b> {
        h: &'a H5<'b>,
        kind: u8,
        record: usize,
        count_width: usize,
        total_width: Vec<usize>,
        node: usize,
    }
    fn walk(w: &Walk<'_, '_>, address: u64, n: usize, depth: usize, out: &mut Vec<Vec<u8>>) -> Result<()> {
        let o = w.h.sup.offset_size;
        let pointer = if depth > 0 { o + w.count_width + w.total_width[depth - 1] } else { 0 };
        let len = 6 + n * w.record + if depth > 0 { (n + 1) * pointer } else { 0 } + 4;
        if len > w.node {
            return damaged(format!("{}: an index node at byte {address} overflows", w.h.name()));
        }
        let raw = w.h.checked(address, len, if depth > 0 { b"BTIN" } else { b"BTLF" })?;
        if raw[5] != w.kind {
            return damaged(format!("{}: an index node at byte {address} is of another kind", w.h.name()));
        }
        let records = &raw[6..6 + n * w.record];
        if depth == 0 {
            out.extend(records.chunks_exact(w.record).map(|r| r.to_vec()));
            return Ok(());
        }
        let mut c = Cur::new(&raw[6 + n * w.record..], "a B-tree");
        for i in 0..=n {
            let child = c.address(o)?;
            let count = c.uint(w.count_width)? as usize;
            c.skip(w.total_width[depth - 1])?;
            walk(w, child, count, depth - 1, out)?;
            if i < n {
                out.push(records[i * w.record..(i + 1) * w.record].to_vec());
            }
        }
        Ok(())
    }
    let w = Walk { h, kind, record, count_width, total_width, node };
    walk(&w, root, in_root, depth, &mut out)?;
    if out.len() as u64 != total {
        return damaged(format!("{}: the index at byte {address} holds {} of {total} records", h.name(), out.len()));
    }
    Ok(out)
}

// ------------------------------------------------------------- fractal heaps

pub(crate) struct FractalHeap {
    offset_width: usize,
    length_width: usize,
    width: u64,
    start: u64,
    max_direct: u64,
    root: u64,
    root_rows: u64,
    huge: u64,
    id_len: usize,
}

impl FractalHeap {
    pub fn open(h: &H5<'_>, address: u64) -> Result<FractalHeap> {
        let (o, l) = (h.sup.offset_size, h.sup.length_size);
        let len = 5 + 2 + 2 + 1 + 4 + l + o + l + o + 8 * l + 2 + 2 * l + 2 + 2 + o + 2;
        let raw = h.read(address, len)?;
        if &raw[..4] != b"FRHP" {
            return damaged(format!("{}: no heap at byte {address}; the file is damaged", h.name()));
        }
        let mut c = Cur::new(&raw[5..], "a fractal heap");
        let id_len = c.u16()? as usize;
        let filters = c.u16()?;
        c.skip(1)?;
        let max_managed = c.u32()? as u64;
        c.skip(l)?;
        let huge = c.address(o)?;
        c.skip(l + o + 8 * l)?;
        let width = c.u16()? as u64;
        let start = c.uint(l)?;
        let max_direct = c.uint(l)?;
        let bits = c.u16()? as usize;
        c.skip(2)?;
        let root = c.address(o)?;
        let root_rows = c.u16()? as u64;
        if filters != 0 {
            return unsupported(format!("{}: a compressed attribute heap is not decoded by this reader", h.name()));
        }
        h.checked(address, len + 4, b"FRHP")?;
        if width == 0 || !start.is_power_of_two() || !max_direct.is_power_of_two() || max_direct < start || bits > 64 {
            return damaged(format!("{}: the heap at byte {address} is damaged", h.name()));
        }
        Ok(FractalHeap {
            offset_width: bits.div_ceil(8),
            length_width: width_of(max_direct.min(max_managed)),
            width,
            start,
            max_direct,
            root,
            root_rows,
            huge,
            id_len,
        })
    }

    fn row_size(&self, row: u64) -> u64 {
        if row == 0 { self.start } else { self.start.checked_shl(row as u32 - 1).unwrap_or(u64::MAX) }
    }

    pub fn object(&self, h: &H5<'_>, id: &[u8]) -> Result<Vec<u8>> {
        let id = &id[..id.len().min(self.id_len)];
        let mut c = Cur::new(id, "a heap id");
        let head = c.u8()?;
        match (head >> 4) & 3 {
            0 => {
                let offset = c.uint(self.offset_width)?;
                let len = c.uint(self.length_width)?;
                if len > h.storage.len() {
                    return damaged(format!("{}: a heap object of {len} bytes", h.name()));
                }
                let (block, from) = self.block(h, offset)?;
                h.read(block + (offset - from), len as usize)
            }
            1 => {
                let l = h.sup.length_size;
                let o = h.sup.offset_size;
                if self.id_len > 2 * l.max(o) {
                    let address = c.address(o)?;
                    let len = c.uint(l)?;
                    return h.read(address, len as usize);
                }
                let key = c.uint((self.id_len - 1).min(l))?;
                for record in btree2_records(h, self.huge, 1)? {
                    let mut r = Cur::new(&record, "a heap record");
                    let address = r.address(o)?;
                    let len = r.uint(l)?;
                    if r.uint(l)? == key {
                        if len > h.storage.len() {
                            break;
                        }
                        return h.read(address, len as usize);
                    }
                }
                damaged(format!("{}: a large attribute is not where its heap says", h.name()))
            }
            2 => {
                let mut len = (head & 15) as usize + 1;
                if self.id_len > 17 {
                    len = (((head & 15) as usize) << 8 | c.u8()? as usize) + 1;
                }
                Ok(c.take(len)?.to_vec())
            }
            _ => damaged(format!("{}: a heap id of an unknown kind", h.name())),
        }
    }

    /// The direct block that holds heap offset `offset`, and the heap offset it starts at.
    fn block(&self, h: &H5<'_>, offset: u64) -> Result<(u64, u64)> {
        let o = h.sup.offset_size;
        if self.root_rows == 0 {
            return Ok((self.root, 0));
        }
        let direct_rows = (self.max_direct.trailing_zeros() - self.start.trailing_zeros()) as u64 + 2;
        let mut address = self.root;
        let mut rows = self.root_rows;
        let mut from = 0u64;
        for _ in 0..64 {
            let entries = rows * self.width;
            let len = 5 + o + self.offset_width + entries as usize * o + 4;
            let raw = h.checked(address, len, b"FHIB")?;
            let table = &raw[5 + o + self.offset_width..];
            let mut row = 0u64;
            let mut row_from = from;
            loop {
                if row >= rows {
                    return damaged(format!("{}: a heap offset past its heap", h.name()));
                }
                let size = self.row_size(row);
                let end = row_from.saturating_add(size.saturating_mul(self.width));
                if offset < end {
                    let column = (offset - row_from) / size;
                    let entry = ((row * self.width + column) as usize) * o;
                    let child = Cur::new(&table[entry..], "a fractal heap").address(o)?;
                    let child_from = row_from + column * size;
                    if child == UNDEF {
                        return damaged(format!("{}: a heap block that was never written", h.name()));
                    }
                    if row < direct_rows {
                        return Ok((child, child_from));
                    }
                    address = child;
                    from = child_from;
                    // An indirect block of this size has the rows whose sizes add up to it.
                    rows = (size.trailing_zeros() - (self.start * self.width).trailing_zeros()) as u64 + 1;
                    break;
                }
                row_from = end;
                row += 1;
            }
        }
        damaged(format!("{}: a heap that never ends", h.name()))
    }
}
