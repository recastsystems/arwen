//! NetCDF-4: the HDF5 structure of a file, read into the netCDF data model.
//!
//! Superblock versions 0 to 3, object headers of version 1 and 2 with their continuation blocks, links and
//! attributes both in the header and in fractal heaps, symbol-table groups, global heaps, every chunk index HDF5
//! writes (`hdf5_index`). Netcdf-C's conventions on top: dimension scales, `_Netcdf4Dimid`, `_Netcdf4Coordinates`,
//! `DIMENSION_LIST`, `_nc4_non_coord_` names, phony dimensions, lengths of unlimited dimensions.

use super::model::{Attr, AttrValue, Dim, Group, NcFile, Place, StoredType, Var};
use super::storage::Storage;
use super::{damaged, unsupported, Result};
use crate::hdf_checksum::jenkins_lookup3;
use crate::types::NcType;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

pub(crate) const UNDEF: u64 = u64::MAX;
/// The registered number of the zstd filter.
pub(crate) const ZSTD: u16 = 32015;
const SIGNATURE: &[u8; 8] = b"\x89HDF\r\n\x1a\n";

/// Attributes netCDF-C keeps for itself: they describe the mapping, they are not the file's own.
const RESERVED: [&str; 8] = [
    "CLASS",
    "NAME",
    "REFERENCE_LIST",
    "DIMENSION_LIST",
    "_Netcdf4Dimid",
    "_Netcdf4Coordinates",
    "_nc3_strict",
    "_NCProperties",
];

#[derive(Clone, Copy, Debug)]
pub(crate) struct Super {
    pub base: u64,
    pub offset_size: usize,
    pub length_size: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct Filter {
    pub id: u16,
    pub name: String,
    pub values: Vec<u32>,
}

#[derive(Clone, Debug)]
pub(crate) enum ChunkIndexKind {
    BTree1,
    Single { size: Option<u64>, mask: u32 },
    Implicit,
    FixedArray,
    ExtensibleArray,
    BTree2,
}

#[derive(Clone, Debug)]
pub(crate) enum Layout {
    /// Values inside the object header.
    Compact(Vec<u8>),
    Contiguous { address: u64, size: u64 },
    Chunked { address: u64, chunk: Vec<u64>, index: ChunkIndexKind },
}

#[derive(Debug)]
pub(crate) struct H5Layout {
    pub layout: Layout,
    pub filters: Vec<Filter>,
    /// The extents the dataset has on disk; an unlimited dimension may be longer than this variable is.
    pub extent: Vec<u64>,
    pub max_extent: Vec<u64>,
    pub fill: Option<Vec<u8>>,
    pub element: usize,
    pub chunks: OnceLock<std::result::Result<super::hdf5_index::ChunkMap, String>>,
}

pub(crate) struct Cur<'a> {
    pub b: &'a [u8],
    pub at: usize,
    pub what: &'a str,
}

impl<'a> Cur<'a> {
    pub fn new(b: &'a [u8], what: &'a str) -> Self {
        Cur { b, at: 0, what }
    }
    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.at + n > self.b.len() {
            return damaged(format!("{}: {} bytes where at least {} are needed", self.what, self.b.len(), self.at + n));
        }
        let out = &self.b[self.at..self.at + n];
        self.at += n;
        Ok(out)
    }
    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    pub fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    /// A little-endian unsigned number of `n` bytes; all ones means "undefined" at address width.
    pub fn uint(&mut self, n: usize) -> Result<u64> {
        let raw = self.take(n)?;
        let mut v = 0u64;
        for (i, b) in raw.iter().enumerate().take(8) {
            v |= (*b as u64) << (8 * i);
        }
        Ok(v)
    }
    pub fn address(&mut self, n: usize) -> Result<u64> {
        let v = self.uint(n)?;
        Ok(if n < 8 && v == (1u64 << (8 * n)) - 1 { UNDEF } else { v })
    }
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.take(n).map(|_| ())
    }
    pub fn left(&self) -> usize {
        self.b.len() - self.at
    }
    pub fn align8(&mut self) {
        self.at = ((self.at + 7) & !7).min(self.b.len());
    }
}

pub(crate) fn find_signature(storage: &Storage) -> Result<Option<u64>> {
    let mut at = 0u64;
    loop {
        if at + 8 > storage.len() {
            return Ok(None);
        }
        if storage.meta(at, 8)? == SIGNATURE {
            return Ok(Some(at));
        }
        at = if at == 0 { 512 } else { at * 2 };
    }
}

/// What the parser carries: the file's bytes at HDF5 addresses.
pub(crate) struct H5<'a> {
    pub storage: &'a Storage,
    pub sup: Super,
}

pub(crate) struct Message {
    pub kind: u16,
    pub flags: u8,
    pub order: Option<u16>,
    pub data: Vec<u8>,
}

impl H5<'_> {
    pub fn name(&self) -> &str {
        self.storage.name()
    }

    pub fn read(&self, address: u64, len: usize) -> Result<Vec<u8>> {
        match address.checked_add(self.sup.base) {
            Some(at) if address != UNDEF => self.storage.meta(at, len),
            _ => damaged(format!("{}: an undefined address is used", self.name())),
        }
    }

    /// `len` bytes that begin with `magic` and end with their checksum.
    pub fn checked(&self, address: u64, len: usize, magic: &[u8; 4]) -> Result<Vec<u8>> {
        let block = self.read(address, len)?;
        self.verify(&block, address, magic)?;
        Ok(block)
    }

    pub fn verify(&self, block: &[u8], address: u64, magic: &[u8; 4]) -> Result<()> {
        let shown = String::from_utf8_lossy(magic).into_owned();
        if block.len() < 8 || &block[..4] != magic {
            return damaged(format!("{}: no {shown} block at byte {address}; the file is damaged", self.name()));
        }
        let end = block.len() - 4;
        let stored = u32::from_le_bytes(block[end..].try_into().unwrap());
        if jenkins_lookup3(&block[..end]) != stored {
            return damaged(format!(
                "{}: the {shown} block at byte {address} fails its checksum; the file is damaged",
                self.name()
            ));
        }
        Ok(())
    }

    pub fn messages(&self, address: u64) -> Result<Vec<Message>> {
        let head = self.read(address, 4)?;
        if &head == b"OHDR" { self.messages_v2(address) } else { self.messages_v1(address) }
    }

    fn messages_v1(&self, address: u64) -> Result<Vec<Message>> {
        let head = self.read(address, 16)?;
        if head[0] != 1 {
            return damaged(format!("{}: no object header at byte {address}; the file is damaged", self.name()));
        }
        let total = u16::from_le_bytes([head[2], head[3]]) as usize;
        let size = u32::from_le_bytes(head[8..12].try_into().unwrap()) as u64;
        let mut blocks = vec![(address + 16, size)];
        let mut out = Vec::new();
        let mut next = 0usize;
        let mut seen = 0usize;
        while next < blocks.len() && seen < total {
            let (at, len) = blocks[next];
            next += 1;
            if blocks.len() > 65536 {
                return damaged(format!("{}: an object header at byte {address} never ends", self.name()));
            }
            let raw = self.read(at, self.fits(len)?)?;
            let mut c = Cur::new(&raw, "an object header");
            while seen < total && c.left() >= 8 {
                let kind = c.u16()?;
                let size = c.u16()? as usize;
                let flags = c.u8()?;
                c.skip(3)?;
                let data = c.take(size)?.to_vec();
                seen += 1;
                self.keep(Message { kind, flags, order: None, data }, &mut out, &mut blocks)?;
            }
        }
        Ok(out)
    }

    fn fits(&self, len: u64) -> Result<usize> {
        if len > self.storage.len() {
            return damaged(format!("{}: a block of {len} bytes in a file of {}", self.name(), self.storage.len()));
        }
        Ok(len as usize)
    }

    fn keep(&self, m: Message, out: &mut Vec<Message>, blocks: &mut Vec<(u64, u64)>) -> Result<()> {
        if m.kind == 0x10 {
            let mut c = Cur::new(&m.data, "a header continuation");
            let at = c.address(self.sup.offset_size)?;
            let len = c.uint(self.sup.length_size)?;
            blocks.push((at, len));
        } else if m.kind != 0 {
            out.push(m);
        }
        Ok(())
    }

    fn messages_v2(&self, address: u64) -> Result<Vec<Message>> {
        let head = self.read(address, 6)?;
        if head[4] != 2 {
            return damaged(format!("{}: object header version {} at byte {address}", self.name(), head[4]));
        }
        let flags = head[5];
        let mut before = 6usize;
        if flags & 0x20 != 0 {
            before += 16;
        }
        if flags & 0x10 != 0 {
            before += 4;
        }
        let width = 1usize << (flags & 3);
        let size = {
            let raw = self.read(address + before as u64, width)?;
            Cur::new(&raw, "an object header").uint(width)?
        };
        before += width;
        let ordered = flags & 4 != 0;
        let mut blocks = vec![(address, before as u64 + self.fits(size)? as u64 + 4)];
        let mut out = Vec::new();
        let mut next = 0usize;
        while next < blocks.len() {
            let (at, len) = blocks[next];
            if blocks.len() > 65536 {
                return damaged(format!("{}: an object header at byte {address} never ends", self.name()));
            }
            let raw = self.checked(at, self.fits(len)?, if next == 0 { b"OHDR" } else { b"OCHK" })?;
            let from = if next == 0 { before } else { 4 };
            next += 1;
            let mut c = Cur::new(&raw[from..raw.len() - 4], "an object header");
            let fixed = 4 + if ordered { 2 } else { 0 };
            while c.left() >= fixed {
                let kind = c.u8()? as u16;
                let size = c.u16()? as usize;
                let flags = c.u8()?;
                let order = if ordered { Some(c.u16()?) } else { None };
                if c.left() < size {
                    return damaged(format!("{}: a message runs past its object header", self.name()));
                }
                let data = c.take(size)?.to_vec();
                self.keep(Message { kind, flags, order, data }, &mut out, &mut blocks)?;
            }
        }
        Ok(out)
    }

    /// The bytes of a message that may be stored elsewhere (a named datatype).
    fn resolve(&self, kind: u16, flags: u8, data: &[u8]) -> Result<Vec<u8>> {
        if flags & 2 == 0 {
            return Ok(data.to_vec());
        }
        let address = self.shared_address(&mut Cur::new(data, "a shared message"))?;
        for m in self.messages(address)? {
            if m.kind == kind && m.flags & 2 == 0 {
                return Ok(m.data);
            }
        }
        damaged(format!("{}: a shared message at byte {address} is not there", self.name()))
    }

    fn shared_address(&self, c: &mut Cur<'_>) -> Result<u64> {
        let version = c.u8()?;
        let kind = c.u8()?;
        match (version, kind) {
            (1, _) => {
                c.skip(6)?;
                c.address(self.sup.offset_size)
            }
            (2, _) | (3, 2) => c.address(self.sup.offset_size),
            _ => unsupported(format!(
                "{}: it keeps header messages in a shared-message heap, which this reader does not decode",
                self.name()
            )),
        }
    }

    /// One object of a global heap.
    pub fn global(&self, address: u64, index: u32, heaps: &mut Heaps) -> Result<Vec<u8>> {
        if !heaps.0.contains_key(&address) {
            let head = self.read(address, 8 + self.sup.length_size)?;
            if &head[..4] != b"GCOL" {
                return damaged(format!("{}: no global heap at byte {address}; the file is damaged", self.name()));
            }
            let size = Cur::new(&head[8..], "a global heap").uint(self.sup.length_size)?;
            let raw = self.read(address, self.fits(size)?)?;
            let mut c = Cur::new(&raw, "a global heap");
            c.skip(8 + self.sup.length_size)?;
            let mut objects = HashMap::new();
            while c.left() >= 8 + self.sup.length_size {
                let id = c.u16()?;
                c.skip(6)?;
                let len = c.uint(self.sup.length_size)? as usize;
                if id == 0 {
                    break;
                }
                if len > c.left() {
                    return damaged(format!("{}: a global heap object runs past its heap", self.name()));
                }
                objects.insert(id as u32, (c.at, len));
                c.skip(len)?;
                c.align8();
            }
            heaps.0.insert(address, (raw, objects));
        }
        let (raw, objects) = &heaps.0[&address];
        match objects.get(&index) {
            Some(&(at, len)) => Ok(raw[at..at + len].to_vec()),
            None => damaged(format!("{}: object {index} is not in the global heap at byte {address}", self.name())),
        }
    }
}

/// Bytes of one collection and where each of its objects lies.
type Collection = (Vec<u8>, HashMap<u32, (usize, usize)>);

#[derive(Default)]
pub(crate) struct Heaps(HashMap<u64, Collection>);

// ---------------------------------------------------------------- datatypes

#[derive(Clone, Debug)]
pub(crate) enum H5Type {
    Number { ty: NcType, big: bool },
    FixedText(u32),
    VlenText,
    /// A list of variable length; references inside are kept apart, they carry the dimensions.
    Vlen(Box<H5Type>),
    Reference,
    Other(&'static str, u32),
}

impl H5Type {
    pub fn size(&self, offset_size: usize) -> usize {
        match self {
            H5Type::Number { ty, .. } => ty.size(),
            H5Type::FixedText(n) => *n as usize,
            H5Type::VlenText | H5Type::Vlen(_) => 8 + offset_size,
            H5Type::Reference => offset_size,
            H5Type::Other(_, n) => *n as usize,
        }
    }
}

fn number(size: u32, signed: bool) -> Option<NcType> {
    Some(match (size, signed) {
        (1, true) => NcType::Byte,
        (2, true) => NcType::Short,
        (4, true) => NcType::Int,
        (8, true) => NcType::Int64,
        (1, false) => NcType::UByte,
        (2, false) => NcType::UShort,
        (4, false) => NcType::UInt,
        (8, false) => NcType::UInt64,
        _ => return None,
    })
}

pub(crate) fn parse_type(data: &[u8]) -> Result<H5Type> {
    let mut c = Cur::new(data, "a datatype");
    let head = c.u8()?;
    let bits = c.take(3)?;
    let size = c.u32()?;
    let class = head & 15;
    Ok(match class {
        0 => {
            let offset = c.u16()?;
            let precision = c.u16()?;
            match number(size, bits[0] & 8 != 0) {
                Some(ty) if offset == 0 && precision as u32 == size * 8 => H5Type::Number { ty, big: bits[0] & 1 != 0 },
                _ => H5Type::Other("an integer of an unusual width", size),
            }
        }
        1 => {
            let _offset = c.u16()?;
            let _precision = c.u16()?;
            let shape = [c.u8()?, c.u8()?, c.u8()?, c.u8()?];
            let bias = c.u32()?;
            let order = (bits[0] & 1) | ((bits[0] >> 5) & 2);
            match (size, shape, bias) {
                (4, [23, 8, 0, 23], 127) if order < 2 => H5Type::Number { ty: NcType::Float, big: order == 1 },
                (8, [52, 11, 0, 52], 1023) if order < 2 => H5Type::Number { ty: NcType::Double, big: order == 1 },
                _ => H5Type::Other("a floating-point number that is not IEEE single or double", size),
            }
        }
        3 if size == 1 => H5Type::Number { ty: NcType::Char, big: false },
        3 => H5Type::FixedText(size),
        4 => H5Type::Other("a bit field", size),
        5 => H5Type::Other("opaque bytes", size),
        6 => H5Type::Other("a compound type", size),
        7 => {
            if bits[0] & 15 == 0 {
                H5Type::Reference
            } else {
                H5Type::Other("a region reference", size)
            }
        }
        8 => match parse_type(&data[8..])? {
            // An enumeration is stored as its base integer, and netCDF hands it over as that.
            H5Type::Number { ty, big } => H5Type::Number { ty, big },
            _ => H5Type::Other("an enumeration of an unusual base", size),
        },
        9 if bits[0] & 15 == 1 => H5Type::VlenText,
        9 => H5Type::Vlen(Box::new(parse_type(&data[8..])?)),
        10 => H5Type::Other("an array type", size),
        _ => H5Type::Other("an unknown type", size),
    })
}

// --------------------------------------------------------------- dataspaces

pub(crate) struct Space {
    pub dims: Vec<u64>,
    pub max: Vec<u64>,
    /// An attribute with a null dataspace has no value at all.
    pub null: bool,
}

pub(crate) fn parse_space(data: &[u8], length_size: usize) -> Result<Space> {
    let mut c = Cur::new(data, "a dataspace");
    let version = c.u8()?;
    let rank = c.u8()? as usize;
    let flags = c.u8()?;
    let null = match version {
        1 => {
            c.skip(5)?;
            false
        }
        2 => c.u8()? == 2,
        other => return damaged(format!("dataspace version {other}")),
    };
    let mut dims = Vec::with_capacity(rank);
    for _ in 0..rank {
        dims.push(c.uint(length_size)?);
    }
    let mut max = dims.clone();
    if flags & 1 != 0 {
        for m in max.iter_mut() {
            *m = c.address(length_size)?;
        }
    }
    Ok(Space { dims, max, null })
}

pub(crate) fn product(dims: &[u64]) -> Option<u64> {
    dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d))
}

// --------------------------------------------------------------- attributes

struct RawAttr {
    name: String,
    ty: H5Type,
    space: Space,
    data: Vec<u8>,
}

impl H5<'_> {
    fn parse_attr(&self, m: &[u8]) -> Result<RawAttr> {
        let mut c = Cur::new(m, "an attribute");
        let version = c.u8()?;
        let flags = c.u8()?;
        let name_len = c.u16()? as usize;
        let type_len = c.u16()? as usize;
        let space_len = c.u16()? as usize;
        if !(1..=3).contains(&version) {
            return damaged(format!("{}: attribute version {version}", self.name()));
        }
        if version == 3 {
            c.skip(1)?;
        }
        let raw = c.take(name_len)?;
        if version == 1 {
            c.align8();
        }
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        let name = String::from_utf8_lossy(&raw[..end]).into_owned();
        let type_raw = c.take(type_len)?;
        if version == 1 {
            c.align8();
        }
        let space_raw = c.take(space_len)?;
        if version == 1 {
            c.align8();
        }
        let shared = if version >= 2 { flags } else { 0 };
        let type_raw = self.resolve(3, if shared & 1 != 0 { 2 } else { 0 }, type_raw)?;
        let space_raw = self.resolve(1, if shared & 2 != 0 { 2 } else { 0 }, space_raw)?;
        let ty = parse_type(&type_raw)?;
        let space = parse_space(&space_raw, self.sup.length_size)?;
        let n = if space.null { Some(0) } else { product(&space.dims) };
        let bytes = n.and_then(|n| n.checked_mul(ty.size(self.sup.offset_size) as u64));
        let data = match bytes {
            Some(b) if b <= c.left() as u64 => c.take(b as usize)?.to_vec(),
            _ => return damaged(format!("{}: attribute {name} is not all there", self.name())),
        };
        Ok(RawAttr { name, ty, space, data })
    }

    fn attributes(&self, messages: &[Message]) -> Result<Vec<RawAttr>> {
        let mut found: Vec<(Option<u32>, RawAttr)> = Vec::new();
        for m in messages {
            match m.kind {
                0x0c => {
                    let data = self.resolve(0x0c, m.flags, &m.data)?;
                    found.push((m.order.map(|o| o as u32), self.parse_attr(&data)?));
                }
                0x15 => {
                    let mut c = Cur::new(&m.data, "attribute information");
                    c.skip(1)?;
                    let flags = c.u8()?;
                    if flags & 1 != 0 {
                        c.skip(2)?;
                    }
                    let heap = c.address(self.sup.offset_size)?;
                    let names = c.address(self.sup.offset_size)?;
                    if heap == UNDEF || names == UNDEF {
                        continue;
                    }
                    let heap = super::hdf5_index::FractalHeap::open(self, heap)?;
                    for record in super::hdf5_index::btree2_records(self, names, 8)? {
                        if record.len() < 13 {
                            return damaged(format!("{}: a short attribute record", self.name()));
                        }
                        let raw = heap.object(self, &record[..8])?;
                        let order = u32::from_le_bytes(record[9..13].try_into().unwrap());
                        let data = self.resolve(0x0c, record[8], &raw)?;
                        found.push((if flags & 1 != 0 { Some(order) } else { None }, self.parse_attr(&data)?));
                    }
                }
                _ => {}
            }
        }
        if found.iter().all(|(order, _)| order.is_some()) {
            found.sort_by_key(|(order, _)| *order);
        }
        Ok(found.into_iter().map(|(_, a)| a).collect())
    }

    fn attr_value(&self, a: &RawAttr, heaps: &mut Heaps) -> Result<AttrValue> {
        Ok(match &a.ty {
            H5Type::Number { ty: NcType::Char, .. } => AttrValue::Chars(a.data.clone()),
            H5Type::Number { ty, big } => {
                let mut raw = a.data.clone();
                super::slab::to_native(&mut raw, ty.size(), *big);
                AttrValue::Numbers(*ty, raw)
            }
            H5Type::FixedText(n) => {
                if a.space.dims.is_empty() || a.space.null {
                    AttrValue::Chars(a.data.clone())
                } else {
                    let cut = |s: &[u8]| s[..s.iter().position(|&b| b == 0).unwrap_or(s.len())].to_vec();
                    AttrValue::Strings(a.data.chunks_exact(*n as usize).map(cut).collect())
                }
            }
            H5Type::VlenText => {
                let mut out = Vec::new();
                for d in a.data.chunks_exact(8 + self.sup.offset_size) {
                    out.push(self.vlen(d, heaps)?);
                }
                AttrValue::Strings(out)
            }
            H5Type::Vlen(_) => AttrValue::Other("a list of variable length".into()),
            H5Type::Reference => AttrValue::Other("an object reference".into()),
            H5Type::Other(what, _) => AttrValue::Other((*what).into()),
        })
    }

    /// The bytes one variable-length descriptor points at; text ends at its first NUL.
    pub fn vlen(&self, descriptor: &[u8], heaps: &mut Heaps) -> Result<Vec<u8>> {
        let mut c = Cur::new(descriptor, "a variable-length value");
        let n = c.u32()? as usize;
        let heap = c.address(self.sup.offset_size)?;
        let index = c.u32()?;
        if n == 0 || heap == 0 || heap == UNDEF {
            return Ok(Vec::new());
        }
        let mut raw = self.global(heap, index, heaps)?;
        if raw.len() < n {
            return damaged(format!("{}: a text of {n} bytes has {} in its heap", self.name(), raw.len()));
        }
        raw.truncate(n);
        if let Some(end) = raw.iter().position(|&b| b == 0) {
            raw.truncate(end);
        }
        Ok(raw)
    }
}

// -------------------------------------------------------------------- links

struct Link {
    name: String,
    address: u64,
    order: Option<u64>,
}

impl H5<'_> {
    fn parse_link(&self, m: &[u8]) -> Result<Option<Link>> {
        let mut c = Cur::new(m, "a link");
        let version = c.u8()?;
        if version != 1 {
            return damaged(format!("{}: link version {version}", self.name()));
        }
        let flags = c.u8()?;
        let kind = if flags & 8 != 0 { c.u8()? } else { 0 };
        let order = if flags & 4 != 0 { Some(c.uint(8)?) } else { None };
        if flags & 16 != 0 {
            c.skip(1)?;
        }
        let n = c.uint(1 << (flags & 3))? as usize;
        if n > c.left() {
            return damaged(format!("{}: a link name runs past its message", self.name()));
        }
        let name = String::from_utf8_lossy(c.take(n)?).into_owned();
        if kind != 0 {
            return Ok(None);
        }
        Ok(Some(Link { name, address: c.address(self.sup.offset_size)?, order }))
    }

    fn links(&self, messages: &[Message]) -> Result<Vec<Link>> {
        let mut out = Vec::new();
        for m in messages {
            match m.kind {
                6 => out.extend(self.parse_link(&m.data)?),
                2 => {
                    let mut c = Cur::new(&m.data, "link information");
                    c.skip(1)?;
                    let flags = c.u8()?;
                    if flags & 1 != 0 {
                        c.skip(8)?;
                    }
                    let heap = c.address(self.sup.offset_size)?;
                    let names = c.address(self.sup.offset_size)?;
                    if heap == UNDEF || names == UNDEF {
                        continue;
                    }
                    let heap = super::hdf5_index::FractalHeap::open(self, heap)?;
                    for record in super::hdf5_index::btree2_records(self, names, 5)? {
                        if record.len() < 5 {
                            return damaged(format!("{}: a short link record", self.name()));
                        }
                        let raw = heap.object(self, &record[4..])?;
                        out.extend(self.parse_link(&raw)?);
                    }
                }
                0x11 => {
                    let mut c = Cur::new(&m.data, "a symbol table");
                    let tree = c.address(self.sup.offset_size)?;
                    let heap = c.address(self.sup.offset_size)?;
                    let names = self.local_heap(heap)?;
                    self.symbol_nodes(tree, &names, &mut out, 0)?;
                }
                _ => {}
            }
        }
        if !out.is_empty() && out.iter().all(|l| l.order.is_some()) {
            out.sort_by_key(|l| l.order);
        } else {
            out.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
        }
        Ok(out)
    }

    fn local_heap(&self, address: u64) -> Result<Vec<u8>> {
        let (o, l) = (self.sup.offset_size, self.sup.length_size);
        let head = self.read(address, 8 + 2 * l + o)?;
        if &head[..4] != b"HEAP" {
            return damaged(format!("{}: no local heap at byte {address}; the file is damaged", self.name()));
        }
        let mut c = Cur::new(&head[8..], "a local heap");
        let size = c.uint(l)?;
        c.skip(l)?;
        let data = c.address(o)?;
        self.read(data, self.fits(size)?)
    }

    fn symbol_nodes(&self, address: u64, names: &[u8], out: &mut Vec<Link>, depth: usize) -> Result<()> {
        let (o, l) = (self.sup.offset_size, self.sup.length_size);
        if depth > 32 {
            return damaged(format!("{}: a group index that never ends", self.name()));
        }
        let head = self.read(address, 8 + 2 * o)?;
        if &head[..4] == b"SNOD" {
            let n = u16::from_le_bytes([head[6], head[7]]) as usize;
            let entry = 2 * o + 24;
            let raw = self.read(address + 8, n * entry)?;
            for e in raw.chunks_exact(entry) {
                let mut c = Cur::new(e, "a symbol");
                let name = c.uint(o)? as usize;
                let object = c.address(o)?;
                let kind = c.u32()?;
                if kind == 2 || object == UNDEF {
                    continue; // a symbolic link
                }
                let Some(rest) = names.get(name..) else {
                    return damaged(format!("{}: a name outside its heap", self.name()));
                };
                let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
                out.push(Link { name: String::from_utf8_lossy(&rest[..end]).into_owned(), address: object, order: None });
            }
            return Ok(());
        }
        if &head[..4] != b"TREE" || head[4] != 0 {
            return damaged(format!("{}: no group index at byte {address}; the file is damaged", self.name()));
        }
        let n = u16::from_le_bytes([head[6], head[7]]) as usize;
        let raw = self.read(address + 8 + 2 * o as u64, n * (l + o) + l)?;
        for i in 0..n {
            let mut c = Cur::new(&raw[i * (l + o) + l..], "a group index");
            let child = c.address(o)?;
            self.symbol_nodes(child, names, out, depth + 1)?;
        }
        Ok(())
    }
}

// ------------------------------------------------------------------- layout

impl H5<'_> {
    fn parse_layout(&self, data: &[u8], rank: usize, element: usize) -> Result<Layout> {
        let o = self.sup.offset_size;
        let l = self.sup.length_size;
        let mut c = Cur::new(data, "a data layout");
        let version = c.u8()?;
        let chunk_of = |dims: Vec<u64>| -> Result<Vec<u64>> {
            if dims.len() != rank + 1 || dims.contains(&0) || dims[rank] != element as u64 {
                return damaged(format!("{}: chunk extents {dims:?} do not fit the variable", self.name()));
            }
            Ok(dims[..rank].to_vec())
        };
        match version {
            1 | 2 => {
                let n = c.u8()? as usize;
                let class = c.u8()?;
                c.skip(5)?;
                let address = if class != 0 { c.address(o)? } else { 0 };
                let mut dims = Vec::new();
                for _ in 0..n {
                    dims.push(c.u32()? as u64);
                }
                match class {
                    0 => {
                        let size = c.u32()? as usize;
                        Ok(Layout::Compact(c.take(size)?.to_vec()))
                    }
                    1 => {
                        let size = product(&dims).unwrap_or(0) * element as u64;
                        Ok(Layout::Contiguous { address, size })
                    }
                    2 => {
                        dims.push(c.u32()? as u64);
                        if dims.len() == rank + 2 {
                            dims.pop();
                        }
                        Ok(Layout::Chunked { address, chunk: chunk_of(dims)?, index: ChunkIndexKind::BTree1 })
                    }
                    other => damaged(format!("{}: layout class {other}", self.name())),
                }
            }
            3..=5 => {
                let class = c.u8()?;
                match class {
                    0 => {
                        let size = c.u16()? as usize;
                        Ok(Layout::Compact(c.take(size)?.to_vec()))
                    }
                    1 => {
                        let address = c.address(o)?;
                        let size = c.uint(l)?;
                        Ok(Layout::Contiguous { address, size })
                    }
                    2 if version == 3 => {
                        let n = c.u8()? as usize;
                        let address = c.address(o)?;
                        let mut dims = Vec::new();
                        for _ in 0..n {
                            dims.push(c.u32()? as u64);
                        }
                        Ok(Layout::Chunked { address, chunk: chunk_of(dims)?, index: ChunkIndexKind::BTree1 })
                    }
                    2 => {
                        let flags = c.u8()?;
                        let n = c.u8()? as usize;
                        let width = c.u8()? as usize;
                        if width == 0 || width > 8 {
                            return damaged(format!("{}: chunk extents of {width} bytes", self.name()));
                        }
                        let mut dims = Vec::new();
                        for _ in 0..n {
                            dims.push(c.uint(width)?);
                        }
                        let index = match c.u8()? {
                            1 if flags & 2 != 0 => {
                                let size = c.uint(l)?;
                                ChunkIndexKind::Single { size: Some(size), mask: c.u32()? }
                            }
                            1 => ChunkIndexKind::Single { size: None, mask: 0 },
                            2 => ChunkIndexKind::Implicit,
                            3 => {
                                c.skip(1)?;
                                ChunkIndexKind::FixedArray
                            }
                            4 => {
                                c.skip(5)?;
                                ChunkIndexKind::ExtensibleArray
                            }
                            5 => {
                                c.skip(6)?;
                                ChunkIndexKind::BTree2
                            }
                            other => return damaged(format!("{}: chunk index type {other}", self.name())),
                        };
                        Ok(Layout::Chunked { address: c.address(o)?, chunk: chunk_of(dims)?, index })
                    }
                    3 => unsupported(format!(
                        "{}: a virtual dataset (values in other files) is not decoded by this reader",
                        self.name()
                    )),
                    other => damaged(format!("{}: layout class {other}", self.name())),
                }
            }
            other => damaged(format!("{}: layout version {other}", self.name())),
        }
    }

    fn parse_filters(&self, data: &[u8]) -> Result<Vec<Filter>> {
        let mut c = Cur::new(data, "a filter pipeline");
        let version = c.u8()?;
        let n = c.u8()?;
        if version == 1 {
            c.skip(6)?;
        } else if version != 2 {
            return damaged(format!("{}: filter pipeline version {version}", self.name()));
        }
        let mut out = Vec::new();
        for _ in 0..n {
            let id = c.u16()?;
            let name_len = if version == 1 || id >= 256 { c.u16()? as usize } else { 0 };
            c.skip(2)?;
            let values = c.u16()? as usize;
            let raw = c.take(name_len)?;
            if version == 1 {
                // The name is padded to 8 bytes from its own start.
                let odd = name_len % 8;
                if odd != 0 {
                    c.skip(8 - odd)?;
                }
            }
            let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            let mut name = String::from_utf8_lossy(&raw[..end]).into_owned();
            let mut list = Vec::with_capacity(values);
            for _ in 0..values {
                list.push(c.u32()?);
            }
            if version == 1 && values % 2 == 1 {
                c.skip(4)?;
            }
            if id == ZSTD {
                name = "zstd".into();
            } else if name.is_empty() {
                name = match id {
                    1 => "deflate".into(),
                    2 => "shuffle".into(),
                    3 => "fletcher32".into(),
                    4 => "szip".into(),
                    5 => "nbit".into(),
                    6 => "scaleoffset".into(),
                    32000 => "lzf".into(),
                    32001 => "blosc".into(),
                    other => format!("filter {other}"),
                };
            }
            out.push(Filter { id, name, values: list });
        }
        Ok(out)
    }

    /// The fill value of a dataset: `Some` when the file defines one.
    fn parse_fill(&self, messages: &[Message], element: usize) -> Result<Option<Vec<u8>>> {
        let mut old = None;
        for m in messages {
            if m.kind == 5 {
                let data = self.resolve(5, m.flags, &m.data)?;
                let mut c = Cur::new(&data, "a fill value");
                let version = c.u8()?;
                let size = match version {
                    1 | 2 => {
                        c.skip(2)?;
                        let defined = c.u8()?;
                        if version == 2 && defined == 0 {
                            return Ok(None);
                        }
                        c.u32()? as usize
                    }
                    3 => {
                        let flags = c.u8()?;
                        if flags & 0x20 == 0 {
                            return Ok(None);
                        }
                        c.u32()? as usize
                    }
                    other => return damaged(format!("{}: fill value version {other}", self.name())),
                };
                if size == 0 {
                    return Ok(None);
                }
                if size != element {
                    return damaged(format!("{}: a fill value of {size} bytes for elements of {element}", self.name()));
                }
                return Ok(Some(c.take(size)?.to_vec()));
            }
            if m.kind == 4 {
                let mut c = Cur::new(&m.data, "a fill value");
                let size = c.u32()? as usize;
                if size == element && size > 0 {
                    old = Some(c.take(size)?.to_vec());
                }
            }
        }
        Ok(old)
    }
}

// ---------------------------------------------------------------- the model

struct Scan {
    name: String,
    group: usize,
    address: u64,
    ty: H5Type,
    layout: H5Layout,
    attrs: Vec<Attr>,
    dimid: Option<usize>,
    coordinates: Option<Vec<i32>>,
    dimension_list: Option<Vec<Option<u64>>>,
    scale: bool,
    only_dimension: bool,
}

pub(crate) fn superblock(storage: &Storage, at: u64) -> Result<(Super, u64)> {
    let name = storage.name();
    let head = storage.meta(at, 16.min((storage.len() - at) as usize))?;
    if head.len() < 16 {
        return damaged(format!("{name} is cut off: {} bytes", storage.len()));
    }
    let version = head[8];
    let (o, l, fields) = match version {
        0 | 1 => (head[13] as usize, head[14] as usize, if version == 0 { 24 } else { 28 }),
        2 | 3 => (head[9] as usize, head[10] as usize, 12),
        other => return unsupported(format!("{name}: HDF5 superblock version {other} is newer than this reader")),
    };
    if ![4, 8].contains(&o) || ![4, 8].contains(&l) {
        return damaged(format!("{name}: addresses of {o} and lengths of {l} bytes; the file is damaged"));
    }
    let (base, end, root) = if version < 2 {
        let raw = storage.meta(at + fields, 4 * o + 2 * o)?;
        let mut c = Cur::new(&raw, "the superblock");
        let base = c.address(o)?;
        c.skip(o)?;
        let end = c.address(o)?;
        c.skip(o)?;
        c.skip(o)?;
        (base, end, c.address(o)?)
    } else {
        let raw = storage.meta(at, 12 + 4 * o + 4)?;
        let body = raw.len() - 4;
        if jenkins_lookup3(&raw[..body]) != u32::from_le_bytes(raw[body..].try_into().unwrap()) {
            return damaged(format!("{name}: the superblock fails its checksum; the file is damaged"));
        }
        if version == 3 && head[11] & 1 != 0 {
            return damaged(format!(
                "{name} is marked as open for writing: another program is writing it, or stopped before it closed it"
            ));
        }
        let mut c = Cur::new(&raw[12..], "the superblock");
        let base = c.address(o)?;
        c.skip(o)?;
        let end = c.address(o)?;
        (base, end, c.address(o)?)
    };
    // The base address in the file is where the superblock is, whatever an old writer put there.
    let base = if base == UNDEF || base != at { at } else { base };
    if end == UNDEF || base.checked_add(end).is_none_or(|e| e > storage.len()) {
        return damaged(format!(
            "{name} is cut off: its header says it ends at byte {}, and it is {} bytes long",
            base.saturating_add(end),
            storage.len()
        ));
    }
    if root == UNDEF {
        return damaged(format!("{name}: it has no root group; it was never finished"));
    }
    Ok((Super { base, offset_size: o, length_size: l }, root))
}

pub(crate) fn load(file: &mut NcFile, at: u64) -> Result<()> {
    let (sup, root) = superblock(&file.storage, at)?;
    let h = H5 { storage: &file.storage, sup };
    let mut heaps = Heaps::default();
    let mut groups: Vec<Group> = Vec::new();
    let mut scans: Vec<Scan> = Vec::new();
    let mut strict = false;
    let mut seen = HashSet::new();
    let mut queue = vec![(String::from("/"), None, root)];
    let mut next = 0usize;
    // Groups breadth first, so that a parent always comes before its children.
    while next < queue.len() {
        let (name, parent, address) = queue[next].clone();
        next += 1;
        if !seen.insert(address) {
            continue;
        }
        let group = groups.len();
        let messages = h.messages(address)?;
        let mut attrs = Vec::new();
        for a in h.attributes(&messages)? {
            if a.name == "_nc3_strict" && parent.is_none() {
                strict = true;
            }
            if !RESERVED.contains(&a.name.as_str()) {
                attrs.push(Attr { value: h.attr_value(&a, &mut heaps)?, name: a.name });
            }
        }
        groups.push(Group { name, parent, attrs });
        for link in h.links(&messages)? {
            let messages = h.messages(link.address)?;
            if !messages.iter().any(|m| m.kind == 8) {
                if messages.iter().any(|m| matches!(m.kind, 2 | 6 | 0x0a | 0x11)) {
                    queue.push((link.name, Some(group), link.address));
                }
                continue; // a named datatype
            }
            scans.push(scan(&h, link, group, &messages, &mut heaps)?);
        }
    }
    let (dims, vars) = assemble(&h, scans, &groups)?;
    file.format = if strict { "NETCDF4_CLASSIC" } else { "NETCDF4" };
    file.dims = dims;
    file.vars = vars;
    file.groups = groups;
    file.h5 = Some(sup);
    Ok(())
}

fn scan(h: &H5<'_>, link: Link, group: usize, messages: &[Message], heaps: &mut Heaps) -> Result<Scan> {
    let find = |kind: u16| messages.iter().find(|m| m.kind == kind);
    let what = |part: &str| format!("{}: variable {} has no {part}; the file is damaged", h.name(), link.name);
    if find(7).is_some() {
        return unsupported(format!(
            "{}: variable {} keeps its values in another file, which this reader does not follow",
            h.name(),
            link.name
        ));
    }
    let space = match find(1) {
        Some(m) => parse_space(&h.resolve(1, m.flags, &m.data)?, h.sup.length_size)?,
        None => return damaged(what("dataspace")),
    };
    let ty = match find(3) {
        Some(m) => parse_type(&h.resolve(3, m.flags, &m.data)?)?,
        None => return damaged(what("datatype")),
    };
    let element = ty.size(h.sup.offset_size);
    let layout = match find(8) {
        Some(m) => h.parse_layout(&m.data, space.dims.len(), element)?,
        None => return damaged(what("layout")),
    };
    let filters = match find(11) {
        Some(m) => h.parse_filters(&h.resolve(11, m.flags, &m.data)?)?,
        None => Vec::new(),
    };
    let fill = h.parse_fill(messages, element)?;
    let mut out = Scan {
        name: link.name.strip_prefix("_nc4_non_coord_").map_or(link.name.clone(), |s| s.to_string()),
        group,
        address: link.address,
        ty,
        layout: H5Layout {
            layout,
            filters,
            extent: space.dims,
            max_extent: space.max,
            fill,
            element,
            chunks: OnceLock::new(),
        },
        attrs: Vec::new(),
        dimid: None,
        coordinates: None,
        dimension_list: None,
        scale: false,
        only_dimension: false,
    };
    let ints = |a: &RawAttr| -> Vec<i32> {
        match a.ty {
            H5Type::Number { ty: NcType::Int, big } => a
                .data
                .chunks_exact(4)
                .map(|b| {
                    let b: [u8; 4] = b.try_into().unwrap();
                    if big { i32::from_be_bytes(b) } else { i32::from_le_bytes(b) }
                })
                .collect(),
            _ => Vec::new(),
        }
    };
    for a in h.attributes(messages)? {
        let words = || {
            let end = a.data.iter().position(|&b| b == 0).unwrap_or(a.data.len());
            a.data[..end].to_vec()
        };
        match a.name.as_str() {
            "CLASS" => out.scale = words() == b"DIMENSION_SCALE",
            "NAME" => out.only_dimension = words().starts_with(b"This is a netCDF dimension but not a netCDF variable"),
            "_Netcdf4Dimid" => out.dimid = ints(&a).first().and_then(|&v| usize::try_from(v).ok()),
            "_Netcdf4Coordinates" => out.coordinates = Some(ints(&a)),
            "DIMENSION_LIST" => {
                if let H5Type::Vlen(_) = a.ty {
                    let mut list = Vec::new();
                    for d in a.data.chunks_exact(8 + h.sup.offset_size) {
                        let mut c = Cur::new(d, "a dimension list");
                        let n = c.u32()?;
                        let heap = c.address(h.sup.offset_size)?;
                        let index = c.u32()?;
                        if n == 0 || heap == 0 || heap == UNDEF {
                            list.push(None);
                            continue;
                        }
                        let raw = h.global(heap, index, heaps)?;
                        list.push(Some(Cur::new(&raw, "a dimension list").address(h.sup.offset_size)?));
                    }
                    out.dimension_list = Some(list);
                }
            }
            _ => {}
        }
        if !RESERVED.contains(&a.name.as_str()) {
            out.attrs.push(Attr { value: h.attr_value(&a, heaps)?, name: a.name });
        }
    }
    if !out.scale {
        out.only_dimension = false;
    }
    Ok(out)
}

fn assemble(h: &H5<'_>, scans: Vec<Scan>, groups: &[Group]) -> Result<(Vec<Dim>, Vec<Var>)> {
    let mut dims: Vec<Dim> = Vec::new();
    // Dimension scales, in the order of their netCDF dimension ids; scales without one come after.
    let mut scales: Vec<(usize, usize)> = Vec::new();
    for (i, s) in scans.iter().enumerate() {
        if s.scale && !s.layout.extent.is_empty() {
            scales.push((s.dimid.unwrap_or(usize::MAX), i));
        }
    }
    scales.sort_by_key(|&(id, i)| (id, i));
    let mut by_id: HashMap<usize, usize> = HashMap::new();
    let mut by_address: HashMap<u64, usize> = HashMap::new();
    for &(id, i) in &scales {
        let s = &scans[i];
        let index = dims.len();
        dims.push(Dim {
            name: s.name.clone(),
            len: s.layout.extent[0],
            unlimited: s.layout.max_extent[0] == UNDEF,
            group: s.group,
        });
        if id != usize::MAX {
            by_id.entry(id).or_insert(index);
        }
        by_address.insert(s.address, index);
    }
    // netCDF-C numbers the dimensions it has to invent group by group, a group after its children.
    let mut walk: Vec<(usize, bool)> = vec![(0, false)];
    let mut rank_of_group = vec![usize::MAX; groups.len()];
    let mut place = 0;
    while let Some((g, children_done)) = walk.pop() {
        if children_done {
            rank_of_group[g] = place;
            place += 1;
            continue;
        }
        walk.push((g, true));
        for (child, group) in groups.iter().enumerate().rev() {
            if group.parent == Some(g) {
                walk.push((child, false));
            }
        }
    }
    let mut order: Vec<usize> = (0..scans.len()).collect();
    order.sort_by_key(|&i| rank_of_group[scans[i].group]);
    let mut of_var: Vec<Vec<usize>> = vec![Vec::new(); scans.len()];
    let mut phony = dims.len();
    for i in order {
        let s = &scans[i];
        let rank = s.layout.extent.len();
        let from_ids = s
            .coordinates
            .as_ref()
            .filter(|c| c.len() == rank)
            .and_then(|c| c.iter().map(|&id| by_id.get(&(id as usize)).copied()).collect::<Option<Vec<_>>>());
        let from_list = s
            .dimension_list
            .as_ref()
            .filter(|l| l.len() == rank)
            .and_then(|l| l.iter().map(|a| a.and_then(|a| by_address.get(&a).copied())).collect::<Option<Vec<_>>>());
        let own = by_address.get(&s.address).copied().filter(|_| s.scale && rank == 1).map(|d| vec![d]);
        let ids = match from_ids.or(from_list).or(own) {
            Some(ids) => ids,
            None => {
                // No scales: netCDF-C names such dimensions phony_dim_N, one per length.
                let mut ids = Vec::with_capacity(rank);
                for axis in 0..rank {
                    let (len, unlimited) = (s.layout.extent[axis], s.layout.max_extent[axis] == UNDEF);
                    let found = dims.iter().enumerate().position(|(d, dim)| {
                        dim.group == s.group && dim.len == len && dim.unlimited == unlimited && !ids.contains(&d)
                    });
                    ids.push(match found {
                        Some(d) => d,
                        None => {
                            dims.push(Dim { name: format!("phony_dim_{phony}"), len, unlimited, group: s.group });
                            phony += 1;
                            dims.len() - 1
                        }
                    });
                }
                ids
            }
        };
        of_var[i] = ids;
    }
    // An unlimited dimension is as long as the longest variable that uses it.
    for (d, dim) in dims.iter_mut().enumerate() {
        if dim.unlimited {
            let mut longest = None;
            for (s, ids) in scans.iter().zip(&of_var) {
                if s.only_dimension {
                    continue;
                }
                for (axis, &id) in ids.iter().enumerate() {
                    if id == d {
                        longest = longest.max(Some(s.layout.extent[axis]));
                    }
                }
            }
            dim.len = longest.unwrap_or(0);
        }
    }
    let mut vars = Vec::new();
    for (s, ids) in scans.into_iter().zip(of_var) {
        if s.only_dimension {
            continue;
        }
        for (axis, &d) in ids.iter().enumerate() {
            let (have, want) = (s.layout.extent[axis], dims[d].len);
            if have != want && !dims[d].unlimited {
                return damaged(format!(
                    "{}: variable {} has {have} elements along {}, which is {want} long",
                    h.name(),
                    s.name,
                    dims[d].name
                ));
            }
        }
        let filter = |id: u16| s.layout.filters.iter().find(|f| f.id == id);
        let (ty, big) = match &s.ty {
            H5Type::Number { ty, big } => (StoredType::Plain(*ty), *big),
            H5Type::FixedText(n) => (StoredType::FixedText(*n), false),
            H5Type::VlenText => (StoredType::Text, false),
            _ => (StoredType::Other, false),
        };
        let mut fill = s.layout.fill.clone();
        if let (Some(raw), StoredType::Plain(t)) = (&mut fill, ty) {
            super::slab::to_native(raw, t.size(), big);
        }
        vars.push(Var {
            shape: ids.iter().map(|&d| dims[d].len).collect(),
            name: s.name,
            group: s.group,
            dims: ids,
            ty,
            big_endian: big,
            attrs: s.attrs,
            chunks: match &s.layout.layout {
                Layout::Chunked { chunk, .. } => Some(chunk.clone()),
                _ => None,
            },
            deflate: filter(1).map(|f| f.values.first().copied().unwrap_or(6)),
            shuffle: filter(2).is_some(),
            fletcher32: filter(3).is_some(),
            zstd: filter(ZSTD).map(|f| f.values.first().copied().unwrap_or(0)),
            other_filters: s.layout.filters.iter().filter(|f| f.id > 3).map(|f| f.name.clone()).collect(),
            fill,
            place: Place::Hdf5(Box::new(s.layout)),
        });
    }
    let _ = groups;
    Ok((dims, vars))
}
