//! What a file says about itself, in the netCDF data model.

use super::classic;
use super::hdf5::{self, H5Layout};
use super::storage::Storage;
use super::{damaged, Result};
use crate::types::NcType;
use std::path::Path;
use std::sync::OnceLock;

/// How an element is stored, and so how it is handed over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoredType {
    /// A number or a character; values come back in the machine's own byte order.
    Plain(NcType),
    /// Variable-length text (NC_STRING).
    Text,
    /// Fixed-length text of more than one byte, which netCDF also calls NC_STRING.
    FixedText(u32),
    /// Compound, opaque, reference, bitfield, or a variable-length list: listed, never decoded.
    Other,
}

impl StoredType {
    /// The `nc_type` code: 1 to 11 as in the classic format, 12 for text, 0 for a type that is not decoded.
    pub fn code(self) -> u32 {
        match self {
            StoredType::Plain(t) => t.code(),
            StoredType::Text | StoredType::FixedText(_) => 12,
            StoredType::Other => 0,
        }
    }

    /// Bytes of one element in the file.
    pub(crate) fn stored_size(self) -> usize {
        match self {
            StoredType::Plain(t) => t.size(),
            StoredType::Text => 16,
            StoredType::FixedText(n) => n as usize,
            StoredType::Other => 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Dim {
    pub name: String,
    pub len: u64,
    pub unlimited: bool,
    pub group: usize,
}

#[derive(Clone, Debug)]
pub enum AttrValue {
    /// Numbers, in the machine's own byte order.
    Numbers(NcType, Vec<u8>),
    /// NC_CHAR: the bytes as stored.
    Chars(Vec<u8>),
    /// NC_STRING.
    Strings(Vec<Vec<u8>>),
    /// A type that is not decoded, by name.
    Other(String),
}

#[derive(Clone, Debug)]
pub struct Attr {
    pub name: String,
    pub value: AttrValue,
}

/// Where the values of a variable are.
#[derive(Debug)]
pub(crate) enum Place {
    /// Classic: `begin` of the first record or of the whole variable.
    Classic { begin: u64, record: bool },
    Hdf5(Box<H5Layout>),
}

#[derive(Debug)]
pub struct Var {
    pub name: String,
    pub group: usize,
    /// Indices into `NcFile::dims`.
    pub dims: Vec<usize>,
    pub shape: Vec<u64>,
    pub ty: StoredType,
    pub big_endian: bool,
    pub attrs: Vec<Attr>,
    /// Chunk extents, `None` when the values lie in one piece.
    pub chunks: Option<Vec<u64>>,
    pub deflate: Option<u32>,
    pub shuffle: bool,
    pub fletcher32: bool,
    /// The level a zstd filter names; its values are read, and no such file is written.
    pub zstd: Option<u32>,
    /// Names of the other filters, if any.
    pub other_filters: Vec<String>,
    /// The fill value the file defines for unwritten elements (native bytes); `None`: none is defined.
    pub fill: Option<Vec<u8>>,
    pub(crate) place: Place,
}

impl Var {
    pub fn elements(&self) -> u64 {
        self.shape.iter().product()
    }
}

#[derive(Clone, Debug, Default)]
pub struct Group {
    pub name: String,
    pub parent: Option<usize>,
    pub attrs: Vec<Attr>,
}

pub struct NcFile {
    pub(crate) storage: Storage,
    /// `NETCDF3_CLASSIC`, `NETCDF3_64BIT_OFFSET`, `NETCDF3_64BIT_DATA`, `NETCDF4_CLASSIC` or `NETCDF4`.
    pub format: &'static str,
    pub dims: Vec<Dim>,
    pub vars: Vec<Var>,
    /// `groups[0]` is the root.
    pub groups: Vec<Group>,
    /// Bytes between one record of a variable and its next (classic files).
    pub(crate) record_stride: u64,
    /// HDF5 file offset of address 0 and the size of an address and of a length.
    pub(crate) h5: Option<hdf5::Super>,
    pub(crate) cache: super::slab::ChunkCache,
    description: OnceLock<String>,
}

impl NcFile {
    pub fn open(path: impl AsRef<Path>) -> Result<NcFile> {
        Self::from_storage(Storage::open(path.as_ref())?)
    }

    pub fn from_bytes(name: &str, bytes: Vec<u8>) -> Result<NcFile> {
        Self::from_storage(Storage::memory(name, bytes))
    }

    pub fn from_storage(storage: Storage) -> Result<NcFile> {
        let mut file = NcFile {
            storage,
            format: "",
            dims: Vec::new(),
            vars: Vec::new(),
            groups: vec![Group { name: "/".into(), parent: None, attrs: Vec::new() }],
            record_stride: 0,
            h5: None,
            cache: Default::default(),
            description: OnceLock::new(),
        };
        if file.storage.is_empty() {
            return damaged(format!("{} is empty (0 bytes)", file.storage.name()));
        }
        let head = file.storage.meta(0, file.storage.len().min(8) as usize)?;
        if head.len() >= 4 && &head[..3] == b"CDF" {
            classic::load(&mut file)?;
        } else if let Some(at) = hdf5::find_signature(&file.storage)? {
            hdf5::load(&mut file, at)?;
        } else {
            let shown: Vec<String> = head.iter().map(|b| format!("{b:02x}")).collect();
            return damaged(format!(
                "{} is not a NetCDF file: it starts with {} where a NetCDF file starts with \"CDF\" or the HDF5 \
                 signature",
                file.storage.name(),
                shown.join(" ")
            ));
        }
        Ok(file)
    }

    pub fn name(&self) -> &str {
        self.storage.name()
    }

    pub fn len_bytes(&self) -> u64 {
        self.storage.len()
    }

    /// Index of a variable of the root group.
    pub fn var(&self, name: &str) -> Option<usize> {
        self.vars.iter().position(|v| v.group == 0 && v.name == name)
    }

    /// Everything but the values, as JSON. Numbers of attributes travel as the hex of their bytes, so none is
    /// rounded on the way.
    pub fn describe(&self) -> &str {
        self.description.get_or_init(|| self.to_json())
    }

    fn to_json(&self) -> String {
        let mut o = String::with_capacity(4096);
        o.push_str("{\"format\":");
        text(&mut o, self.format);
        o.push_str(&format!(",\"bytes\":{},\"groups\":[", self.storage.len()));
        for (i, g) in self.groups.iter().enumerate() {
            if i > 0 {
                o.push(',');
            }
            o.push_str("{\"name\":");
            text(&mut o, &g.name);
            o.push_str(&format!(",\"parent\":{},\"attrs\":", g.parent.map_or(-1, |p| p as i64)));
            attrs(&mut o, &g.attrs);
            o.push('}');
        }
        o.push_str("],\"dims\":[");
        for (i, d) in self.dims.iter().enumerate() {
            if i > 0 {
                o.push(',');
            }
            o.push('[');
            text(&mut o, &d.name);
            o.push_str(&format!(",{},{},{}]", d.len, d.unlimited as u8, d.group));
        }
        o.push_str("],\"vars\":[");
        for (i, v) in self.vars.iter().enumerate() {
            if i > 0 {
                o.push(',');
            }
            o.push_str("{\"name\":");
            text(&mut o, &v.name);
            o.push_str(&format!(
                ",\"group\":{},\"dims\":{},\"shape\":{},\"type\":{},\"width\":{},\"big\":{},\"chunks\":{},\"deflate\":{},\
                 \"shuffle\":{},\"fletcher32\":{},\"zstd\":{},\"other\":[",
                v.group,
                list(&v.dims),
                list(&v.shape),
                v.ty.code(),
                v.ty.stored_size(),
                v.big_endian as u8,
                v.chunks.as_ref().map_or("null".into(), |c| list(c)),
                v.deflate.map_or("null".into(), |l| l.to_string()),
                v.shuffle as u8,
                v.fletcher32 as u8,
                v.zstd.map_or("null".into(), |l| l.to_string()),
            ));
            for (k, f) in v.other_filters.iter().enumerate() {
                if k > 0 {
                    o.push(',');
                }
                text(&mut o, f);
            }
            o.push_str("],\"fill\":");
            match &v.fill {
                Some(bytes) => hex(&mut o, bytes),
                None => o.push_str("null"),
            }
            o.push_str(",\"attrs\":");
            attrs(&mut o, &v.attrs);
            o.push('}');
        }
        o.push_str("]}");
        o
    }
}

fn list<T: std::fmt::Display>(values: &[T]) -> String {
    let body: Vec<String> = values.iter().map(|v| v.to_string()).collect();
    format!("[{}]", body.join(","))
}

fn text(o: &mut String, s: &str) {
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
}

fn hex(o: &mut String, bytes: &[u8]) {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    o.push('"');
    for b in bytes {
        o.push(DIGITS[(b >> 4) as usize] as char);
        o.push(DIGITS[(b & 15) as usize] as char);
    }
    o.push('"');
}

fn attrs(o: &mut String, list: &[Attr]) {
    o.push('[');
    for (i, a) in list.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        o.push('[');
        text(o, &a.name);
        match &a.value {
            AttrValue::Numbers(t, bytes) => {
                o.push_str(&format!(",{},", t.code()));
                hex(o, bytes);
            }
            AttrValue::Chars(bytes) => {
                o.push_str(",2,");
                hex(o, bytes);
            }
            AttrValue::Strings(values) => {
                o.push_str(",12,[");
                for (k, v) in values.iter().enumerate() {
                    if k > 0 {
                        o.push(',');
                    }
                    hex(o, v);
                }
                o.push(']');
            }
            AttrValue::Other(why) => {
                o.push_str(",0,");
                text(o, why);
            }
        }
        o.push(']');
    }
    o.push(']');
}
