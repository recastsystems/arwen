//! The classic formats: CDF-1, CDF-2 (64-bit offset) and CDF-5 (64-bit data).

use super::model::{Attr, AttrValue, Dim, NcFile, Place, StoredType, Var};
use super::storage::Storage;
use super::{damaged, Result};
use crate::types::NcType;

const DIMENSION: u32 = 0x0a;
const VARIABLE: u32 = 0x0b;
const ATTRIBUTE: u32 = 0x0c;

struct Header<'a> {
    storage: &'a Storage,
    at: u64,
    wide: bool,
    wide_offsets: bool,
}

impl Header<'_> {
    fn bytes(&mut self, n: u64) -> Result<Vec<u8>> {
        if self.at.checked_add(n).is_none_or(|end| end > self.storage.len()) {
            return damaged(format!(
                "{}: the header needs {n} bytes at byte {}, and the file is {} bytes long; it is cut off or damaged",
                self.storage.name(),
                self.at,
                self.storage.len()
            ));
        }
        let out = self.storage.meta(self.at, n as usize)?;
        self.at += n;
        Ok(out)
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.bytes(4)?;
        Ok(u32::from_be_bytes(b.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        let b = self.bytes(8)?;
        Ok(u64::from_be_bytes(b.try_into().unwrap()))
    }

    fn count(&mut self) -> Result<u64> {
        if self.wide { self.u64() } else { Ok(self.u32()? as u64) }
    }

    /// A list length, refused when the file could not hold that many entries.
    fn entries(&mut self, tag: u32, what: &str) -> Result<u64> {
        let found = self.u32()?;
        let n = self.count()?;
        if found == 0 && n == 0 {
            return Ok(0);
        }
        if found != tag {
            return damaged(format!(
                "{}: the header's {what} list is marked {found:#x} where {tag:#x} is expected; the header is damaged",
                self.storage.name()
            ));
        }
        if n.saturating_mul(8) > self.storage.len() {
            return damaged(format!(
                "{}: the header claims {n} {what}s, more than a file of {} bytes can hold",
                self.storage.name(),
                self.storage.len()
            ));
        }
        Ok(n)
    }

    fn padded(&mut self, n: u64) -> Result<Vec<u8>> {
        let mut out = self.bytes(n)?;
        let pad = (4 - n % 4) % 4;
        if pad > 0 {
            self.bytes(pad)?;
        }
        out.truncate(n as usize);
        Ok(out)
    }

    fn name(&mut self) -> Result<String> {
        let n = self.count()?;
        if n > 1 << 16 {
            return damaged(format!("{}: a name of {n} bytes in the header", self.storage.name()));
        }
        let mut raw = self.padded(n)?;
        // Some writers count the padding in the length; a name ends at its first NUL, as in the C library.
        if let Some(end) = raw.iter().position(|&b| b == 0) {
            raw.truncate(end);
        }
        Ok(match String::from_utf8(raw) {
            Ok(s) => s,
            Err(e) => e.into_bytes().iter().map(|&b| b as char).collect(),
        })
    }

    fn nc_type(&mut self) -> Result<NcType> {
        let code = self.u32()?;
        match NcType::from_code(code) {
            Some(t) if self.wide || !t.is_cdf5_only() => Ok(t),
            _ => damaged(format!("{}: type code {code} in the header", self.storage.name())),
        }
    }

    fn attrs(&mut self) -> Result<Vec<Attr>> {
        let n = self.entries(ATTRIBUTE, "attribute")?;
        let mut out = Vec::new();
        for _ in 0..n {
            let name = self.name()?;
            let ty = self.nc_type()?;
            let len = self.count()?;
            let Some(bytes) = len.checked_mul(ty.size() as u64) else {
                return damaged(format!("{}: attribute {name} claims {len} values", self.storage.name()));
            };
            let mut raw = self.padded(bytes)?;
            let value = if ty == NcType::Char {
                AttrValue::Chars(raw)
            } else {
                super::slab::to_native(&mut raw, ty.size(), true);
                AttrValue::Numbers(ty, raw)
            };
            out.push(Attr { name, value });
        }
        Ok(out)
    }
}

fn pad4(n: u64) -> Option<u64> {
    n.checked_add(3).map(|v| v & !3)
}

pub(crate) fn load(file: &mut NcFile) -> Result<()> {
    let name = file.storage.name().to_string();
    let magic = file.storage.meta(0, 4)?;
    let (format, wide, wide_offsets) = match magic[3] {
        1 => ("NETCDF3_CLASSIC", false, false),
        2 => ("NETCDF3_64BIT_OFFSET", false, true),
        5 => ("NETCDF3_64BIT_DATA", true, true),
        other => return damaged(format!("{name}: classic NetCDF version {other} is not one there is")),
    };
    let mut h = Header { storage: &file.storage, at: 4, wide, wide_offsets };
    let numrecs = h.count()?;
    let streaming = if wide { numrecs == u64::MAX } else { numrecs == u32::MAX as u64 };
    let ndims = h.entries(DIMENSION, "dimension")?;
    let mut dims = Vec::new();
    let mut record_dim = None;
    for i in 0..ndims {
        let dim = h.name()?;
        let len = h.count()?;
        if len == 0 {
            if record_dim.is_some() {
                return damaged(format!("{name}: two record dimensions in a classic file"));
            }
            record_dim = Some(i as usize);
        }
        dims.push(Dim { name: dim, len, unlimited: len == 0, group: 0 });
    }
    let gattrs = h.attrs()?;
    let nvars = h.entries(VARIABLE, "variable")?;
    struct Raw {
        name: String,
        dims: Vec<usize>,
        attrs: Vec<Attr>,
        ty: NcType,
        begin: u64,
        slab: u64,
        record: bool,
    }
    let mut raws: Vec<Raw> = Vec::new();
    for _ in 0..nvars {
        let var = h.name()?;
        let rank = h.count()?;
        if rank > 1024 {
            return damaged(format!("{name}: variable {var} claims {rank} dimensions"));
        }
        let mut ids = Vec::with_capacity(rank as usize);
        for _ in 0..rank {
            let id = h.count()?;
            if id >= dims.len() as u64 {
                return damaged(format!("{name}: variable {var} names dimension {id} of {}", dims.len()));
            }
            ids.push(id as usize);
        }
        let attrs = h.attrs()?;
        let ty = h.nc_type()?;
        let _vsize = h.count()?;
        let begin = if h.wide_offsets { h.u64()? } else { h.u32()? as u64 };
        let record = ids.first().is_some_and(|d| Some(*d) == record_dim);
        if ids.iter().skip(1).any(|d| Some(*d) == record_dim) {
            return damaged(format!("{name}: variable {var} uses the record dimension after its first dimension"));
        }
        let mut slab = ty.size() as u64;
        for &d in ids.iter().skip(record as usize) {
            slab = match slab.checked_mul(dims[d].len) {
                Some(v) => v,
                None => return damaged(format!("{name}: variable {var} claims more bytes than there can be")),
            };
        }
        raws.push(Raw { name: var, dims: ids, attrs, ty, begin, slab, record });
    }
    let header_end = h.at;
    let records: Vec<&Raw> = raws.iter().filter(|r| r.record).collect();
    let mut stride = 0u64;
    for r in &records {
        // One record variable alone is stored without padding between its records.
        let padded = if records.len() == 1 { Some(r.slab) } else { pad4(r.slab) };
        stride = match padded.and_then(|p| stride.checked_add(p)) {
            Some(v) => v,
            None => return damaged(format!("{name}: the size of one record overflows")),
        };
    }
    let size = file.storage.len();
    let count = if streaming {
        let first = records.iter().map(|r| r.begin).min().unwrap_or(size);
        if stride == 0 { 0 } else { size.saturating_sub(first) / stride }
    } else {
        numrecs
    };
    // The whole of every variable must be inside the file: a cut-off file is refused here, by the first variable
    // that is not all there.
    for r in &raws {
        if r.slab > 0 && r.begin < header_end && (!r.record || count > 0) {
            return damaged(format!(
                "{name}: variable {} starts at byte {}, inside the header ({header_end} bytes); the header is damaged",
                r.name, r.begin
            ));
        }
        let end = if r.record {
            if count == 0 || r.slab == 0 {
                Some(0)
            } else {
                (count - 1).checked_mul(stride).and_then(|b| b.checked_add(r.begin)).and_then(|b| b.checked_add(r.slab))
            }
        } else if r.slab == 0 {
            Some(0)
        } else {
            r.begin.checked_add(r.slab)
        };
        if end.is_none_or(|e| e > size) {
            return damaged(format!(
                "{name} is cut off or damaged: variable {} needs the file to reach byte {}, and it is {size} bytes \
                 long",
                r.name,
                end.map_or("2^64".to_string(), |e| e.to_string())
            ));
        }
    }
    if let Some(d) = record_dim {
        dims[d].len = count;
    }
    let vars = raws
        .into_iter()
        .map(|r| Var {
            shape: r.dims.iter().map(|&d| dims[d].len).collect(),
            name: r.name,
            group: 0,
            dims: r.dims,
            ty: StoredType::Plain(r.ty),
            big_endian: true,
            attrs: r.attrs,
            chunks: None,
            deflate: None,
            shuffle: false,
            fletcher32: false,
            zstd: None,
            other_filters: Vec::new(),
            fill: Some(Vec::new()),
            place: Place::Classic { begin: r.begin, record: r.record },
        })
        .collect();
    file.format = format;
    file.dims = dims;
    file.vars = vars;
    file.groups[0].attrs = gattrs;
    file.record_stride = stride;
    Ok(())
}
