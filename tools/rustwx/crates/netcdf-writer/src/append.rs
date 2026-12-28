//! One more record in a NetCDF file that exists: a stream whose file holds several output times.
//!
//! In a classic file the record goes behind the last one, where it lies in the format, on every core, and the count
//! of records in the header is changed last: a write that dies leaves the file with the records it had. A NetCDF-4
//! file is written anew beside the old one and takes its place whole.

use crate::build::{default_fill, pwrite, replace, Build, BuildAttr, BuildDim, BuildValue, BuildVar, Kind, Shape, Values};
use crate::error::{NcWriteError, Result};
use crate::read::model::{AttrValue, NcFile, Place, StoredType};
use crate::read::slab::{cores, parallel, to_native};
use crate::read::ReadError;
use std::path::Path;

const PIECE: usize = 4 << 20;

fn bad<T>(message: impl Into<String>) -> Result<T> {
    Err(NcWriteError::Usage(message.into()))
}

fn attributes(list: &[crate::read::Attr]) -> Result<Vec<BuildAttr>> {
    list.iter()
        .map(|a| {
            let value = match &a.value {
                AttrValue::Numbers(ty, raw) => BuildValue::Plain(*ty, raw.clone()),
                AttrValue::Chars(raw) => BuildValue::Plain(crate::types::NcType::Char, raw.clone()),
                AttrValue::Strings(words) => BuildValue::Text(words.clone()),
                AttrValue::Other(why) => return bad(format!("attribute {}: {why}", a.name)),
            };
            Ok(BuildAttr { name: a.name.clone(), value })
        })
        .collect()
}

/// Write `values` (variable number, native row-major words of one record) as record `record` of the file at `path`.
/// Records in front of it that do not exist yet, and record variables that are not named, get their fill value.
pub fn put_record(path: &Path, record: u64, values: &[(usize, &[u8])], threads: usize) -> Result<()> {
    let threads = if threads == 0 { cores() } else { threads };
    let file = NcFile::open(path)?;
    for (var, raw) in values {
        let Some(v) = file.vars.get(*var) else { return bad(format!("no variable number {var}")) };
        let StoredType::Plain(ty) = v.ty else { return bad(format!("{}: its type takes no numbers", v.name)) };
        if !v.dims.first().is_some_and(|&d| file.dims[d].unlimited) {
            return bad(format!("{} has no record dimension", v.name));
        }
        let expected = v.shape[1..].iter().product::<u64>() * ty.size() as u64;
        if raw.len() as u64 != expected {
            return bad(format!("{}: one record is {expected} bytes and {} were given", v.name, raw.len()));
        }
    }
    if !file.format.starts_with("NETCDF3") {
        return anew(path, file, record, values, threads);
    }
    let Some(have) = file.dims.iter().find(|d| d.unlimited).map(|d| d.len) else {
        return bad(format!("{} has no record dimension", file.name()));
    };
    let grown = have.max(record + 1);
    if !file.format.ends_with("_DATA") && grown > u32::MAX as u64 {
        return bad("more records than this classic format counts");
    }
    struct Job<'a> {
        at: u64,
        raw: Option<&'a [u8]>,
        fill: Vec<u8>,
        len: usize,
        size: usize,
    }
    let mut jobs = Vec::new();
    let mut end = file.len_bytes();
    for (i, v) in file.vars.iter().enumerate() {
        let (Place::Classic { begin, record: true }, StoredType::Plain(ty)) = (&v.place, v.ty) else { continue };
        let size = ty.size();
        let slab = v.shape[1..].iter().product::<u64>() as usize * size;
        let given = values.iter().find(|(var, _)| *var == i).map(|(_, raw)| *raw);
        let fill = v
            .attrs
            .iter()
            .find_map(|a| match &a.value {
                AttrValue::Numbers(t, raw) if a.name == "_FillValue" && *t == ty && raw.len() == size => Some(raw.clone()),
                _ => None,
            })
            .unwrap_or_else(|| default_fill(ty));
        for r in have.min(record)..grown {
            let raw = if r == record { given } else { None };
            if raw.is_none() && r < have {
                continue;
            }
            let base = begin + r * file.record_stride;
            let mut from = 0;
            while from < slab {
                let len = PIECE.min(slab - from);
                jobs.push(Job { at: base + from as u64, raw: raw.map(|b| &b[from..from + len]), fill: fill.clone(), len, size });
                from += len;
            }
            end = end.max(begin + r * file.record_stride + (slab as u64).next_multiple_of(4));
        }
    }
    if file.record_stride > 0 {
        let first = file.vars.iter().filter_map(|v| match v.place {
            Place::Classic { begin, record: true } => Some(begin),
            _ => None,
        });
        end = end.max(first.min().unwrap_or(0) + file.record_stride * grown);
    }
    let out = std::fs::OpenOptions::new().write(true).open(path)?;
    if end > file.len_bytes() {
        out.set_len(end)?;
    }
    parallel(jobs.len(), threads, |i, buffer: &mut Vec<u8>| {
        let j = &jobs[i];
        buffer.resize(j.len, 0);
        match j.raw {
            Some(raw) => buffer.copy_from_slice(raw),
            None => buffer.chunks_exact_mut(j.size).for_each(|v| v.copy_from_slice(&j.fill)),
        }
        to_native(buffer, j.size, true);
        pwrite(&out, buffer, j.at).map_err(|e| ReadError::Io(format!("write failed: {e}")))
    })?;
    if grown > have {
        out.sync_data()?;
        if file.format.ends_with("_DATA") {
            pwrite(&out, &grown.to_be_bytes(), 4)?;
        } else {
            pwrite(&out, &(grown as u32).to_be_bytes(), 4)?;
        }
    }
    out.sync_all()?;
    Ok(())
}

fn anew(path: &Path, file: NcFile, record: u64, values: &[(usize, &[u8])], threads: usize) -> Result<()> {
    if file.groups.len() > 1 {
        return bad(format!("{} holds groups; a record is added to a file without them", file.name()));
    }
    let mut vars = Vec::new();
    for (i, v) in file.vars.iter().enumerate() {
        let ty = match v.ty {
            StoredType::Plain(ty) => Some(ty),
            StoredType::Text | StoredType::FixedText(_) => None,
            StoredType::Other => return bad(format!("{}: its type cannot be written", v.name)),
        };
        vars.push(BuildVar {
            name: v.name.clone(),
            ty,
            dims: v.dims.clone(),
            attrs: attributes(&v.attrs)?,
            deflate: v.deflate,
            shuffle: v.shuffle,
            fletcher32: v.fletcher32,
            big_endian: v.big_endian,
            shape: v.chunks.clone().map_or(Shape::Free, Shape::Chunks),
            fill: v.fill.clone().filter(|f| !f.is_empty()),
            no_fill: false,
            values: match values.iter().find(|(var, _)| *var == i) {
                Some((_, raw)) => Values::Record { record, raw, others: Some((&file, i)) },
                None => Values::File(&file, i),
            },
        });
    }
    let build = Build {
        kind: if file.format == "NETCDF4_CLASSIC" { Kind::Netcdf4Classic } else { Kind::Netcdf4 },
        dims: file
            .dims
            .iter()
            .map(|d| BuildDim {
                name: d.name.clone(),
                len: if d.unlimited { d.len.max(record + 1) } else { d.len },
                unlimited: d.unlimited,
            })
            .collect(),
        attrs: attributes(&file.groups[0].attrs)?,
        vars,
    };
    let mut beside = path.as_os_str().to_owned();
    beside.push(format!(".grow-{}", std::process::id()));
    let beside = std::path::PathBuf::from(beside);
    let done = build.write(&beside, 0, threads).and_then(|()| Ok(replace(&beside, path)?));
    if done.is_err() {
        let _ = std::fs::remove_file(&beside);
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::NcType;

    fn raw(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_ne_bytes()).collect()
    }

    fn whole<'a>(kind: Kind, time: &'a [u8], a: &'a [u8], fixed: &'a [u8], records: u64) -> Build<'a> {
        let var = |name: &str, ty, dims: &[usize], values| BuildVar {
            name: name.into(),
            ty: Some(ty),
            dims: dims.to_vec(),
            attrs: vec![],
            deflate: None,
            shuffle: false,
            fletcher32: false,
            big_endian: false,
            shape: Shape::Free,
            fill: None,
            no_fill: false,
            values,
        };
        Build {
            kind,
            dims: vec![
                BuildDim { name: "Time".into(), len: records, unlimited: true },
                BuildDim { name: "n".into(), len: 3, unlimited: false },
            ],
            attrs: vec![],
            vars: vec![
                var("t", NcType::Char, &[0, 1], Values::Memory(time)),
                var("fixed", NcType::Float, &[1], Values::Memory(fixed)),
                var("a", NcType::Float, &[0, 1], Values::Memory(a)),
            ],
        }
    }

    #[test]
    fn a_record_put_later_is_the_file_written_whole() {
        let folder = std::env::temp_dir().join(format!("nc-append-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let (t, a, f) = (b"abcdefxyz".to_vec(), raw(&[1., 2., 3., 4., 5., 6., 7., 8., 9.]), raw(&[0.5, 1.5, 2.5]));
        for (n, kind) in [Kind::Cdf1, Kind::Cdf2, Kind::Cdf5, Kind::Netcdf4, Kind::Netcdf4Classic].into_iter().enumerate() {
            let (all, grown) = (folder.join(format!("all{n}")), folder.join(format!("grown{n}")));
            whole(kind, &t, &a, &f, 3).write(&all, 0, 2).unwrap();
            whole(kind, &t[..3], &a[..12], &f, 1).write(&grown, 0, 2).unwrap();
            // Past the end first: the record between is fill until it is put.
            put_record(&grown, 2, &[(0, &t[6..]), (2, &a[24..])], 3).unwrap();
            let file = NcFile::open(&grown).unwrap();
            let mut gap = vec![0u8; 12];
            file.read(&mut [crate::read::SlabRequest { var: 2, start: &[1, 0], count: &[1, 3], stride: &[1, 1], out: &mut gap }], 1)
                .unwrap();
            assert_eq!(gap, 0x7cf00000u32.to_ne_bytes().repeat(3));
            drop(file);
            put_record(&grown, 1, &[(0, &t[3..6]), (2, &a[12..24])], 3).unwrap();
            if n < 3 {
                assert_eq!(std::fs::read(&all).unwrap(), std::fs::read(&grown).unwrap(), "{kind:?}");
            }
            let file = NcFile::open(&grown).unwrap();
            let mut back = vec![0u8; 36];
            file.read(&mut [crate::read::SlabRequest { var: 2, start: &[0, 0], count: &[3, 3], stride: &[1, 1], out: &mut back }], 2)
                .unwrap();
            assert_eq!(back, a, "{kind:?}");
            assert!(put_record(&grown, 3, &[(1, &f)], 1).is_err());
            assert!(put_record(&grown, 3, &[(2, &f[..4])], 1).is_err());
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
