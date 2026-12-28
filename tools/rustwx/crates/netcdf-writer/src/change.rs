//! New values for some rows of a file's variables.

use super::build::{overwrite, replace, refusal, Build, BuildAttr, BuildDim, BuildValue, BuildVar, Kind, Shape, Values};
use super::read::slab::{cores, parallel, to_native};
use super::read::{model::Place, Attr, AttrValue, NcFile, ReadError, SlabRequest, StoredType};
use std::path::{Path, PathBuf};

/// Values of `var` from element `at` of the stored order on, in native bytes.
pub struct Change {
    pub var: usize,
    pub at: u64,
    pub raw: Vec<u8>,
}

/// Put `changes` into the file at `path`, which `file` is open on. Where a variable lies in one piece only those bytes
/// are written. A file that keeps one of them in chunks is written anew beside itself and renamed, all else as it is
/// stored; `file` then goes on reading the old one.
pub fn change(file: &NcFile, path: &Path, changes: &[Change]) -> Result<(), ReadError> {
    let mut jobs = Vec::with_capacity(changes.len());
    let mut whole = true;
    for c in changes {
        let var = file.vars.get(c.var).ok_or_else(|| ReadError::Usage("no such variable".into()))?;
        let StoredType::Plain(ty) = var.ty else {
            return Err(ReadError::Unsupported(format!("{} is not numbers", var.name)));
        };
        let bytes = c.at * ty.size() as u64;
        if c.raw.len() % ty.size() != 0 || bytes + c.raw.len() as u64 > var.elements() * ty.size() as u64 {
            return Err(ReadError::Usage(format!("{}: {} bytes at element {} do not lie in it", var.name, c.raw.len(), c.at)));
        }
        match file.piece(c.var) {
            Some(begin) => jobs.push((begin + bytes, &c.raw, ty.size(), var.big_endian)),
            None => whole = false,
        }
    }
    if whole {
        let to = std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|e| ReadError::Io(format!("cannot write {}: {e}", path.display())))?;
        return parallel(jobs.len(), cores(), |i, buffer: &mut Vec<u8>| {
            let (offset, raw, size, big) = jobs[i];
            buffer.clear();
            buffer.extend_from_slice(raw);
            to_native(buffer, size, big);
            super::build::pwrite(&to, buffer, offset)
                .map_err(|e| ReadError::Io(format!("cannot write {}: {e}", path.display())))
        });
    }
    let mut numbers: Vec<usize> = changes.iter().map(|c| c.var).collect();
    numbers.sort_unstable();
    numbers.dedup();
    let mut held = Vec::with_capacity(numbers.len());
    for &n in &numbers {
        let v = &file.vars[n];
        let size = v.ty.stored_size();
        let mut raw = vec![0u8; v.elements() as usize * size];
        let (zero, one) = (vec![0; v.shape.len()], vec![1; v.shape.len()]);
        file.read(&mut [SlabRequest { var: n, start: &zero, count: &v.shape, stride: &one, out: &mut raw }], 0)?;
        for c in changes.iter().filter(|c| c.var == n) {
            let at = c.at as usize * size;
            raw[at..at + c.raw.len()].copy_from_slice(&c.raw);
        }
        held.push((n, raw));
    }
    let slabs: Vec<(usize, &[u8])> = held.iter().map(|(n, raw)| (*n, raw.as_slice())).collect();
    match overwrite(file, path, &slabs, 0) {
        Err(ReadError::Unsupported(_)) => {}
        done => return done,
    }
    let mut build = Build::of(file)?;
    for (n, raw) in &slabs {
        build.vars[*n].values = Values::Memory(raw);
    }
    let real = std::fs::canonicalize(path).map_err(|e| ReadError::Io(format!("{}: {e}", path.display())))?;
    let mut beside = real.clone().into_os_string();
    beside.push(format!(".partial-{}", std::process::id()));
    let beside = PathBuf::from(beside);
    let made = build.write(&beside, 0, 0).map_err(refusal).and_then(|()| {
        replace(&beside, &real).map_err(|e| ReadError::Io(format!("cannot rename {}: {e}", beside.display())))
    });
    if made.is_err() {
        let _ = std::fs::remove_file(&beside);
    }
    made
}

impl NcFile {
    /// Where the values of a variable begin in the file, when they lie in one piece.
    fn piece(&self, var: usize) -> Option<u64> {
        let v = &self.vars[var];
        match &v.place {
            Place::Classic { begin, record: false } => Some(*begin),
            Place::Classic { begin, record: true } if v.shape[0] == 1 => Some(*begin),
            _ => None,
        }
    }
}

fn attrs(of: &[Attr]) -> Result<Vec<BuildAttr>, ReadError> {
    of.iter()
        .map(|a| {
            let value = match &a.value {
                AttrValue::Numbers(ty, raw) => BuildValue::Plain(*ty, raw.clone()),
                AttrValue::Chars(raw) => BuildValue::Plain(crate::NcType::Char, raw.clone()),
                AttrValue::Strings(all) => BuildValue::Text(all.clone()),
                AttrValue::Other(what) => {
                    return Err(ReadError::Unsupported(format!("attribute {} holds {what}, which this library does not write", a.name)))
                }
            };
            Ok(BuildAttr { name: a.name.clone(), value })
        })
        .collect()
}

impl<'a> Build<'a> {
    /// The file as it is, to be written again: every value from `file`, stored the way it is there.
    pub fn of(file: &'a NcFile) -> Result<Build<'a>, ReadError> {
        if file.groups.len() > 1 {
            return Err(ReadError::Unsupported(format!("{} has groups; this library changes only files without them", file.name())));
        }
        let kind = match file.format {
            "NETCDF3_CLASSIC" => Kind::Cdf1,
            "NETCDF3_64BIT_OFFSET" => Kind::Cdf2,
            "NETCDF3_64BIT_DATA" => Kind::Cdf5,
            "NETCDF4_CLASSIC" => Kind::Netcdf4Classic,
            _ => Kind::Netcdf4,
        };
        let dims = file.dims.iter().map(|d| BuildDim { name: d.name.clone(), len: d.len, unlimited: d.unlimited }).collect();
        let mut vars = Vec::with_capacity(file.vars.len());
        for (n, v) in file.vars.iter().enumerate() {
            let ty = match v.ty {
                StoredType::Plain(ty) => Some(ty),
                StoredType::Text => None,
                _ => return Err(ReadError::Unsupported(format!("{} holds a type this library does not write", v.name))),
            };
            if !v.other_filters.is_empty() {
                return Err(ReadError::Unsupported(format!(
                    "{} is stored with the {} filter, which this library does not write",
                    v.name,
                    v.other_filters.join(", ")
                )));
            }
            vars.push(BuildVar {
                name: v.name.clone(),
                ty,
                dims: v.dims.clone(),
                attrs: attrs(&v.attrs)?,
                deflate: v.deflate,
                shuffle: v.shuffle,
                fletcher32: v.fletcher32,
                big_endian: v.big_endian,
                shape: match &v.chunks {
                    Some(c) => Shape::Chunks(c.clone()),
                    None if v.dims.is_empty() => Shape::Free,
                    None => Shape::Contiguous,
                },
                fill: v.fill.clone(),
                no_fill: v.fill.is_none(),
                values: Values::File(file, n),
            });
        }
        Ok(Build { kind, dims, attrs: attrs(&file.groups[0].attrs)?, vars })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NcType;

    fn made(path: &Path, kind: Kind, chunked: bool) {
        let values: Vec<u8> = (0..24).flat_map(|i| (i as f32).to_ne_bytes()).collect();
        let var = |name: &str, dims: Vec<usize>, chunk: Vec<u64>, raw| BuildVar {
            name: name.into(),
            ty: Some(NcType::Float),
            dims,
            attrs: vec![BuildAttr { name: "units".into(), value: BuildValue::Plain(NcType::Char, b"Pa".to_vec()) }],
            deflate: chunked.then_some(1),
            shuffle: chunked,
            fletcher32: false,
            big_endian: false,
            shape: if chunked { Shape::Chunks(chunk) } else { Shape::Free },
            fill: None,
            no_fill: false,
            values: Values::Memory(raw),
        };
        let build = Build {
            kind,
            dims: [("Time", 1, true), ("nCells", 6, false), ("nVertLevels", 4, false)]
                .map(|(n, len, unlimited)| BuildDim { name: n.into(), len, unlimited })
                .into(),
            attrs: vec![],
            vars: vec![
                var("rho", vec![0, 1, 2], vec![1, 6, 4], &values),
                var("zz", vec![1, 2], vec![2, 4], &values),
            ],
        };
        build.write(path, 0, 1).unwrap();
    }

    #[test]
    fn rows_change_and_nothing_else_does_in_every_kind_of_file() {
        let folder = std::env::temp_dir().join(format!("nc-change-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        for (i, (kind, chunked)) in
            [(Kind::Cdf2, false), (Kind::Cdf5, false), (Kind::Netcdf4, true)].into_iter().enumerate()
        {
            let path = folder.join(format!("{i}.nc"));
            made(&path, kind, chunked);
            let file = NcFile::open(&path).unwrap();
            let raw: Vec<u8> = [70f32, 71.0, 72.0, 73.0].iter().flat_map(|v| v.to_ne_bytes()).collect();
            change(&file, &path, &[Change { var: 0, at: 8, raw }]).unwrap();
            let after = NcFile::open(&path).unwrap();
            for (n, name) in ["rho", "zz"].iter().enumerate() {
                let v = &after.vars[n];
                assert_eq!((v.name.as_str(), v.attrs.len(), &v.shape), (*name, 1, &file.vars[n].shape));
                let mut out = vec![0u8; 96];
                let (zero, one) = (vec![0; v.shape.len()], vec![1; v.shape.len()]);
                after.read(&mut [SlabRequest { var: n, start: &zero, count: &v.shape, stride: &one, out: &mut out }], 1).unwrap();
                let got: Vec<f32> = out.chunks_exact(4).map(|b| f32::from_ne_bytes(b.try_into().unwrap())).collect();
                let want: Vec<f32> =
                    (0..24).map(|i| if n == 0 && (8..12).contains(&i) { 62.0 + i as f32 } else { i as f32 }).collect();
                assert_eq!(got, want, "{name} of {kind:?}");
            }
            assert!(change(&after, &path, &[Change { var: 0, at: 22, raw: vec![0; 16] }]).is_err());
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
