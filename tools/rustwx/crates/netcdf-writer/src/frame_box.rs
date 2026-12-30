//! A frame box: one history record in shared memory, for the map drawer that runs beside the model.
//!
//! It is an ordinary CDF-2 file (this crate's own header and layout), so every reader that opens a classic history
//! file opens a box. What differs is how it is filled: all fields in one call, by several threads, straight from the
//! caller's arrays, and a field the drawer does not need may be left out. A left-out field takes no memory (its bytes
//! are a hole in the file); the caller names it in the header (`GPUWM_FRAME_BOX_LEFT_OUT`) and the readers refuse it
//! by that name, so a hole is never read as zeros.
//!
//! The bytes go in with positional writes and not through a mapping: when the shared memory is full a write returns
//! an error the caller can act on, and a store into a mapping kills the process.

use std::fs::OpenOptions;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::error::{NcWriteError, Result};
use crate::header::serialize_header;
use crate::layout::Layout;
use crate::schema::Schema;

/// Bytes one thread converts and writes at a time (fits the processor's second cache).
const PIECE: usize = 1 << 19;

/// One field of the box: the variable and its values, native-endian, whole.
pub struct BoxField<'a> {
    pub varid: usize,
    pub data: &'a [u8],
}

/// Writes the box at `path` (which must not exist yet) with one record; returns the bytes of values it holds.
/// Every variable not in `fields` must be named in `left_out`.
pub fn write(path: &Path, schema: &Schema, fields: &[BoxField<'_>], left_out: &[usize], threads: usize) -> Result<u64> {
    let layout = Layout::compute(schema)?;
    let mut given = vec![false; schema.num_vars()];
    for &varid in left_out.iter().chain(fields.iter().map(|field| &field.varid)) {
        let seen = given
            .get_mut(varid)
            .ok_or_else(|| NcWriteError::Usage(format!("frame box: there is no variable {varid}")))?;
        if std::mem::replace(seen, true) {
            return Err(NcWriteError::Usage(format!("frame box: variable {varid} is given twice")));
        }
    }
    if let Some(varid) = given.iter().position(|seen| !seen) {
        return Err(NcWriteError::Usage(format!(
            "frame box: '{}' is neither given nor named as left out",
            schema.var_name(varid).unwrap_or("?")
        )));
    }
    let mut pieces = Vec::new();
    let mut held = 0u64;
    for field in fields {
        let place = &layout.vars[field.varid];
        if field.data.len() as u64 != place.slab_bytes {
            return Err(NcWriteError::Usage(format!(
                "frame box: '{}' holds {} bytes, not {}",
                schema.var_name(field.varid).unwrap_or("?"),
                place.slab_bytes,
                field.data.len()
            )));
        }
        let width = schema.vars[field.varid].ty.size();
        held += place.slab_bytes;
        for (index, piece) in field.data.chunks(PIECE).enumerate() {
            pieces.push((place.begin + (index * PIECE) as u64, width, piece));
        }
    }
    let file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let size = layout
        .rec_base
        .checked_add(layout.recsize)
        .ok_or_else(|| NcWriteError::Capacity("frame box size overflows".into()))?;
    file.set_len(size)?;
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let failure: Mutex<Option<std::io::Error>> = Mutex::new(None);
    let work = || {
        let mut swapped = vec![0u8; PIECE];
        while !stop.load(Ordering::Relaxed) {
            let Some(&(offset, width, piece)) = pieces.get(next.fetch_add(1, Ordering::Relaxed)) else { return };
            let bytes = if width == 1 || cfg!(target_endian = "big") {
                piece
            } else {
                swap(width, piece, &mut swapped[..piece.len()]);
                &swapped[..piece.len()]
            };
            if let Err(error) = write_all_at(&file, bytes, offset) {
                stop.store(true, Ordering::Relaxed);
                failure.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(error);
                return;
            }
        }
    };
    let extra = threads.clamp(1, 32).min(pieces.len().max(1)) - 1;
    std::thread::scope(|scope| {
        for _ in 0..extra {
            // A host that starts no more threads: the ones there are do the work.
            if std::thread::Builder::new().spawn_scoped(scope, work).is_err() {
                break;
            }
        }
        work();
    });
    if let Some(error) = failure.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(error.into());
    }
    // The header last: a box without one opens as nothing.
    write_all_at(&file, &serialize_header(schema, &layout.vars, 1), 0)?;
    Ok(held)
}

/// `from` with the bytes of every `width`-byte word turned round.
fn swap(width: usize, from: &[u8], to: &mut [u8]) {
    macro_rules! words {
        ($word:ty, $n:expr) => {
            for (out, word) in to.chunks_exact_mut($n).zip(from.chunks_exact($n)) {
                let mut bytes = [0u8; $n];
                bytes.copy_from_slice(word);
                out.copy_from_slice(&<$word>::from_ne_bytes(bytes).to_be_bytes());
            }
        };
    }
    match width {
        2 => words!(u16, 2),
        4 => words!(u32, 4),
        _ => words!(u64, 8),
    }
}

#[cfg(unix)]
fn write_all_at(file: &std::fs::File, bytes: &[u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.write_all_at(bytes, offset)
}

#[cfg(windows)]
fn write_all_at(file: &std::fs::File, mut bytes: &[u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !bytes.is_empty() {
        let n = file.seek_write(bytes, offset)?;
        if n == 0 {
            return Err(std::io::ErrorKind::WriteZero.into());
        }
        bytes = &bytes[n..];
        offset += n as u64;
    }
    Ok(())
}

/// One field as it crosses the C seam; a null `data` names a left-out field.
#[repr(C)]
pub struct CBoxField {
    pub varid: u64,
    pub data: *const u8,
    pub nbytes: u64,
}

/// Write a frame box ([`write`]). CONSUMES the schema whether it succeeds or fails. Returns the bytes of values
/// written, or -1 with the reason in `gpuwm_ncwrite_last_error`. A box that failed half way is removed.
///
/// # Safety
/// `schema` live and not consumed; `path` readable UTF-8; `fields` readable for `n`; each `data` null or readable
/// for its `nbytes`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncwrite_frame_box(
    schema: *mut Schema, path: *const u8, path_len: usize, fields: *const CBoxField, n: usize, threads: usize,
) -> i64 {
    crate::capi::guard(-1, || {
        if schema.is_null() || path.is_null() || (fields.is_null() && n > 0) {
            return crate::capi::refuse("frame box: a null schema, path or field list");
        }
        let schema = unsafe { Box::from_raw(schema) };
        let Ok(path) = std::str::from_utf8(unsafe { std::slice::from_raw_parts(path, path_len) }) else {
            return crate::capi::refuse("frame box: the path is not UTF-8");
        };
        let given = if n == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(fields, n) } };
        let (mut held, mut left_out) = (Vec::new(), Vec::new());
        for field in given {
            if field.data.is_null() {
                left_out.push(field.varid as usize);
            } else {
                let data = unsafe { std::slice::from_raw_parts(field.data, field.nbytes as usize) };
                held.push(BoxField { varid: field.varid as usize, data });
            }
        }
        let path = Path::new(path);
        let existed = path.exists();
        match write(path, &schema, &held, &left_out, threads) {
            Ok(bytes) => bytes as i64,
            Err(error) => {
                if !existed {
                    let _ = std::fs::remove_file(path);
                }
                crate::capi::refuse(&error.to_string())
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{AttrValue, NcFormat, NcType};

    fn schema() -> Schema {
        let mut schema = Schema::new(NcFormat::Offset64);
        let time = schema.def_dim("Time", 0, true).unwrap();
        let len = schema.def_dim("DateStrLen", 19, false).unwrap();
        let y = schema.def_dim("south_north", 700, false).unwrap();
        let x = schema.def_dim("west_east", 900, false).unwrap();
        schema.put_global_attr("GPUWM_FRAME_BOX", AttrValue::Text("t".into())).unwrap();
        schema.def_var("Times", NcType::Char, &[time, len]).unwrap();
        schema.def_var("T2", NcType::Float, &[time, y, x]).unwrap();
        schema.def_var("U10", NcType::Float, &[time, y, x]).unwrap();
        schema.def_var("ITIMESTEP", NcType::Int, &[time]).unwrap();
        schema
    }

    /// The same schema and values through the ordinary writer give the same bytes, whatever the thread count.
    #[test]
    fn a_full_box_is_the_file_the_classic_writer_writes() {
        let folder = std::env::temp_dir().join(format!("frame-box-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let t2: Vec<f32> = (0..630_000).map(|i| 250.0 + i as f32 * 0.001).collect();
        let u10: Vec<f32> = (0..630_000).map(|i| if i % 977 == 0 { f32::NAN } else { -(i as f32) }).collect();
        let raw = |v: &[f32]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
        let (raw_t2, raw_u10) = (raw(&t2), raw(&u10));
        let step = 7i32.to_ne_bytes();
        let times = b"2026-12-29_00:00:00";
        let plain = folder.join("plain");
        let mut writer = crate::NcWriter::create(&plain, schema()).unwrap();
        writer.write_record(0, 0, crate::VarData::Char(times)).unwrap();
        writer.write_record(0, 1, crate::VarData::F32(&t2)).unwrap();
        writer.write_record(0, 2, crate::VarData::F32(&u10)).unwrap();
        writer.write_record(0, 3, crate::VarData::I32(&[7])).unwrap();
        writer.finish().unwrap();
        for threads in [1, 5] {
            let path = folder.join(format!("box-{threads}"));
            let fields = [(0, &times[..]), (1, &raw_t2), (2, &raw_u10), (3, &step)]
                .map(|(varid, data)| BoxField { varid, data });
            assert_eq!(write(&path, &schema(), &fields, &[], threads).unwrap(), 19 + 2 * 2_520_000 + 4);
            assert!(std::fs::read(&path).unwrap() == std::fs::read(&plain).unwrap());
            // Written once: a second box never lands on the first.
            assert!(write(&path, &schema(), &fields, &[], threads).is_err());
        }
        let holed = folder.join("holed");
        let fields = [(0, &times[..]), (1, &raw_t2[..]), (3, &step)].map(|(varid, data)| BoxField { varid, data });
        assert!(write(&holed, &schema(), &fields, &[], 2).unwrap_err().to_string().contains("U10"));
        write(&holed, &schema(), &fields, &[2], 2).unwrap();
        let (a, b) = (std::fs::read(&holed).unwrap(), std::fs::read(&plain).unwrap());
        assert_eq!(a.len(), b.len());
        assert_ne!(a, b);
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
