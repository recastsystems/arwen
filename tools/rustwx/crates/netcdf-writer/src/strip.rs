//! The records of a parent strip (`gpuwm/parent_strip.py`): each written once into the growing file and once into the
//! finished one, and many carried from one file into the other on all cores.
//!
//! The growing file has a header of 48 bytes before each record, so that a reader finds the whole ones after a stop; the
//! finished file has the records one after another and its index behind them. It used to be made of the growing one after
//! the last step, record by record on one thread, with the card held meanwhile: 70 s for a strip of 5.4 GB.

use crate::npz::{cores, io, slice};
use crate::open::{borrowed, read_at, write_at};
use crate::read::capi::{fail, guarded};
use crate::read::{ReadError, Result};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Step, length and SHA-256 before each record of a growing file.
const HEAD: u64 = 48;

/// One record: its step, where it lies in the source, its length and its SHA-256.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct StripRecord {
    step: u64,
    at: u64,
    len: u64,
    sum: [u8; 32],
}

fn head(step: u64, len: u64, sum: &[u8]) -> [u8; HEAD as usize] {
    let mut out = [0; HEAD as usize];
    out[..8].copy_from_slice(&step.to_le_bytes());
    out[8..16].copy_from_slice(&len.to_le_bytes());
    out[16..].copy_from_slice(sum);
    out
}

/// Check every record against its SHA-256 and, with a destination, write it there, from `start` on, in order and without a
/// gap (`growing`: each behind its header). The first bad record in order is the one named.
fn carry(from: &File, records: &[StripRecord], to: Option<(&File, u64, bool)>, workers: usize) -> Result<()> {
    let mut place = Vec::with_capacity(records.len());
    let mut at = to.map_or(0, |(_, start, _)| start);
    for record in records {
        place.push(at);
        at += record.len + if matches!(to, Some((_, _, true))) { HEAD } else { 0 };
    }
    let (next, first) = (AtomicUsize::new(0), Mutex::new(None::<(usize, ReadError)>));
    let one = |i: usize, buffer: &mut Vec<u8>| -> Result<()> {
        let record = &records[i];
        let bad = || ReadError::Damaged(format!("corrupt parent strip record at step {}", record.step));
        buffer.resize(usize::try_from(record.len).map_err(|_| bad())?, 0);
        let got = read_at(from, buffer, record.at).map_err(|e| io("cannot read the parent strip", e))?;
        if got < buffer.len()
            || Sha256::digest(&buffer[..]).as_slice() != record.sum
        {
            return Err(bad());
        }
        let Some((file, _, growing)) = to else { return Ok(()) };
        let mut at = place[i];
        (|| {
            if growing {
                write_at(file, &head(record.step, record.len, &record.sum), at)?;
                at += HEAD;
            }
            write_at(file, buffer, at)
        })()
        .map_err(|e| io("cannot write the parent strip", e))
    };
    let work = || {
        let mut buffer = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= records.len() {
                return;
            }
            if let Err(e) = one(i, &mut buffer) {
                let mut first = first.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                if first.as_ref().is_none_or(|(before, _)| i < *before) {
                    *first = Some((i, e));
                }
                next.store(records.len(), Ordering::Relaxed);
                return;
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..cores(workers).min(records.len()) {
            scope.spawn(work);
        }
        work();
    });
    first.into_inner().unwrap_or_else(|poisoned| poisoned.into_inner()).map_or(Ok(()), |(_, e)| Err(e))
}

/// Add one record: into the growing file `live` at `live_at` behind its header and, when `part` is not negative, into the
/// file in its finished form at `part_at`. `sum` takes the record's SHA-256. A finished file that cannot take it (a full
/// disk) is no failure of the run: `lost` is set to 1 and the growing file has the record.
///
/// # Safety
/// `live` and `part` must be open files (descriptors, on Windows handles), `data` hold `len` bytes, `sum` 32, `lost` one
/// number.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_strip_add(
    live: i64,
    live_at: u64,
    part: i64,
    part_at: u64,
    step: u64,
    data: *const u8,
    len: u64,
    sum: *mut u8,
    lost: *mut i32,
) -> i32 {
    guarded(|| {
        let bytes = slice(data, len);
        let digest = Sha256::digest(bytes);
        let live = borrowed(live);
        let done = write_at(&live, &head(step, len, &digest), live_at).and_then(|()| write_at(&live, bytes, live_at + HEAD));
        if let Err(e) = done {
            return fail(&io("cannot write the parent strip", e));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(digest.as_ptr(), sum, 32);
            *lost = i32::from(part >= 0 && write_at(&borrowed(part), bytes, part_at).is_err());
        }
        0
    })
}

/// Check `n` records of the open file `from` against their SHA-256 and, when `to` is not negative, write them into it from
/// `start` on, one after another; with `growing` 1 each behind its header. `workers` 0 means all cores, at most 16.
///
/// # Safety
/// `from` and `to` must be open files and `records` hold `n` records.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_strip_carry(
    from: i64,
    records: *const StripRecord,
    n: usize,
    to: i64,
    start: u64,
    growing: i32,
    workers: usize,
) -> i32 {
    guarded(|| {
        let records = if n == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(records, n) } };
        let target = (to >= 0).then(|| borrowed(to));
        let to = target.as_ref().map(|file| (&**file, start, growing != 0));
        carry(&borrowed(from), records, to, workers).map_or_else(|e| fail(&e), |()| 0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(name: &str) -> (std::path::PathBuf, File) {
        let path = std::env::temp_dir().join(format!("gpuwm-strip-{name}-{}", std::process::id()));
        let file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&path).unwrap();
        (path, file)
    }

    #[cfg(unix)]
    fn handle(file: &File) -> i64 {
        i64::from(std::os::fd::AsRawFd::as_raw_fd(file))
    }
    #[cfg(windows)]
    fn handle(file: &File) -> i64 {
        std::os::windows::io::AsRawHandle::as_raw_handle(file) as i64
    }

    #[test]
    fn records_go_into_both_files_and_are_carried_from_one_to_the_other() {
        let ((live_path, live), (part_path, part), (other_path, other)) = (file("live"), file("part"), file("other"));
        let (mut live_at, mut part_at, mut records) = (7, 0, Vec::new());
        for step in 0..40u64 {
            let data: Vec<u8> = (0..1000 + step * 77).map(|i| (i * (step + 3)) as u8).collect();
            let (mut sum, mut lost) = ([0; 32], 9);
            let (from, to) = (handle(&live), handle(&part));
            let len = data.len() as u64;
            let code = unsafe {
                gpuwm_strip_add(from, live_at, to, part_at, step, data.as_ptr(), len, sum.as_mut_ptr(), &mut lost)
            };
            assert_eq!((code, lost), (0, 0));
            assert_eq!(sum.as_slice(), Sha256::digest(&data).as_slice());
            records.push(StripRecord { step, at: live_at + HEAD, len, sum });
            live_at += HEAD + len;
            part_at += len;
        }
        for workers in [1, 5] {
            other.set_len(0).unwrap();
            carry(&live, &records, Some((&other, 0, false)), workers).unwrap();
            assert_eq!(std::fs::read(&other_path).unwrap(), std::fs::read(&part_path).unwrap());
            other.set_len(0).unwrap();
            write_at(&other, &[0; 7], 0).unwrap();
            carry(&live, &records, Some((&other, 7, true)), workers).unwrap();
            assert_eq!(std::fs::read(&other_path).unwrap(), std::fs::read(&live_path).unwrap());
        }
        for step in [31, 12] {
            write_at(&live, &[255, 254], records[step].at + 5).unwrap();
        }
        let said = carry(&live, &records, None, 1).unwrap_err().to_string();
        assert!(said.contains("corrupt parent strip record at step 12"), "{said}");
        live.set_len(records[3].at + 1).unwrap();
        let said = carry(&live, &records[..4], None, 4).unwrap_err().to_string();
        assert!(said.contains("step 3"), "{said}");
        for path in [live_path, part_path, other_path] {
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    #[cfg(unix)]
    fn a_finished_file_that_takes_nothing_is_no_failure() {
        let (path, live) = file("lost");
        let closed_to_writing = File::open(&path).unwrap();
        let (mut sum, mut lost) = ([0; 32], 0);
        let to = handle(&closed_to_writing);
        let code = unsafe { gpuwm_strip_add(handle(&live), 0, to, 0, 1, b"abc".as_ptr(), 3, sum.as_mut_ptr(), &mut lost) };
        assert_eq!((code, lost), (0, 1));
        assert_eq!(std::fs::read(&path).unwrap().len(), 51);
        let code = unsafe { gpuwm_strip_add(to, 0, -1, 0, 1, b"abc".as_ptr(), 3, sum.as_mut_ptr(), &mut lost) };
        assert_eq!(code, 5);
        std::fs::remove_file(path).unwrap();
    }
}
