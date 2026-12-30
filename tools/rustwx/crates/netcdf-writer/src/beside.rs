//! Small files written beside the thread that steps: a record that each step replaces, and a log that each step adds to.
//!
//! Replacing or lengthening a file waits for the file system's journal, and while a history frame goes to the disk the
//! journal is busy: the thread that steps stood seconds in it with the card idle. It now hands its bytes over and goes on;
//! a thread of this library does the writing. Of a record only the newest text is written; of a log every byte, in order.

use crate::npz::{io, path_of, slice};
use crate::read::capi::{fail, guarded};
use crate::read::ReadError;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// What is handed over and what became of it.
#[derive(Default)]
struct Turn {
    bytes: Vec<u8>,
    waiting: bool,
    busy: bool,
    held: bool,
    ends: bool,
    failed: Option<String>,
    written: u64,
    passed: u64,
}

impl Turn {
    fn idle(&self) -> bool {
        !self.waiting && !self.busy
    }
}

struct Shared {
    turn: Mutex<Turn>,
    changed: Condvar,
}

impl Shared {
    fn turn(&self) -> MutexGuard<'_, Turn> {
        self.turn.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
    fn wait<'a>(&self, turn: MutexGuard<'a, Turn>) -> MutexGuard<'a, Turn> {
        self.changed.wait(turn).unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

enum Way {
    /// The whole file is replaced by way of a new one beside it.
    Replaced { path: PathBuf },
    /// Bytes are added at the end.
    Lengthened { path: PathBuf, file: File },
}

/// Sets the new files of this process apart.
static COUNT: AtomicU64 = AtomicU64::new(1);

fn put_in_place(path: &Path, temp: &Path, bytes: &[u8]) -> std::io::Result<()> {
    std::fs::write(temp, bytes)?;
    // A reader on Windows that has the old file open refuses the replacement for as long as it reads.
    let mut pause = 10;
    loop {
        match std::fs::rename(temp, path) {
            Err(e) if cfg!(windows) && matches!(e.raw_os_error(), Some(5 | 32)) && pause <= 160 => {
                std::thread::sleep(Duration::from_millis(pause));
                pause *= 2;
            }
            other => return other,
        }
    }
}

impl Way {
    fn write(&mut self, bytes: &[u8]) -> Result<(), ReadError> {
        match self {
            Way::Replaced { path } => {
                let mut name = path.file_name().unwrap_or_default().to_os_string();
                name.push(format!(".tmp.{}.n{}", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed)));
                let temp = path.with_file_name(name);
                put_in_place(path, &temp, bytes).map_err(|e| {
                    let _ = std::fs::remove_file(&temp);
                    io(&format!("cannot replace {}", path.display()), e)
                })
            }
            Way::Lengthened { path, file } => {
                file.write_all(bytes).map_err(|e| io(&format!("cannot write {}", path.display()), e))
            }
        }
    }
}

/// One file and the thread that writes it.
pub struct Beside {
    shared: Arc<Shared>,
    adds: bool,
}

fn work(shared: &Shared, mut way: Way) {
    loop {
        let mut turn = shared.turn();
        while (!turn.waiting && !turn.ends) || turn.held {
            turn = shared.wait(turn);
        }
        if !turn.waiting {
            return;
        }
        let bytes = std::mem::take(&mut turn.bytes);
        (turn.waiting, turn.busy) = (false, true);
        drop(turn);
        let done = way.write(&bytes);
        let mut turn = shared.turn();
        turn.busy = false;
        match done {
            Ok(()) => turn.written += 1,
            Err(e) => turn.failed = Some(e.to_string()),
        }
        shared.changed.notify_all();
    }
}

impl Beside {
    fn begin(path: PathBuf, adds: bool) -> std::io::Result<Beside> {
        Self::with(if adds {
            Way::Lengthened { file: OpenOptions::new().append(true).create(true).open(&path)?, path }
        } else {
            Way::Replaced { path }
        }, adds)
    }

    fn with(way: Way, adds: bool) -> std::io::Result<Beside> {
        let shared = Arc::new(Shared { turn: Mutex::default(), changed: Condvar::new() });
        let own = shared.clone();
        std::thread::Builder::new().name("gpuwm-beside".into()).spawn(move || work(&own, way))?;
        Ok(Beside { shared, adds })
    }

    /// The failure of an earlier write, once.
    fn failure(turn: &mut Turn) -> Result<(), ReadError> {
        turn.failed.take().map_or(Ok(()), |text| Err(ReadError::Io(text)))
    }

    /// Hand `bytes` over. When the writer is not behind it gets `patience` to finish: on a quiet disk they are in the
    /// file when this returns.
    fn put(&self, bytes: &[u8], patience: Duration) -> Result<(), ReadError> {
        let mut turn = self.shared.turn();
        Self::failure(&mut turn)?;
        let behind = turn.busy || turn.held;
        if self.adds {
            turn.bytes.extend_from_slice(bytes);
        } else {
            turn.passed += u64::from(turn.waiting);
            turn.bytes = bytes.to_vec();
        }
        turn.waiting = true;
        self.shared.changed.notify_all();
        if !behind && !patience.is_zero() {
            let waited = self.shared.changed.wait_timeout_while(turn, patience, |turn| !turn.idle());
            turn = waited.unwrap_or_else(|poisoned| poisoned.into_inner()).0;
            Self::failure(&mut turn)?;
        }
        Ok(())
    }

    /// Wait until everything handed over is written, `limit` at most when one is given.
    fn settle(&self, limit: Option<Duration>) -> Result<(), ReadError> {
        let begun = Instant::now();
        let mut turn = self.shared.turn();
        while !turn.idle() {
            let left = limit.map_or(Duration::from_secs(3600), |limit| limit.saturating_sub(begun.elapsed()));
            if left.is_zero() {
                return Err(ReadError::Io("the disk did not take the last lines in time".into()));
            }
            turn = self.shared.changed.wait_timeout(turn, left).unwrap_or_else(|poisoned| poisoned.into_inner()).0;
        }
        Self::failure(&mut turn)
    }
}

impl Drop for Beside {
    /// The writer finishes what it was handed and ends; nobody waits for it.
    fn drop(&mut self) {
        let mut turn = self.shared.turn();
        (turn.ends, turn.held) = (true, false);
        self.shared.changed.notify_all();
    }
}

fn answer(result: Result<(), ReadError>) -> i32 {
    result.map_or_else(|e| fail(&e), |()| 0)
}

/// Begin a file written beside the caller: replaced whole each time (`adds` 0), or lengthened (1).
///
/// # Safety
/// `path` must hold `path_len` bytes and `out` one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_beside_begin(path: *const u8, path_len: usize, adds: i32, out: *mut *mut Beside) -> i32 {
    guarded(|| {
        let path = path_of(slice(path, path_len as u64));
        match Beside::begin(path.clone(), adds != 0) {
            Ok(one) => {
                unsafe { *out = Box::into_raw(Box::new(one)) };
                0
            }
            Err(e) => fail(&io(&format!("cannot open {}", path.display()), e)),
        }
    })
}

/// A log written beside the caller through a file it has open, such as its standard output: the bytes go where that file
/// stands, and whoever shares it writes on behind them.
///
/// # Safety
/// `handle` must be an open file (a descriptor, on Windows a `HANDLE`) and `out` hold one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_beside_on(handle: i64, out: *mut *mut Beside) -> i32 {
    guarded(|| {
        #[cfg(unix)]
        let own = unsafe { std::os::fd::BorrowedFd::borrow_raw(handle as i32) }.try_clone_to_owned();
        #[cfg(windows)]
        let own = unsafe { std::os::windows::io::BorrowedHandle::borrow_raw(handle as isize as *mut _) }.try_clone_to_owned();
        let path = PathBuf::from("the open file");
        match own.and_then(|own| Beside::with(Way::Lengthened { path, file: File::from(own) }, true)) {
            Ok(one) => {
                unsafe { *out = Box::into_raw(Box::new(one)) };
                0
            }
            Err(e) => fail(&io("cannot write to the open file", e)),
        }
    })
}

/// Hand bytes over; at most `patience` microseconds are waited for them, and none when the writer is behind.
///
/// # Safety
/// `file` must come from [`gpuwm_beside_begin`] and `data` hold `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_beside_put(file: *const Beside, data: *const u8, len: u64, patience: u64) -> i32 {
    guarded(|| answer(unsafe { &*file }.put(slice(data, len), Duration::from_micros(patience))))
}

/// Wait until everything handed over is in the file; `limit` microseconds at most, 0 for as long as it takes.
///
/// # Safety
/// `file` must come from [`gpuwm_beside_begin`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_beside_settle(file: *const Beside, limit: u64) -> i32 {
    guarded(|| answer(unsafe { &*file }.settle((limit > 0).then(|| Duration::from_micros(limit)))))
}

/// `counts` takes how many texts were written and how many were passed over; with `hold` 1 the writer stands still, as
/// on a disk that does not answer, until a call with 0 (-1: as it is).
///
/// # Safety
/// `file` must come from [`gpuwm_beside_begin`] and `counts` have room for two values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_beside_counts(file: *const Beside, hold: i32, counts: *mut u64) -> i32 {
    guarded(|| {
        let shared = &unsafe { &*file }.shared;
        let mut turn = shared.turn();
        if hold >= 0 {
            turn.held = hold == 1;
            shared.changed.notify_all();
        }
        unsafe { (*counts, *counts.add(1)) = (turn.written, turn.passed) };
        0
    })
}

/// Let the file go; what was handed over is still written, and nobody waits for it.
///
/// # Safety
/// `file` must come from [`gpuwm_beside_begin`] and is gone after this.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_beside_end(file: *mut Beside) {
    if !file.is_null() {
        drop(unsafe { Box::from_raw(file) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("gpuwm-beside-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn hold(file: &Beside, held: bool) {
        file.shared.turn().held = held;
        file.shared.changed.notify_all();
    }

    #[test]
    fn a_record_on_a_slow_disk_costs_no_step_and_the_newest_wins() {
        let folder = folder("record");
        let path = folder.join("record.json");
        let file = Beside::begin(path.clone(), false).unwrap();
        file.put(b"first", Duration::from_secs(20)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"first");
        hold(&file, true);
        let start = Instant::now();
        for step in 0..200 {
            file.put(format!("step {step}").as_bytes(), Duration::from_secs(20)).unwrap();
        }
        assert!(start.elapsed() < Duration::from_secs(5));
        assert_eq!(std::fs::read(&path).unwrap(), b"first");
        assert!(file.settle(Some(Duration::from_millis(5))).is_err());
        hold(&file, false);
        file.put(b"the end", Duration::ZERO).unwrap();
        file.settle(None).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"the end");
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1);
        let turn = file.shared.turn();
        assert_eq!(turn.written + turn.passed, 202);
        assert!(turn.written <= 3);
        drop(turn);
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_log_keeps_every_line_in_order() {
        let folder = folder("log");
        let path = folder.join("log.jsonl");
        std::fs::write(&path, "0\n").unwrap();
        let file = Beside::begin(path.clone(), true).unwrap();
        for line in 1..500 {
            hold(&file, line % 7 != 0);
            file.put(format!("{line}\n").as_bytes(), Duration::ZERO).unwrap();
        }
        hold(&file, false);
        file.settle(None).unwrap();
        let wanted: String = (0..500).map(|line| format!("{line}\n")).collect();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), wanted);
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_log_on_an_open_file_goes_on_where_the_file_stands() {
        #[cfg(unix)]
        use std::os::fd::AsRawFd as _;
        #[cfg(windows)]
        use std::os::windows::io::AsRawHandle as _;
        let folder = folder("open");
        let path = folder.join("out.log");
        let mut own = File::create(&path).unwrap();
        own.write_all(b"before\n").unwrap();
        #[cfg(unix)]
        let handle = i64::from(own.as_raw_fd());
        #[cfg(windows)]
        let handle = own.as_raw_handle() as i64;
        let mut out = std::ptr::null_mut();
        assert_eq!(unsafe { gpuwm_beside_on(handle, &mut out) }, 0);
        assert_eq!(unsafe { gpuwm_beside_put(out, b"beside\n".as_ptr(), 7, 0) }, 0);
        assert_eq!(unsafe { gpuwm_beside_settle(out, 0) }, 0);
        own.write_all(b"behind\n").unwrap();
        unsafe { gpuwm_beside_end(out) };
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "before\nbeside\nbehind\n");
        drop(own);
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_failure_comes_back_once_with_its_file() {
        let folder = folder("failure");
        let path = folder.join("record.json");
        std::fs::create_dir(&path).unwrap();
        let file = Beside::begin(path, false).unwrap();
        let said = file.put(b"text", Duration::from_secs(20)).unwrap_err().to_string();
        assert!(said.contains("record.json") && said.contains("os error"), "{said}");
        file.settle(None).unwrap();
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1);
        std::fs::remove_dir_all(folder).unwrap();
    }
}
