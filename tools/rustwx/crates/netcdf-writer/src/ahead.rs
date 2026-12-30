//! Many files read, digested and looked through beside the caller.
//!
//! A forecast's start checks the SHA-256 of header folders, of the compiler's library and of its lookup tables. The caller
//! hands over the list and goes on; threads of this library do the reading and the counting, and the caller takes each
//! file's answer when it needs it. Of a file it may ask for the bytes too, for the SHA-256 of parts of them (the arrays a
//! table file holds) with whether every 64-bit number there is finite, and for which of some short texts occur in it.

use crate::npz::{cores, io, path_of, slice, FilePiece};
use crate::read::capi::{fail, guarded};
use crate::read::{ReadError, Result};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

/// Bytes read at a time where the file is not kept.
const BLOCK: usize = 1 << 20;

struct Want {
    path: PathBuf,
    keep: bool,
    parts: Vec<(u64, u64)>,
}

/// What became of one file.
#[derive(Default)]
struct Found {
    sum: [u8; 32],
    len: u64,
    marks: u64,
    bytes: Option<Arc<Vec<u8>>>,
    parts: Vec<([u8; 32], bool)>,
    left: usize,
    failed: Option<ReadError>,
}

enum Task {
    Whole(usize),
    Part(usize, usize, Arc<Vec<u8>>),
}

struct Turn {
    tasks: VecDeque<Task>,
    /// Files whose parts are not in `tasks` yet.
    unread: usize,
    found: Vec<Found>,
    ends: bool,
}

struct Shared {
    wants: Vec<Want>,
    marks: Vec<Vec<u8>>,
    turn: Mutex<Turn>,
    changed: Condvar,
}

/// The files of one request and the threads that work on them.
pub struct Files {
    shared: Arc<Shared>,
}

/// Which of `marks` (64 at most) occur in the bytes given piece by piece.
struct Looking<'a> {
    marks: &'a [Vec<u8>],
    first: [bool; 256],
    longest: usize,
    tail: Vec<u8>,
    seen: u64,
}

impl<'a> Looking<'a> {
    fn new(marks: &'a [Vec<u8>]) -> Self {
        let mut first = [false; 256];
        marks.iter().for_each(|mark| first[mark[0] as usize] = true);
        Looking { marks, first, longest: marks.iter().map(Vec::len).max().unwrap_or(0), tail: Vec::new(), seen: 0 }
    }

    fn scan(&mut self, bytes: &[u8]) {
        for (at, byte) in bytes.iter().enumerate() {
            if self.first[*byte as usize] {
                for (k, mark) in self.marks.iter().enumerate() {
                    if bytes[at..].starts_with(mark) {
                        self.seen |= 1 << k;
                    }
                }
            }
        }
    }

    fn more(&mut self, bytes: &[u8]) {
        if self.marks.is_empty() {
            return;
        }
        if !self.tail.is_empty() {
            // A text that begins in the piece before and ends in this one.
            let mut seam = std::mem::take(&mut self.tail);
            seam.extend_from_slice(&bytes[..bytes.len().min(self.longest - 1)]);
            self.scan(&seam);
            self.tail = seam;
        }
        self.scan(bytes);
        self.tail.extend_from_slice(&bytes[bytes.len().saturating_sub(self.longest - 1)..]);
        let spare = self.tail.len().saturating_sub(self.longest - 1);
        self.tail.drain(..spare);
    }
}

fn finite(bytes: &[u8]) -> bool {
    const TOP: u64 = 0x7ff0_0000_0000_0000;
    bytes.chunks(8 * 512).all(|run| {
        !run.chunks_exact(8).fold(false, |bad, word| bad | (u64::from_le_bytes(word.try_into().unwrap()) & TOP == TOP))
    })
}

impl Shared {
    fn turn(&self) -> MutexGuard<'_, Turn> {
        self.turn.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The whole file: its bytes where they are kept, its SHA-256 and the texts in it.
    fn whole(&self, k: usize) -> Result<Found> {
        let want = &self.wants[k];
        let wrong = |doing: &str, e: std::io::Error| match e.kind() {
            std::io::ErrorKind::NotFound => ReadError::Missing(format!("no such file: {}", want.path.display())),
            _ => io(&format!("cannot {doing} {}", want.path.display()), e),
        };
        let mut file = File::open(&want.path).map_err(|e| wrong("open", e))?;
        let room = file.metadata().map_or(0, |m| m.len() as usize) + 1;
        let (mut sum, mut looking, mut found) = (Sha256::new(), Looking::new(&self.marks), Found::default());
        if want.keep {
            let mut bytes = Vec::with_capacity(room);
            file.read_to_end(&mut bytes).map_err(|e| wrong("read", e))?;
            let (len, bytes) = (bytes.len() as u64, Arc::new(bytes));
            if want.parts.iter().any(|(at, size)| at.checked_add(*size).is_none_or(|end| end > len)) {
                return Err(ReadError::Damaged(format!("{} is cut off at {len} bytes", want.path.display())));
            }
            let mut turn = self.turn();
            for part in (0..want.parts.len()).rev() {
                turn.tasks.push_front(Task::Part(k, part, bytes.clone()));
            }
            turn.unread = turn.unread.saturating_sub(1);
            drop(turn);
            self.changed.notify_all();
            sum.update(&bytes[..]);
            looking.more(&bytes);
            (found.len, found.bytes) = (len, Some(bytes));
        } else {
            let mut block = vec![0u8; room.clamp(1 << 12, BLOCK)];
            loop {
                match file.read(&mut block) {
                    Ok(0) => break,
                    Ok(n) => {
                        sum.update(&block[..n]);
                        looking.more(&block[..n]);
                        found.len += n as u64;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(e) => return Err(wrong("read", e)),
                }
            }
        }
        (found.sum, found.marks) = (sum.finalize().into(), looking.seen);
        Ok(found)
    }

    fn work(&self) {
        loop {
            let mut turn = self.turn();
            let task = loop {
                if turn.ends {
                    return;
                }
                if let Some(task) = turn.tasks.pop_front() {
                    break task;
                }
                if turn.unread == 0 {
                    return;
                }
                turn = self.changed.wait(turn).unwrap_or_else(|poisoned| poisoned.into_inner());
            };
            drop(turn);
            match task {
                Task::Whole(k) => {
                    let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.whole(k)))
                        .unwrap_or_else(|_| Err(ReadError::Io(format!("cannot read {}", self.wants[k].path.display()))));
                    let mut turn = self.turn();
                    match done {
                        Ok(found) => {
                            // `whole` counted a kept file off itself, before its parts went out.
                            turn.unread -= usize::from(found.bytes.is_none());
                            let own = &mut turn.found[k];
                            (own.sum, own.len, own.marks, own.bytes) = (found.sum, found.len, found.marks, found.bytes);
                            own.left = own.left.saturating_sub(1);
                        }
                        Err(e) => {
                            // Nothing of it went out: a kept file fails before that.
                            turn.unread = turn.unread.saturating_sub(1);
                            (turn.found[k].failed, turn.found[k].left) = (Some(e), 0);
                        }
                    }
                }
                Task::Part(k, part, bytes) => {
                    let (at, size) = self.wants[k].parts[part];
                    let piece = &bytes[at as usize..(at + size) as usize];
                    let answer = (Sha256::digest(piece).into(), finite(piece));
                    drop(bytes);
                    let own = &mut self.turn().found[k];
                    own.parts[part] = answer;
                    own.left = own.left.saturating_sub(1);
                }
            }
            self.changed.notify_all();
        }
    }
}

impl Files {
    fn begin(wants: Vec<Want>, marks: Vec<Vec<u8>>, threads: usize) -> std::io::Result<Files> {
        let n = wants.len();
        let most = n + wants.iter().map(|want| want.parts.len()).sum::<usize>();
        let found = wants
            .iter()
            .map(|want| Found { left: 1 + want.parts.len(), parts: vec![([0; 32], false); want.parts.len()], ..Found::default() })
            .collect();
        let turn = Mutex::new(Turn { tasks: (0..n).map(Task::Whole).collect(), unread: n, found, ends: false });
        let files = Files { shared: Arc::new(Shared { wants, marks, turn, changed: Condvar::new() }) };
        for one in 0..cores(threads).min(most) {
            let own = files.shared.clone();
            let started = std::thread::Builder::new().name("gpuwm-files".into()).spawn(move || own.work());
            // One thread does the work as well, only later.
            if one == 0 {
                started?;
            }
        }
        Ok(files)
    }

    /// Wait for file `k`, then look at what became of it.
    fn wait<T>(&self, k: usize, look: impl FnOnce(&Found) -> T) -> Result<T> {
        let mut turn = self.shared.turn();
        while turn.found.get(k).is_some_and(|found| found.left > 0) {
            turn = self.shared.changed.wait(turn).unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        match turn.found.get(k) {
            None => Err(ReadError::Usage(format!("no file {k} in this request"))),
            Some(Found { failed: Some(e), .. }) => Err(match e {
                ReadError::Missing(text) => ReadError::Missing(text.clone()),
                ReadError::Damaged(text) => ReadError::Damaged(text.clone()),
                other => ReadError::Io(other.to_string()),
            }),
            Some(found) => Ok(look(found)),
        }
    }
}

impl Drop for Files {
    /// The threads end after the file they are in; nobody waits for them.
    fn drop(&mut self) {
        self.shared.turn().ends = true;
        self.shared.changed.notify_all();
    }
}

/// One file of a request: `keep` 1 for its bytes too, `parts` the (from, length) pairs to digest by themselves (they need
/// `keep`).
#[repr(C)]
pub struct AheadFile {
    pub path: *const u8,
    pub path_len: u64,
    pub parts: *const [u64; 2],
    pub parts_len: u64,
    pub keep: u64,
}

/// What a file held: `bytes` lie there until the request ends (null where they were not kept), `marks` has a bit for each
/// text that occurs.
#[repr(C)]
pub struct AheadRow {
    pub sum: [u8; 32],
    pub len: u64,
    pub bytes: *const u8,
    pub marks: u64,
}

/// Begin to read `n` files on `threads` threads (0: every core, 16 at most) and return at once.
///
/// # Safety
/// `files` must hold `n` entries, `marks` `n_marks` texts and `out` one pointer; none of them is read after the return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_files_begin(
    files: *const AheadFile,
    n: usize,
    marks: *const FilePiece,
    n_marks: usize,
    threads: usize,
    out: *mut *mut Files,
) -> i32 {
    guarded(|| {
        let given = if n == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(files, n) } };
        let texts = if n_marks == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(marks, n_marks) } };
        let marks: Vec<Vec<u8>> = texts.iter().map(|text| slice(text.data, text.len).to_vec()).collect();
        if marks.len() > 64 || marks.iter().any(Vec::is_empty) {
            return fail(&ReadError::Usage("64 texts at most, and none of them empty".into()));
        }
        let wants: Vec<Want> = given
            .iter()
            .map(|file| Want {
                path: path_of(slice(file.path, file.path_len)),
                keep: file.keep != 0,
                parts: match file.parts_len {
                    0 => Vec::new(),
                    len => unsafe { std::slice::from_raw_parts(file.parts, len as usize) }.iter().map(|p| (p[0], p[1])).collect(),
                },
            })
            .collect();
        if wants.iter().any(|want| !want.keep && !want.parts.is_empty()) {
            return fail(&ReadError::Usage("parts are digested of a kept file only".into()));
        }
        match Files::begin(wants, marks, threads) {
            Ok(one) => {
                unsafe { *out = Box::into_raw(Box::new(one)) };
                0
            }
            Err(e) => fail(&io("cannot begin a thread", e)),
        }
    })
}

/// Wait for file `k` and all its parts: `row` takes what it held, `sums` 32 bytes and `finite` one byte for each part.
///
/// # Safety
/// `files` must come from [`gpuwm_files_begin`]; `row`, `sums` and `finite` must have room for the answer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_files_wait(files: *const Files, k: usize, row: *mut AheadRow, sums: *mut u8, finite: *mut u8) -> i32 {
    guarded(|| {
        let looked = unsafe { &*files }.wait(k, |found| {
            unsafe {
                *row = AheadRow {
                    sum: found.sum,
                    len: found.len,
                    bytes: found.bytes.as_ref().map_or(std::ptr::null(), |bytes| bytes.as_ptr()),
                    marks: found.marks,
                };
                for (part, (sum, good)) in found.parts.iter().enumerate() {
                    std::ptr::copy_nonoverlapping(sum.as_ptr(), sums.add(32 * part), 32);
                    *finite.add(part) = u8::from(*good);
                }
            }
        });
        looked.map_or_else(|e| fail(&e), |()| 0)
    })
}

/// Wait for all `n` files: 32 bytes a file into `sums`, and the texts that occur in each into `marks`.  The first file
/// that could not be read ends it.
///
/// # Safety
/// `files` must come from [`gpuwm_files_begin`] with `n` files; `sums` and `marks` must have room for the answers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_files_sums(files: *const Files, n: usize, sums: *mut u8, marks: *mut u64) -> i32 {
    guarded(|| {
        let done = (0..n).try_for_each(|k| {
            unsafe { &*files }.wait(k, |found| unsafe {
                std::ptr::copy_nonoverlapping(found.sum.as_ptr(), sums.add(32 * k), 32);
                *marks.add(k) = found.marks;
            })
        });
        done.map_or_else(|e| fail(&e), |()| 0)
    })
}

/// Let a request go, and the bytes it kept; files not begun yet are not read any more.
///
/// # Safety
/// `files` must come from [`gpuwm_files_begin`]; neither it nor the bytes are there after this.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_files_end(files: *mut Files) {
    if !files.is_null() {
        drop(unsafe { Box::from_raw(files) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("gpuwm-ahead-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn want(path: &std::path::Path, keep: bool, parts: &[(u64, u64)]) -> Want {
        Want { path: path.to_path_buf(), keep, parts: parts.to_vec() }
    }

    #[test]
    fn many_files_give_their_sums_their_parts_and_the_texts_in_them() {
        let folder = folder("many");
        let mut wants = Vec::new();
        for k in 0..300usize {
            let path = folder.join(format!("{k}.h"));
            std::fs::write(&path, format!("{k}").repeat(k + 1)).unwrap();
            wants.push(want(&path, k % 2 == 0, &[]));
        }
        // A text across the seam of two blocks, and at the very end.
        let long = folder.join("long");
        let mut bytes = vec![b'.'; 3 * BLOCK];
        bytes[BLOCK - 2..BLOCK + 2].copy_from_slice(b"\"../");
        let end = bytes.len();
        bytes[end - 2..].copy_from_slice(b"</");
        std::fs::write(&long, &bytes).unwrap();
        wants.push(want(&long, false, &[]));
        let numbers = folder.join("numbers");
        let mut table: Vec<u8> = (0..4000).flat_map(|k| f64::from(k).to_le_bytes()).collect();
        table.extend_from_slice(&f64::NEG_INFINITY.to_le_bytes());
        std::fs::write(&numbers, &table).unwrap();
        let whole = table.len() as u64;
        wants.push(want(&numbers, true, &[(0, whole - 8), (8, whole - 8), (whole, 0)]));
        wants.push(want(&folder.join("absent"), false, &[]));
        wants.push(want(&numbers, true, &[(8, whole)]));
        for threads in [1, 7] {
            let marks = vec![b"\"../".to_vec(), b"</".to_vec(), b"\"/".to_vec()];
            let again = wants.iter().map(|w| want(&w.path, w.keep, &w.parts)).collect();
            let files = Files::begin(again, marks, threads).unwrap();
            for k in (0..300usize).rev() {
                let text = format!("{k}").repeat(k + 1).into_bytes();
                files
                    .wait(k, |found| {
                        assert_eq!(found.sum, <[u8; 32]>::from(Sha256::digest(&text)));
                        assert_eq!((found.len, found.marks), (text.len() as u64, 0));
                        assert_eq!(found.bytes.as_ref().map(|b| b.to_vec()), (k % 2 == 0).then_some(text));
                    })
                    .unwrap();
            }
            files.wait(300, |found| assert_eq!((found.marks, found.sum), (3, Sha256::digest(&bytes).into()))).unwrap();
            files
                .wait(301, |found| {
                    let good: Vec<bool> = found.parts.iter().map(|part| part.1).collect();
                    assert_eq!(good, [true, false, true]);
                    assert_eq!(found.parts[1].0, <[u8; 32]>::from(Sha256::digest(&table[8..])));
                })
                .unwrap();
            assert!(matches!(files.wait(302, |_| ()), Err(ReadError::Missing(_))));
            assert!(matches!(files.wait(302, |_| ()), Err(ReadError::Missing(_))));
            assert!(matches!(files.wait(303, |_| ()), Err(ReadError::Damaged(_))));
            assert!(matches!(files.wait(304, |_| ()), Err(ReadError::Usage(_))));
        }
        // All sums in one call, up to the first file that cannot be read.
        let files = Files::begin(wants, vec![b"\"../".to_vec()], 3).unwrap();
        let (mut sums, mut marks) = (vec![0u8; 32 * 302], vec![0u64; 302]);
        assert_eq!(unsafe { gpuwm_files_sums(&files, 302, sums.as_mut_ptr(), marks.as_mut_ptr()) }, 0);
        assert_eq!((&sums[32 * 300..32 * 301], marks[300], marks[7]), (&Sha256::digest(&bytes)[..], 1, 0));
        let (mut sums, mut marks) = (vec![0u8; 32 * 304], vec![0u64; 304]);
        assert_eq!(unsafe { gpuwm_files_sums(&files, 304, sums.as_mut_ptr(), marks.as_mut_ptr()) }, 2);
        drop(files);
        std::fs::remove_dir_all(folder).unwrap();
    }
}
