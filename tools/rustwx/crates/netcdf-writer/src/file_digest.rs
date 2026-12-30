//! The SHA-256 of an open file, taken by a thread of its own while the caller
//! goes on: the output identity of one history frame, beside the next frame's
//! compression.
//!
//! The first bytes of a NetCDF-4 frame (its superblock) are only known when the
//! file is complete, so the digest cannot be taken while the chunks go out.
use crate::read::capi::{fail, guarded};
use crate::read::ReadError;
use sha2::Digest;
use std::fs::File;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

const BLOCK: usize = 1 << 20;

/// Bytes read, and their digest.
type Sum = (u64, [u8; 32]);

pub struct FileDigest {
    stop: Arc<AtomicBool>,
    sum: Receiver<std::io::Result<Sum>>,
    thread: Option<JoinHandle<()>>,
}

fn read_at(file: &File, out: &mut [u8], at: u64) -> std::io::Result<usize> {
    #[cfg(unix)]
    return std::os::unix::fs::FileExt::read_at(file, out, at);
    #[cfg(windows)]
    return std::os::windows::fs::FileExt::seek_read(file, out, at);
}

fn take(file: &File, stop: &AtomicBool) -> std::io::Result<Sum> {
    let mut hash = sha2::Sha256::new();
    let mut block = vec![0u8; BLOCK];
    let mut at = 0u64;
    while !stop.load(Ordering::Relaxed) {
        match read_at(file, &mut block, at) {
            Ok(0) => return Ok((at, hash.finalize().into())),
            Ok(n) => {
                hash.update(&block[..n]);
                at += n as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::other("the digest was stopped"))
}

impl FileDigest {
    /// Begin with the first byte of `file`, whatever its position is.
    fn start(file: File) -> std::io::Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let (done, sum) = sync_channel(1);
        let seen = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name("file-digest".into())
            .spawn(move || {
                let sum = take(&file, &seen);
                drop(file); // this handle is closed before the caller goes on, to a rename for one
                let _ = done.send(sum);
            })?;
        Ok(Self { stop, sum, thread: Some(thread) })
    }
}

impl Drop for FileDigest {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// A second handle of the caller's open file.
///
/// # Safety
/// `handle` must be open (a descriptor, on Windows a `HANDLE`).
unsafe fn second(handle: i64) -> std::io::Result<File> {
    #[cfg(unix)]
    let owned = unsafe { std::os::fd::BorrowedFd::borrow_raw(handle as i32) }.try_clone_to_owned()?;
    #[cfg(windows)]
    let owned =
        unsafe { std::os::windows::io::BorrowedHandle::borrow_raw(handle as isize as *mut _) }.try_clone_to_owned()?;
    Ok(File::from(owned))
}

/// Begin the SHA-256 of an open file's bytes on a thread of its own; `out`
/// takes the digest's handle, for `gpuwm_file_digest_free`. The caller may
/// close or rename the file meanwhile; on Windows it must not move the file
/// position before the digest is done.
///
/// # Safety
/// `handle` must be an open file (a descriptor, on Windows a `HANDLE`) and
/// `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_file_digest_start(handle: i64, out: *mut *mut FileDigest) -> i32 {
    guarded(|| {
        if out.is_null() || handle < 0 || (cfg!(unix) && handle > i64::from(i32::MAX)) {
            return fail(&ReadError::Io("a file digest needs an open file".into()));
        }
        match unsafe { second(handle) }.and_then(FileDigest::start) {
            Ok(digest) => {
                unsafe { *out = Box::into_raw(Box::new(digest)) };
                0
            }
            Err(e) => fail(&ReadError::Io(format!("cannot begin a file digest: {e}"))),
        }
    })
}

/// Wait up to `millis` for the digest. `done` becomes 1 with the byte count in
/// `size` and the 32 bytes in `sum`, once; until then it is 0.
///
/// # Safety
/// `digest` live; `done` and `size` writable, `sum` for 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_file_digest_wait(
    digest: *mut FileDigest,
    millis: u32,
    done: *mut u32,
    size: *mut u64,
    sum: *mut u8,
) -> i32 {
    guarded(|| {
        let Some(digest) = (unsafe { digest.as_ref() }) else {
            return fail(&ReadError::Io("a file digest was asked for without one".into()));
        };
        unsafe { *done = 0 };
        match digest.sum.recv_timeout(Duration::from_millis(u64::from(millis))) {
            Ok(Ok((count, bytes))) => {
                unsafe {
                    *size = count;
                    std::slice::from_raw_parts_mut(sum, 32).copy_from_slice(&bytes);
                    *done = 1;
                }
                0
            }
            Ok(Err(e)) => fail(&ReadError::Io(format!("cannot read the file for its digest: {e}"))),
            Err(RecvTimeoutError::Timeout) => 0,
            Err(RecvTimeoutError::Disconnected) => fail(&ReadError::Io("the file digest was already taken".into())),
        }
    })
}

/// Stop the digest if it still runs, and free it. Null is ignored.
///
/// # Safety
/// `digest` from `gpuwm_file_digest_start`, not freed before.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_file_digest_free(digest: *mut FileDigest) {
    guarded(|| {
        if !digest.is_null() {
            drop(unsafe { Box::from_raw(digest) });
        }
        0
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait(digest: &FileDigest) -> std::io::Result<Sum> {
        digest.sum.recv_timeout(Duration::from_secs(60)).unwrap()
    }

    #[test]
    fn a_file_has_the_digest_of_its_bytes() {
        let path = std::env::temp_dir().join(format!("file-digest-{}", std::process::id()));
        for len in [0usize, 1, 63, 64, BLOCK - 1, BLOCK, 3 * BLOCK + 17] {
            let bytes: Vec<u8> = (0..len).map(|i| (i * 31 + i / 251) as u8).collect();
            std::fs::write(&path, &bytes).unwrap();
            let digest = FileDigest::start(File::open(&path).unwrap()).unwrap();
            // The name may go while the digest runs.
            #[cfg(unix)]
            std::fs::remove_file(&path).unwrap();
            let want: [u8; 32] = sha2::Sha256::digest(&bytes).into();
            assert_eq!(wait(&digest).unwrap(), (len as u64, want));
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_stopped_digest_gives_no_sum() {
        let path = std::env::temp_dir().join(format!("file-digest-stop-{}", std::process::id()));
        std::fs::write(&path, vec![7u8; 4 * BLOCK]).unwrap();
        let stop = AtomicBool::new(true);
        assert!(take(&File::open(&path).unwrap(), &stop).is_err());
        drop(FileDigest::start(File::open(&path).unwrap()).unwrap());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn the_c_entries_refuse_what_is_no_file() {
        let mut out = std::ptr::null_mut();
        assert_ne!(unsafe { gpuwm_file_digest_start(-1, &mut out) }, 0);
        assert!(out.is_null());
        unsafe { gpuwm_file_digest_free(out) };
    }
}
