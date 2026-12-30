//! A file the caller has open, read and written at given places: whoever else uses it finds its position as it was
//! (on Windows the system moves it).

use std::fs::File;

/// The caller's open file; it stays open.
pub(crate) fn borrowed(handle: i64) -> std::mem::ManuallyDrop<File> {
    #[cfg(unix)]
    let file = unsafe { <File as std::os::fd::FromRawFd>::from_raw_fd(handle as std::os::fd::RawFd) };
    #[cfg(windows)]
    let file = unsafe {
        <File as std::os::windows::io::FromRawHandle>::from_raw_handle(handle as usize as *mut std::ffi::c_void)
    };
    std::mem::ManuallyDrop::new(file)
}

/// Write all of `bytes` at `at`.
pub(crate) fn write_at(file: &File, bytes: &[u8], at: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    return std::os::unix::fs::FileExt::write_all_at(file, bytes, at);
    #[cfg(windows)]
    {
        let mut from = 0;
        while from < bytes.len() {
            from += std::os::windows::fs::FileExt::seek_write(file, &bytes[from..], at + from as u64)?;
        }
        Ok(())
    }
}

/// Fill `bytes` from `at` on; fewer are read only where the file ends.
pub(crate) fn read_at(file: &File, bytes: &mut [u8], at: u64) -> std::io::Result<usize> {
    let mut held = 0;
    while held < bytes.len() {
        #[cfg(unix)]
        let got = std::os::unix::fs::FileExt::read_at(file, &mut bytes[held..], at + held as u64);
        #[cfg(windows)]
        let got = std::os::windows::fs::FileExt::seek_read(file, &mut bytes[held..], at + held as u64);
        match got {
            Ok(0) => break,
            Ok(n) => held += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(held)
}
