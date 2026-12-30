//! The C ABI of the reader, called through ctypes by `gpuwm/io/ncdata.py`.
//!
//! Every function returns 0 for success and a negative or positive code otherwise; the message is fetched with
//! `gpuwm_ncread_last_error` on the same thread. No call takes a lock another call waits for: any number of Python
//! threads may read one file at once, and ctypes gives the interpreter lock back while they do.

use super::mask::{mark, Rules};
use super::model::NcFile;
use super::slab::SlabRequest;
use super::ReadError;
use crate::types::NcType;
use std::cell::RefCell;
use std::os::raw::c_char;

/// Bump when a signature changes shape or a new entry is one the Python side needs.
pub const NCREAD_ABI_VERSION: u32 = 3;

thread_local! {
    static LAST: RefCell<(i32, String)> = const { RefCell::new((0, String::new())) };
}

pub(crate) fn fail(e: &ReadError) -> i32 {
    let code = e.code();
    LAST.with(|l| *l.borrow_mut() = (code, e.to_string()));
    code
}

fn usage(message: &str) -> i32 {
    fail(&ReadError::Usage(message.to_string()))
}

/// Run `body`; a panic becomes an error code, never the end of the Python process.
pub(crate) fn guarded(body: impl FnOnce() -> i32) -> i32 {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
        Ok(code) => code,
        Err(payload) => {
            let what = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown".into());
            let code = 54;
            LAST.with(|l| {
                if let Ok(mut l) = l.try_borrow_mut() {
                    *l = (code, format!("the NetCDF library failed inside: {what}"));
                }
            });
            code
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn gpuwm_ncread_abi_version() -> u32 {
    NCREAD_ABI_VERSION
}

/// Copy the last message of this thread into `buf` (up to `cap` bytes); returns its full length.
///
/// # Safety
/// `buf` must have room for `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncread_last_error(buf: *mut u8, cap: usize) -> usize {
    LAST.with(|l| {
        let l = l.borrow();
        let bytes = l.1.as_bytes();
        if !buf.is_null() {
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf, bytes.len().min(cap)) };
        }
        bytes.len()
    })
}

/// Open the file at `path` (UTF-8, `len` bytes).
///
/// # Safety
/// `path` must hold `len` bytes and `out` one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncread_open(path: *const u8, len: usize, out: *mut *mut NcFile) -> i32 {
    guarded(|| {
        let raw = unsafe { std::slice::from_raw_parts(path, len) };
        #[cfg(unix)]
        let path = {
            use std::os::unix::ffi::OsStrExt;
            std::path::Path::new(std::ffi::OsStr::from_bytes(raw))
        };
        #[cfg(not(unix))]
        let path = match std::str::from_utf8(raw) {
            Ok(s) => std::path::Path::new(s),
            Err(_) => return usage("the path is not UTF-8"),
        };
        match NcFile::open(path) {
            Ok(file) => {
                unsafe { *out = Box::into_raw(Box::new(file)) };
                0
            }
            Err(e) => fail(&e),
        }
    })
}

/// Open a file that is in memory; its bytes are copied.
///
/// # Safety
/// `name` and `data` must hold their lengths and `out` one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncread_open_memory(
    name: *const u8,
    name_len: usize,
    data: *const u8,
    len: usize,
    out: *mut *mut NcFile,
) -> i32 {
    guarded(|| {
        let name = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(name, name_len) }).into_owned();
        let bytes = if len == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(data, len) }.to_vec() };
        match NcFile::from_bytes(&name, bytes) {
            Ok(file) => {
                unsafe { *out = Box::into_raw(Box::new(file)) };
                0
            }
            Err(e) => fail(&e),
        }
    })
}

/// # Safety
/// `file` must come from an open here and must not be used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncread_close(file: *mut NcFile) {
    if !file.is_null() {
        guarded(|| {
            drop(unsafe { Box::from_raw(file) });
            0
        });
    }
}

/// The file's description (JSON); valid until the file is closed.
///
/// # Safety
/// `file` must be open; `text` and `len` must each hold one value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncread_describe(file: *const NcFile, text: *mut *const c_char, len: *mut usize) -> i32 {
    guarded(|| {
        let s = unsafe { &*file }.describe();
        unsafe {
            *text = s.as_ptr().cast();
            *len = s.len();
        }
        0
    })
}

/// One selection for [`gpuwm_ncread_slabs`].
#[repr(C)]
pub struct CSlab {
    pub var: u64,
    pub rank: u64,
    pub start: *const u64,
    pub count: *const u64,
    pub stride: *const u64,
    pub out: *mut u8,
    pub out_bytes: u64,
}

unsafe fn slice<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 { &[] } else { unsafe { std::slice::from_raw_parts(p, n) } }
}

/// Read `n` selections at once, over `threads` cores (0: all). The output arrays must not overlap.
///
/// # Safety
/// Every pointer must hold what its length says.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncread_slabs(file: *const NcFile, slabs: *const CSlab, n: usize, threads: usize) -> i32 {
    guarded(|| {
        let mut requests: Vec<SlabRequest<'_>> = unsafe { slice(slabs, n) }
            .iter()
            .map(|s| {
                let rank = s.rank as usize;
                SlabRequest {
                    var: s.var as usize,
                    start: unsafe { slice(s.start, rank) },
                    count: unsafe { slice(s.count, rank) },
                    stride: unsafe { slice(s.stride, rank) },
                    out: if s.out_bytes == 0 {
                        &mut []
                    } else {
                        unsafe { std::slice::from_raw_parts_mut(s.out, s.out_bytes as usize) }
                    },
                }
            })
            .collect();
        match unsafe { &*file }.read(&mut requests, threads) {
            Ok(()) => 0,
            Err(e) => fail(&e),
        }
    })
}

/// Read text values: `*out` gets one block, per value a u64 length and then its bytes, `*len` its size. Give it back
/// with [`gpuwm_ncread_free`].
///
/// # Safety
/// Every pointer must hold what its length says.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncread_text(
    file: *const NcFile,
    var: u64,
    rank: usize,
    start: *const u64,
    count: *const u64,
    stride: *const u64,
    out: *mut *mut u8,
    len: *mut usize,
) -> i32 {
    guarded(|| {
        let (start, count, stride) = unsafe { (slice(start, rank), slice(count, rank), slice(stride, rank)) };
        match unsafe { &*file }.read_text(var as usize, start, count, stride) {
            Ok(values) => {
                let mut block = Vec::with_capacity(values.iter().map(|v| v.len() + 8).sum());
                for v in &values {
                    block.extend_from_slice(&(v.len() as u64).to_ne_bytes());
                    block.extend_from_slice(v);
                }
                let boxed = block.into_boxed_slice();
                unsafe {
                    *len = boxed.len();
                    *out = Box::into_raw(boxed).cast();
                }
                0
            }
            Err(e) => fail(&e),
        }
    })
}

/// # Safety
/// `block` and `len` must come from [`gpuwm_ncread_text`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncread_free(block: *mut u8, len: usize) {
    if !block.is_null() {
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(block, len)) });
    }
}

/// `target[...] = source` for two arrays in memory of one type and shape; steps are in bytes, one an axis.
///
/// # Safety
/// `shape` and both lists of steps hold `axes` numbers, and both arrays every cell these reach; they do not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncread_lay(
    from: *const u8,
    from_steps: *const i64,
    to: *mut u8,
    to_steps: *const i64,
    shape: *const usize,
    axes: usize,
    width: usize,
) -> i32 {
    guarded(|| {
        if axes > 0 && (from_steps.is_null() || to_steps.is_null() || shape.is_null()) || from.is_null() || to.is_null() {
            return usage("an array to copy has no address");
        }
        let (shape, a, b) = unsafe { (slice(shape, axes), slice(from_steps, axes), slice(to_steps, axes)) };
        unsafe { super::lay::lay(from, a, to, b, shape, width) };
        0
    })
}

/// Mark missing values. `mask` has one byte per element and is zero on entry; `found[k]` says whether the k-th of the
/// `n_equal` values occurs. Returns the number marked, or -1 for a type code that is not a number's.
///
/// # Safety
/// Every pointer must hold what its length says; `low` and `high` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncread_mask(
    nc_type: u32,
    data: *const u8,
    n: usize,
    equal: *const u8,
    n_equal: usize,
    not_a_number: i32,
    low: *const u8,
    high: *const u8,
    mask: *mut u8,
    found: *mut u8,
) -> i64 {
    let mut marked = -1i64;
    guarded(|| {
        let Some(ty) = NcType::from_code(nc_type) else { return usage("no such type") };
        let size = ty.size();
        let rules = Rules {
            equal: unsafe { slice(equal, n_equal * size) },
            not_a_number: not_a_number != 0,
            low: if low.is_null() { None } else { Some(unsafe { slice(low, size) }) },
            high: if high.is_null() { None } else { Some(unsafe { slice(high, size) }) },
        };
        let found = if n_equal == 0 { &mut [][..] } else { unsafe { std::slice::from_raw_parts_mut(found, n_equal) } };
        marked = unsafe { mark(ty, data, n, &rules, mask, found) } as i64;
        0
    });
    marked
}
