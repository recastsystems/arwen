//! `blosc-src` under its own names, without c-blosc.
//!
//! zarrs calls c-blosc through the crate `blosc-src`.  This crate stands in its place through `[patch.crates-io]` and
//! answers the same functions over Rust: [`frame`] reads and writes the Blosc 1 frame, LZ4, Snappy, zlib and Zstandard
//! come from `lz4_flex`, `snap`, zlib-rs and `rw-zstd`, and BloscLZ streams are decoded here.
//!
//! A damaged frame is an error (a negative value), never a panic and never bytes that were not in it.  Writing BloscLZ is
//! the one thing refused; `lz4hc` writes the same LZ4 stream as `lz4`, a little larger than the C library's.
#![allow(clippy::missing_safety_doc)]

mod filters;
mod frame;

use std::ffi::{c_char, c_int, c_void, CStr};

pub const BLOSC_VERSION_FORMAT: u32 = 2;
pub const BLOSC_MIN_HEADER_LENGTH: u32 = 16;
pub const BLOSC_MAX_OVERHEAD: u32 = 16;
pub const BLOSC_MAX_BUFFERSIZE: u32 = 2_147_483_631;
pub const BLOSC_MAX_TYPESIZE: u32 = 255;
pub const BLOSC_MAX_BLOCKSIZE: u32 = 715_827_542;
pub const BLOSC_MAX_THREADS: u32 = 256;
pub const BLOSC_NOSHUFFLE: u32 = 0;
pub const BLOSC_SHUFFLE: u32 = 1;
pub const BLOSC_BITSHUFFLE: u32 = 2;
pub const BLOSC_DOSHUFFLE: u32 = 1;
pub const BLOSC_MEMCPYED: u32 = 2;
pub const BLOSC_DOBITSHUFFLE: u32 = 4;
pub const BLOSC_BLOSCLZ_COMPNAME: &[u8; 8] = b"blosclz\0";
pub const BLOSC_LZ4_COMPNAME: &[u8; 4] = b"lz4\0";
pub const BLOSC_LZ4HC_COMPNAME: &[u8; 6] = b"lz4hc\0";
pub const BLOSC_SNAPPY_COMPNAME: &[u8; 7] = b"snappy\0";
pub const BLOSC_ZLIB_COMPNAME: &[u8; 5] = b"zlib\0";
pub const BLOSC_ZSTD_COMPNAME: &[u8; 5] = b"zstd\0";

const HEADER: usize = BLOSC_MIN_HEADER_LENGTH as usize;

unsafe fn codec(name: *const c_char) -> Option<frame::Codec> {
    if name.is_null() {
        return None;
    }
    frame::Codec::named(unsafe { CStr::from_ptr(name) }.to_bytes())
}

unsafe fn header<'a>(frame: *const c_void) -> &'a [u8] {
    unsafe { std::slice::from_raw_parts(frame.cast::<u8>(), HEADER) }
}

/// The whole frame, as long as its own header says.
unsafe fn whole<'a>(frame: *const c_void) -> Option<&'a [u8]> {
    let length = frame::word(unsafe { header(frame) }, 12)?;
    (length >= HEADER).then(|| unsafe { std::slice::from_raw_parts(frame.cast::<u8>(), length) })
}

fn told(bytes: usize) -> c_int {
    c_int::try_from(bytes).unwrap_or(-1)
}

/// The compressed length, zero where `destsize` is too small, negative for an argument or codec that cannot be written.
///
/// # Safety
/// `src` holds `nbytes` bytes, `dest` room for `destsize`, and `compressor` is a C string.
pub unsafe fn blosc_compress_ctx(
    clevel: c_int,
    doshuffle: c_int,
    typesize: usize,
    nbytes: usize,
    src: *const c_void,
    dest: *mut c_void,
    destsize: usize,
    compressor: *const c_char,
    blocksize: usize,
    numinternalthreads: c_int,
) -> c_int {
    let Some(codec) = (unsafe { codec(compressor) }) else { return -5 };
    let data = if nbytes == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(src.cast::<u8>(), nbytes) } };
    let threads = numinternalthreads.max(1) as usize;
    match frame::write(data, clevel, doshuffle, typesize, codec, blocksize, threads) {
        Some(out) if out.len() <= destsize => {
            unsafe { std::ptr::copy_nonoverlapping(out.as_ptr(), dest.cast::<u8>(), out.len()) };
            told(out.len())
        }
        Some(_) => 0,
        None => -1,
    }
}

/// The decompressed length, zero for an empty frame, negative for a damaged one or one longer than `destsize`.
///
/// # Safety
/// `src` holds the bytes its header states (`blosc_cbuffer_validate` first) and `dest` has room for `destsize`.
pub unsafe fn blosc_decompress_ctx(
    src: *const c_void,
    dest: *mut c_void,
    destsize: usize,
    numinternalthreads: c_int,
) -> c_int {
    let Some(bytes) = (unsafe { whole(src) }) else { return -1 };
    if frame::word(bytes, 4) == Some(0) {
        return 0;
    }
    let Some(read) = frame::Frame::of(bytes) else { return -1 };
    if read.nbytes > destsize {
        return -1;
    }
    let out = unsafe {
        std::ptr::write_bytes(dest.cast::<u8>(), 0, read.nbytes);
        std::slice::from_raw_parts_mut(dest.cast::<u8>(), read.nbytes)
    };
    match read.whole(out, numinternalthreads.max(1) as usize) {
        Some(()) => told(read.nbytes),
        None => -1,
    }
}

/// `nitems` items from item `start` on; only the blocks that hold them are decoded.
///
/// # Safety
/// As `blosc_decompress_ctx`, with room in `dest` for `nitems` items of the size the frame states.
pub unsafe fn blosc_getitem(src: *const c_void, start: c_int, nitems: c_int, dest: *mut c_void) -> c_int {
    let (Some(bytes), Ok(start), Ok(items)) = (unsafe { whole(src) }, usize::try_from(start), usize::try_from(nitems))
    else {
        return -1;
    };
    let Some(read) = frame::Frame::of(bytes) else { return -1 };
    let (from, length) = (start * read.typesize, items * read.typesize);
    if from + length > read.nbytes {
        return -1;
    }
    if length == 0 {
        return 0;
    }
    let out = unsafe {
        std::ptr::write_bytes(dest.cast::<u8>(), 0, length);
        std::slice::from_raw_parts_mut(dest.cast::<u8>(), length)
    };
    match read.part(from, out) {
        Some(()) => told(length),
        None => -1,
    }
}

/// The uncompressed, compressed and block length a header states; zeros for a format this is not.
///
/// # Safety
/// `cbuffer` holds the 16 bytes of a header.
pub unsafe fn blosc_cbuffer_sizes(
    cbuffer: *const c_void,
    nbytes: *mut usize,
    cbytes: *mut usize,
    blocksize: *mut usize,
) {
    let head = unsafe { header(cbuffer) };
    // A negative count is not a length: it reads as more than any frame holds.
    let known = u32::from(head[0]) == BLOSC_VERSION_FORMAT;
    let of = |at| if known { frame::word(head, at).unwrap_or(usize::MAX) } else { 0 };
    unsafe {
        *nbytes = of(4);
        *blocksize = of(8);
        *cbytes = of(12);
    }
}

/// Zero where the header fits a frame of `cbytes` bytes, with the uncompressed length in `nbytes`; else -1.
///
/// # Safety
/// `cbuffer` holds `cbytes` bytes.
pub unsafe fn blosc_cbuffer_validate(cbuffer: *const c_void, cbytes: usize, nbytes: *mut usize) -> c_int {
    if cbytes < HEADER {
        return -1;
    }
    let (mut states, mut blocksize) = (0, 0);
    unsafe { blosc_cbuffer_sizes(cbuffer, nbytes, &mut states, &mut blocksize) };
    if states == cbytes && unsafe { *nbytes } <= BLOSC_MAX_BUFFERSIZE as usize { 0 } else { -1 }
}

/// The type size and the flags a header states; zeros for a format this is not.
///
/// # Safety
/// `cbuffer` holds the 16 bytes of a header.
pub unsafe fn blosc_cbuffer_metainfo(cbuffer: *const c_void, typesize: *mut usize, flags: *mut c_int) {
    let head = unsafe { header(cbuffer) };
    let known = u32::from(head[0]) == BLOSC_VERSION_FORMAT;
    unsafe {
        *typesize = if known { usize::from(head[3]) } else { 0 };
        *flags = if known { c_int::from(head[2] & 7) } else { 0 };
    }
}

/// The number of the library a codec's streams belong to, or -1 for a name that is not one.  No text is handed out:
/// `complib` and `version` become null.
///
/// # Safety
/// `compname` is a C string; the other two are null or writable.
pub unsafe fn blosc_get_complib_info(
    compname: *const c_char,
    complib: *mut *mut c_char,
    version: *mut *mut c_char,
) -> c_int {
    for text in [complib, version] {
        if !text.is_null() {
            unsafe { *text = std::ptr::null_mut() };
        }
    }
    unsafe { codec(compname) }.map_or(-1, |codec| c_int::from(codec.format()))
}
