//! `libdeflate-sys` without libdeflate: the calls the vendored radar reader (nexrad_io) makes, answered by flate2 over
//! the Rust port of zlib.  One gzip member, its checksum and length checked, into the caller's buffer.
#![allow(non_camel_case_types, non_upper_case_globals)]
use std::ffi::{c_uint, c_void};
use std::io::Read;

pub type libdeflate_result = c_uint;
pub const libdeflate_result_LIBDEFLATE_SUCCESS: libdeflate_result = 0;
pub const libdeflate_result_LIBDEFLATE_BAD_DATA: libdeflate_result = 1;
pub const libdeflate_result_LIBDEFLATE_SHORT_OUTPUT: libdeflate_result = 2;
pub const libdeflate_result_LIBDEFLATE_INSUFFICIENT_SPACE: libdeflate_result = 3;

/// Holds nothing: a decoder is made for each call.
pub struct libdeflate_decompressor(#[allow(dead_code)] u8);

/// # Safety
/// The result goes to [`libdeflate_free_decompressor`] once.
pub unsafe extern "C" fn libdeflate_alloc_decompressor() -> *mut libdeflate_decompressor {
    Box::into_raw(Box::new(libdeflate_decompressor(0)))
}

/// # Safety
/// `d` is null or came from [`libdeflate_alloc_decompressor`].
pub unsafe extern "C" fn libdeflate_free_decompressor(d: *mut libdeflate_decompressor) {
    if !d.is_null() { drop(unsafe { Box::from_raw(d) }) }
}

/// # Safety
/// `input` holds `in_nbytes` bytes, `output` has room for `out_nbytes_avail`, `actual_out_nbytes_ret` is null or valid.
pub unsafe extern "C" fn libdeflate_gzip_decompress(
    _d: *mut libdeflate_decompressor, input: *const c_void, in_nbytes: usize, output: *mut c_void,
    out_nbytes_avail: usize, actual_out_nbytes_ret: *mut usize) -> libdeflate_result {
    if in_nbytes == 0 { return libdeflate_result_LIBDEFLATE_BAD_DATA; }
    let member = unsafe { std::slice::from_raw_parts(input.cast::<u8>(), in_nbytes) };
    let out: &mut [u8] = if out_nbytes_avail == 0 { &mut [] } else {
        unsafe {
            std::ptr::write_bytes(output.cast::<u8>(), 0, out_nbytes_avail);
            std::slice::from_raw_parts_mut(output.cast::<u8>(), out_nbytes_avail)
        }
    };
    let mut decoder = flate2::bufread::GzDecoder::new(member);
    let mut filled = 0;
    while filled < out.len() {
        match decoder.read(&mut out[filled..]) {
            Ok(0) => break,
            Ok(count) => filled += count,
            Err(_) => return libdeflate_result_LIBDEFLATE_BAD_DATA,
        }
    }
    // The end of the member, where its checksum and length are read.
    match decoder.read(&mut [0u8]) {
        Ok(0) => {}
        Ok(_) => return libdeflate_result_LIBDEFLATE_INSUFFICIENT_SPACE,
        Err(_) => return libdeflate_result_LIBDEFLATE_BAD_DATA,
    }
    if actual_out_nbytes_ret.is_null() {
        if filled < out_nbytes_avail { return libdeflate_result_LIBDEFLATE_SHORT_OUTPUT; }
    } else {
        unsafe { *actual_out_nbytes_ret = filled };
    }
    libdeflate_result_LIBDEFLATE_SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn unpack(member: &[u8], room: usize) -> (libdeflate_result, Vec<u8>) {
        let (mut out, mut length) = (vec![1u8; room], 0);
        let result = unsafe {
            let d = libdeflate_alloc_decompressor();
            let result = libdeflate_gzip_decompress(d, member.as_ptr().cast(), member.len(), out.as_mut_ptr().cast(),
                                                    room, &mut length);
            libdeflate_free_decompressor(d);
            result
        };
        out.truncate(length);
        (result, out)
    }

    #[test]
    fn a_member_comes_back_or_is_refused() {
        let text: Vec<u8> = (0..300_000u32).flat_map(|n| (n / 7).to_le_bytes()).collect();
        let mut packer = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
        packer.write_all(&text).unwrap();
        let member = packer.finish().unwrap();
        assert!(unpack(&member, text.len()) == (libdeflate_result_LIBDEFLATE_SUCCESS, text.clone()));
        assert!(unpack(&member, text.len() + 9) == (libdeflate_result_LIBDEFLATE_SUCCESS, text.clone()));
        let two = [member.clone(), member.clone()].concat();
        assert!(unpack(&two, text.len()) == (libdeflate_result_LIBDEFLATE_SUCCESS, text.clone()));
        assert_eq!(unpack(&member, text.len() - 1).0, libdeflate_result_LIBDEFLATE_INSUFFICIENT_SPACE);
        assert_eq!(unpack(&member[..member.len() - 9], text.len()).0, libdeflate_result_LIBDEFLATE_BAD_DATA);
        let mut damaged = member.clone();
        let at = damaged.len() - 6;
        damaged[at] ^= 1;
        assert_eq!(unpack(&damaged, text.len()).0, libdeflate_result_LIBDEFLATE_BAD_DATA);
        assert_eq!(unpack(&[], 4).0, libdeflate_result_LIBDEFLATE_BAD_DATA);
    }
}
