//! The names of `bzip2-sys`, answered by the Rust port of bzip2.
//!
//! `bzip2` and through it the radar, satellite and download programs ask for a crate of this name, which compiles the C
//! library.  This workspace patches it with this one, so that no program carries the C library and none of the crates
//! that ask for it, vendored ones among them, needs a change.
#![no_std]
pub use libbz2_rs_sys::*;

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use core::ffi::{c_char, c_uint};
    use std::vec::Vec;

    fn stream(from: &[u8], to: &mut [u8]) -> bz_stream {
        bz_stream {
            next_in: from.as_ptr().cast(),
            avail_in: from.len() as c_uint,
            next_out: to.as_mut_ptr().cast::<c_char>(),
            avail_out: to.len() as c_uint,
            ..bz_stream::zeroed()
        }
    }

    #[test]
    fn a_stream_goes_out_and_comes_back() {
        let plain: Vec<u8> = (0..400_000u32).map(|k| (k / 11 * 7 % 253) as u8).collect();
        let (mut packed, mut again) = (std::vec![0u8; 500_000], std::vec![0u8; plain.len()]);
        unsafe {
            let mut z = stream(&plain, &mut packed);
            assert_eq!(BZ2_bzCompressInit(&mut z, 9, 0, 30), BZ_OK);
            assert_eq!(BZ2_bzCompress(&mut z, BZ_FINISH), BZ_STREAM_END);
            let length = packed.len() - z.avail_out as usize;
            assert_eq!(BZ2_bzCompressEnd(&mut z), BZ_OK);
            assert_eq!(&packed[..4], b"BZh9");
            let mut z = stream(&packed[..length], &mut again);
            assert_eq!(BZ2_bzDecompressInit(&mut z, 0, 0), BZ_OK);
            assert_eq!(BZ2_bzDecompress(&mut z), BZ_STREAM_END);
            assert_eq!(BZ2_bzDecompressEnd(&mut z), BZ_OK);
        }
        assert!(again == plain);
    }
}
