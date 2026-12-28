//! `zstd` under its own names, without the C library.
//!
//! zarrs reads and writes its Zstandard chunks through the crate `zstd`.  This crate stands in its place through
//! `[patch.crates-io]` and hands the same calls to `rw-zstd`.  A level is accepted and changes nothing: `rw-zstd` has one
//! way to write.  A frame with a checksum is read and checked, and asking to write one is an error.

use std::io::{Error, ErrorKind, Read, Result};

pub mod zstd_safe {
    pub type CompressionLevel = i32;
}

/// Every frame in `source`.
pub fn decode_all<R: Read>(mut source: R) -> Result<Vec<u8>> {
    let mut frames = Vec::new();
    source.read_to_end(&mut frames)?;
    rw_zstd::decompress_all(&frames)
}

pub mod bulk {
    use super::*;

    pub struct Compressor;

    impl Compressor {
        pub fn new(_level: i32) -> Result<Compressor> {
            Ok(Compressor)
        }

        pub fn include_checksum(&mut self, include: bool) -> Result<()> {
            if include {
                return Err(Error::new(ErrorKind::Unsupported, "a zstd frame with a checksum is read here, not written"));
            }
            Ok(())
        }

        pub fn compress(&mut self, data: &[u8]) -> Result<Vec<u8>> {
            Ok(rw_zstd::compress(data))
        }
    }

    pub struct Decompressor;

    impl Decompressor {
        /// None: the caller reads the frames as far as they go ([`decode_all`]).
        pub fn upper_bound(_frames: &[u8]) -> Option<usize> {
            None
        }
    }

    /// Every frame in `frames`, which together hold at most `capacity` bytes.
    pub fn decompress(frames: &[u8], capacity: usize) -> Result<Vec<u8>> {
        rw_zstd::decompress_within(frames, capacity as u64)?
            .ok_or_else(|| Error::new(ErrorKind::InvalidData, format!("the frames hold more than {capacity} bytes")))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn what_is_written_is_read_back() {
        let data: Vec<u8> = (0..300_000u32).flat_map(|i| (i / 7).to_le_bytes()).collect();
        let mut writer = super::bulk::Compressor::new(3).unwrap();
        writer.include_checksum(false).unwrap();
        let frame = writer.compress(&data).unwrap();
        assert!(frame.len() < data.len() / 3);
        assert!(super::decode_all(&frame[..]).unwrap() == data);
        assert!(super::bulk::decompress(&frame, data.len()).unwrap() == data);
        assert!(super::bulk::decompress(&frame, data.len() - 1).is_err());
        assert!(super::decode_all(&frame[..frame.len() - 5]).is_err());
        assert!(writer.include_checksum(true).is_err());
    }
}
