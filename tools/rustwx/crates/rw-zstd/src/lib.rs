//! Zstandard frames (RFC 8878) without the C library.
//!
//! [`compress`] is an encoder of this repository: one pass, a hash of the last place six bytes were seen, Huffman-coded
//! literals, FSE-coded sequences.  Its files are read by every Zstandard decoder.  [`decompress`] is `ruzstd`'s decoder
//! behind the two limits a reader of files needs: the words the caller expects, and the window a frame may ask for.
mod decode;
mod encode;
mod entropy;

pub use decode::{decompress, decompress_all, decompress_within};
pub use encode::compress;
