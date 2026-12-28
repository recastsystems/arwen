//! Frames the C library wrote (c-blosc 1.21.6, `blosc_compress_ctx`), read through the names of `blosc-src`.
//!
//! `c-blosc-1.21.6.frames` holds, each behind its length: for blosclz, lz4, lz4hc, snappy, zlib and zstd, the 3000 bytes
//! of [`data`] at level 5 in blocks of 1000 bytes or more, with the item sizes and filters of [`KINDS`].

use blosc_src::{blosc_cbuffer_metainfo, blosc_cbuffer_validate, blosc_decompress_ctx, blosc_getitem};

const KINDS: [(usize, i32); 8] = [(4, 0), (4, 1), (4, 2), (2, 1), (8, 1), (8, 2), (3, 1), (17, 1)];

fn data() -> Vec<u8> {
    (0..750u32).flat_map(|i| (100_000 + i * i / 50).to_le_bytes()).collect()
}

#[test]
fn every_codec_and_filter_the_c_library_wrote_is_read() {
    let mut left = &include_bytes!("c-blosc-1.21.6.frames")[..];
    let data = data();
    for format in [0, 1, 1, 2, 3, 4] {
        for (size, filter) in KINDS {
            let (length, rest) = left.split_first_chunk::<4>().unwrap();
            let (frame, rest) = rest.split_at(u32::from_le_bytes(*length) as usize);
            left = rest;
            assert_eq!(frame[2] >> 5, format);
            let (mut states, mut typesize, mut flags) = (0, 0, 0);
            let mut out = vec![0u8; 3000];
            let (start, items) = (3000 / size / 3, 3000 / size / 2);
            let mut part = vec![0u8; items * size];
            unsafe {
                assert_eq!(blosc_cbuffer_validate(frame.as_ptr().cast(), frame.len(), &mut states), 0);
                assert_eq!(blosc_cbuffer_validate(frame.as_ptr().cast(), frame.len() - 1, &mut states), -1);
                blosc_cbuffer_metainfo(frame.as_ptr().cast(), &mut typesize, &mut flags);
                assert_eq!((states, typesize, flags & !2), (3000, size, [0, 1, 4][filter as usize]));
                assert_eq!(blosc_decompress_ctx(frame.as_ptr().cast(), out.as_mut_ptr().cast(), 3000, 2), 3000);
                let got = blosc_getitem(frame.as_ptr().cast(), start as i32, items as i32, part.as_mut_ptr().cast());
                assert_eq!(got as usize, part.len());
            }
            assert!(out == data, "format {format}, items of {size}, filter {filter}");
            assert!(part == data[start * size..(start + items) * size]);
        }
    }
    assert!(left.is_empty());
}
