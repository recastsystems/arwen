//! Every frame is read back by two decoders: ruzstd, and the C library as an outside witness (tests only).
fn check(data: &[u8], what: &str) {
    let frame = rw_zstd::compress(data);
    assert!(zstd::stream::decode_all(&frame[..]).unwrap_or_else(|e| panic!("{what}: {e}")) == data, "{what}");
    assert!(rw_zstd::decompress(&frame, data.len(), 19).unwrap_or_else(|e| panic!("{what}: {e}")) == data, "{what}");
    assert!(frame.len() <= data.len() + 6 + 3 * (data.len() / 131_072 + 1), "{what}: larger than stored");
}

fn random(mut seed: u64) -> impl FnMut() -> u64 {
    move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11
    }
}

#[test]
fn every_shape_of_data_comes_back() {
    let mut r = random(88_172_645_463_325_252);
    for case in 0..400 {
        let most = [40, 1_200, 5_000, 40_000, 300_000][(r() % 5) as usize];
        let size = if case % 9 == 0 { 131_069 + r() % 6 } else { r() % most } as usize;
        let (kind, span) = (r() % 7, 1 + r() % 256);
        let (mut data, mut walk) = (Vec::with_capacity(size), 0i64);
        while data.len() < size {
            match kind {
                0 => data.push(r() as u8),
                1 => data.push((r() % span) as u8),
                2 => data.extend(std::iter::repeat_n((r() % span) as u8, 1 + (r() % 300) as usize)),
                3 => {
                    walk += r() as i64 % 9 - 4;
                    data.extend_from_slice(&(walk as i16).to_le_bytes());
                }
                4 if data.len() > 20 && r() % 3 > 0 => {
                    let back = 1 + r() as usize % data.len();
                    for _ in 0..1 + r() % 90 {
                        data.push(data[data.len() - back]);
                    }
                }
                5 => data.push(if r() % 400 == 0 { r() as u8 } else { 7 }),
                _ => data.push((r() % 256).min(r() % 256).min(r() % 256) as u8),
            }
        }
        data.truncate(size);
        check(&data, &format!("case {case}, kind {kind}, {size} bytes"));
    }
}

#[test]
fn a_match_longer_than_65538_bytes_keeps_its_length() {
    let mut r = random(5);
    let head: Vec<u8> = (0..300).map(|_| r() as u8).collect();
    for length in [65_537usize, 65_538, 65_539, 65_540, 100_000, 130_000, 250_000] {
        let mut data = head.clone();
        for at in 0..length {
            data.push(head[at % 300]);
        }
        data.extend(head.iter().rev());
        check(&data, &format!("a match of {length}"));
    }
}

#[test]
fn a_damaged_or_false_frame_is_refused() {
    let data: Vec<u8> = (0..60_000u32).flat_map(|at| ((at / 7) as u16).to_le_bytes()).collect();
    let frame = rw_zstd::compress(&data);
    assert!(rw_zstd::decompress(&frame, data.len() - 1, 19).unwrap_err().to_string().contains("more than"));
    assert!(rw_zstd::decompress(&frame, data.len() + 1, 19).unwrap_err().to_string().contains("fewer than"));
    assert!(rw_zstd::decompress(&frame, data.len(), 16).unwrap_err().to_string().contains("window"));
    assert!(rw_zstd::decompress(&frame[..frame.len() / 2], data.len(), 19).is_err());
    assert!(rw_zstd::decompress(&[&frame[..], b"more"].concat(), data.len(), 19).unwrap_err().to_string().contains("follow"));
    assert!(rw_zstd::decompress(b"not a frame", 11, 19).is_err());
    assert!(rw_zstd::decompress(&[], 0, 19).is_err());
}

#[test]
fn a_frame_of_the_c_library_is_read() {
    let data: Vec<u8> = (0..200_000u32)
        .flat_map(|at| ((at.wrapping_mul(at) / 977) as u16).to_le_bytes())
        .collect();
    for level in [1, 3, 19] {
        let frame = zstd::stream::encode_all(&data[..], level).unwrap();
        assert!(rw_zstd::decompress(&frame, data.len(), 27).unwrap() == data);
        assert!(rw_zstd::decompress_all(&[&frame[..], &frame[..]].concat()).unwrap() == [&data[..], &data[..]].concat());
        assert!(rw_zstd::decompress_within(&frame, data.len() as u64).unwrap().unwrap() == data);
        assert!(rw_zstd::decompress_within(&frame, data.len() as u64 - 1).unwrap().is_none());
    }
}
