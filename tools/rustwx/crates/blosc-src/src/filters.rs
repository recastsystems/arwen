//! The two filters a Blosc block may have been through before it was compressed.

/// Bytes of one type apart: byte `k` of every item, item after item.  What does not fill an item stays at the end.
pub fn shuffle(from: &[u8], size: usize, into: &mut [u8]) {
    let items = from.len() / size;
    let whole = items * size;
    for (k, plane) in into[..whole].chunks_exact_mut(items.max(1)).enumerate() {
        for (byte, item) in plane.iter_mut().zip(from.chunks_exact(size)) {
            *byte = item[k];
        }
    }
    into[whole..].copy_from_slice(&from[whole..]);
}

/// The inverse of [`shuffle`].
pub fn unshuffle(from: &[u8], size: usize, into: &mut [u8]) {
    match size {
        2 => gather::<2>(from, into),
        4 => gather::<4>(from, into),
        8 => gather::<8>(from, into),
        _ => {
            let items = from.len() / size;
            let whole = items * size;
            for (k, plane) in from[..whole].chunks_exact(items.max(1)).enumerate() {
                for (item, byte) in into.chunks_exact_mut(size).zip(plane) {
                    item[k] = *byte;
                }
            }
            into[whole..].copy_from_slice(&from[whole..]);
        }
    }
}

fn gather<const N: usize>(from: &[u8], into: &mut [u8]) {
    let items = from.len() / N;
    let (body, rest) = from.split_at(items * N);
    let planes: [&[u8]; N] = std::array::from_fn(|k| &body[k * items..(k + 1) * items]);
    let (items_out, rest_out) = into.split_at_mut(items * N);
    for (i, item) in items_out.chunks_exact_mut(N).enumerate() {
        for k in 0..N {
            item[k] = planes[k][i];
        }
    }
    rest_out.copy_from_slice(rest);
}

/// The bit at (row, column) of eight bytes changes places with the one at (column, row).
fn turn(mut x: u64) -> u64 {
    let mut t = (x ^ (x >> 7)) & 0x00aa_00aa_00aa_00aa;
    x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000_cccc_0000_cccc;
    x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x0000_0000_f0f0_f0f0;
    x ^ t ^ (t << 28)
}

/// Bits of one significance apart: bit `b` of byte `k` of every item, item after item.  c-blosc leaves a block whose
/// number of items is no multiple of eight as it is.
pub fn bitshuffle(from: &[u8], size: usize, into: &mut [u8]) {
    let items = from.len() / size;
    into.copy_from_slice(from);
    if items % 8 != 0 {
        return;
    }
    let row = items / 8;
    for k in 0..size {
        for i in 0..row {
            let held = u64::from_le_bytes(std::array::from_fn(|j| from[(i * 8 + j) * size + k]));
            for (b, byte) in turn(held).to_le_bytes().into_iter().enumerate() {
                into[(k * 8 + b) * row + i] = byte;
            }
        }
    }
}

/// The inverse of [`bitshuffle`].
pub fn bitunshuffle(from: &[u8], size: usize, into: &mut [u8]) {
    let items = from.len() / size;
    into.copy_from_slice(from);
    if items % 8 != 0 {
        return;
    }
    let row = items / 8;
    for k in 0..size {
        for i in 0..row {
            let held = u64::from_le_bytes(std::array::from_fn(|b| from[(k * 8 + b) * row + i]));
            for (j, byte) in turn(held).to_le_bytes().into_iter().enumerate() {
                into[(i * 8 + j) * size + k] = byte;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_filter_and_its_inverse_give_the_block_back() {
        for size in [1, 2, 3, 4, 5, 8, 12, 16, 255] {
            for length in [0, 1, size, 8 * size, 8 * size + 3, 640 * size + size - 1, 641 * size] {
                let data: Vec<u8> = (0..length).map(|i| (i * i + i / 7) as u8).collect();
                let (mut held, mut back) = (vec![0; length], vec![0; length]);
                shuffle(&data, size, &mut held);
                unshuffle(&held, size, &mut back);
                assert_eq!(back, data, "bytes, items of {size}, {length} bytes");
                bitshuffle(&data, size, &mut held);
                bitunshuffle(&held, size, &mut back);
                assert_eq!(back, data, "bits, items of {size}, {length} bytes");
            }
        }
    }

    #[test]
    fn a_bit_goes_where_the_format_puts_it() {
        // Sixteen items of two bytes, one bit set: item 11, byte 1, bit 5.
        let mut data = [0u8; 32];
        data[11 * 2 + 1] = 1 << 5;
        let mut held = [0u8; 32];
        bitshuffle(&data, 2, &mut held);
        let mut told = [0u8; 32];
        told[(8 + 5) * 2 + 1] = 1 << 3;
        assert_eq!(held, told);
    }
}
