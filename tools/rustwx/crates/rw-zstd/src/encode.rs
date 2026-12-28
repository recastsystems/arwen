use crate::entropy::{cost, fse_log, normalise, put_norm, Bits, Fse, Huffman};

const BLOCK: usize = 128 << 10;
/// The largest window a frame asks for: 512 KiB, as level 1 of the C library asks.
const WINDOW_LOG: u32 = 19;
const HASH_LOG: u32 = 14;
/// The bytes hashed.  A shorter match is taken only at the last offset, where it costs next to nothing.
const HASHED: u32 = 6;

/// The format's own tables for sequences, used where a block's own table would cost more than it saves.
const LITERAL_NORM: [i16; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1,
];
const MATCH_NORM: [i16; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];
const OFFSET_NORM: [i16; 29] =
    [1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1];

/// The least length of each code above the ones that stand for one length, and the bits that follow it.
const LITERAL_FROM: [(u32, u32); 20] = [
    (16, 1), (18, 1), (20, 1), (22, 1), (24, 2), (28, 2), (32, 3), (40, 3), (48, 4), (64, 6), (128, 7), (256, 8),
    (512, 9), (1024, 10), (2048, 11), (4096, 12), (8192, 13), (16384, 14), (32768, 15), (65536, 16),
];
const MATCH_FROM: [(u32, u32); 21] = [
    (35, 1), (37, 1), (39, 1), (41, 1), (43, 2), (47, 2), (51, 3), (59, 3), (67, 4), (83, 4), (99, 5), (131, 7),
    (259, 8), (515, 9), (1027, 10), (2051, 11), (4099, 12), (8195, 13), (16387, 14), (32771, 15), (65539, 16),
];

/// A length as its code, the bits that follow the code, and their number.
#[inline]
fn coded(length: u32, least: u32, plain: u32, from: &[(u32, u32)]) -> (u8, u32, u32) {
    if length < least + plain {
        return ((length - least) as u8, 0, 0);
    }
    let at = from.partition_point(|&(low, _)| low <= length) - 1;
    ((plain as usize + at) as u8, length - from[at].0, from[at].1)
}

#[derive(Clone, Copy)]
struct Sequence {
    literals: u32,
    length: u32,
    /// The offset plus three, or 1 to 3 for one of the last three offsets.
    offset: u32,
}

/// The last three offsets, as the decoder keeps them.
#[derive(Clone, Copy)]
struct Last([u32; 3]);

impl Last {
    /// The number that stands for `offset` after `literals` literals, and the memory as it is afterwards.
    fn name(&mut self, offset: u32, literals: u32) -> u32 {
        let [a, b, c] = self.0;
        let told = if literals > 0 {
            match offset {
                o if o == a => 1,
                o if o == b => 2,
                o if o == c => 3,
                o => o + 3,
            }
        } else {
            match offset {
                o if o == b => 1,
                o if o == c => 2,
                o if o == a - 1 => 3,
                o => o + 3,
            }
        };
        self.0 = match (told, literals > 0) {
            (1, true) => [a, b, c],
            (2, true) | (1, false) => [b, a, c],
            _ => [offset, a, b],
        };
        told
    }
}

#[inline(always)]
fn eight(data: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(data[at..at + 8].try_into().expect("eight bytes"))
}

/// How many bytes from `at` on equal those from `from` on, up to `end`.
#[inline]
fn run(data: &[u8], from: usize, at: usize, end: usize) -> usize {
    let mut n = 0;
    while at + n + 8 <= end {
        let differ = eight(data, from + n) ^ eight(data, at + n);
        if differ != 0 {
            return n + (differ.trailing_zeros() >> 3) as usize;
        }
        n += 8;
    }
    while at + n < end && data[from + n] == data[at + n] {
        n += 1;
    }
    n
}

struct Matches {
    seen: Vec<u32>,
    last: Last,
}

impl Matches {
    /// The sequences of `data[start..end]`; the literals go to `literals`, those after the last match included.
    fn find(&mut self, data: &[u8], start: usize, end: usize, literals: &mut Vec<u8>, sequences: &mut Vec<Sequence>) {
        let hash = |word: u64| {
            ((word << (64 - 8 * HASHED)).wrapping_mul(227_718_039_650_203) >> (64 - HASH_LOG)) as usize
        };
        let (mut from, mut at) = (start, start);
        let last_start = end.saturating_sub(8);
        while at + 1 <= last_start && last_start > start {
            let word = eight(data, at);
            let slot = &mut self.seen[hash(word)];
            // Places are kept plus one; none is 0.
            let there = (*slot as usize).wrapping_sub(1);
            *slot = at as u32 + 1;
            let repeat = self.last.0[0] as usize;
            let next = at + 1;
            let (mut begin, offset, mut length);
            if next >= repeat && next + 4 <= end && data[next..next + 4] == data[next - repeat..next - repeat + 4] {
                (begin, offset) = (next, repeat);
                length = 4 + run(data, begin - offset + 4, begin + 4, end);
            } else if there < at && at - there < (1 << WINDOW_LOG) && (eight(data, there) ^ word) << (64 - 8 * HASHED) == 0 {
                (begin, offset) = (at, at - there);
                length = HASHED as usize + run(data, there + HASHED as usize, at + HASHED as usize, end);
                while begin > from && begin > offset && data[begin - 1] == data[begin - offset - 1] {
                    begin -= 1;
                    length += 1;
                }
            } else {
                // Where nothing has matched for a while the steps grow.
                at += 1 + ((at - from) >> 7);
                continue;
            }
            literals.extend_from_slice(&data[from..begin]);
            let before = (begin - from) as u32;
            sequences.push(Sequence { literals: before, length: length as u32, offset: self.last.name(offset as u32, before) });
            at = begin + length;
            from = at;
            if at <= last_start {
                self.seen[hash(eight(data, at - 2))] = at as u32 - 1;
            }
        }
        literals.extend_from_slice(&data[from..end]);
    }
}

fn put_literals(literals: &[u8], out: &mut Vec<u8>) {
    let size = literals.len();
    let plain = |kind: u32, out: &mut Vec<u8>| match size {
        0..=31 => out.push((kind | (size as u32) << 3) as u8),
        32..=4095 => out.extend_from_slice(&(kind | 1 << 2 | (size as u32) << 4).to_le_bytes()[..2]),
        _ => out.extend_from_slice(&(kind | 3 << 2 | (size as u32) << 4).to_le_bytes()[..3]),
    };
    let raw = |out: &mut Vec<u8>| {
        plain(0, out);
        out.extend_from_slice(literals);
    };
    if size < 32 {
        return raw(out);
    }
    let mut lanes = [[0u32; 256]; 4];
    let mut fours = literals.chunks_exact(4);
    for four in &mut fours {
        for (lane, &byte) in lanes.iter_mut().zip(four) {
            lane[byte as usize] += 1;
        }
    }
    fours.remainder().iter().for_each(|&byte| lanes[0][byte as usize] += 1);
    let counts: [u32; 256] = std::array::from_fn(|s| lanes.iter().map(|lane| lane[s]).sum());
    let most = counts.iter().max().copied().unwrap_or(0) as usize;
    if most == size {
        plain(1, out);
        return out.push(literals[0]);
    }
    // Every byte about as frequent as the next: no code is shorter than the bytes.
    if most <= (size >> 7) + 4 {
        return raw(out);
    }
    let code = Huffman::of(&counts);
    let four = size >= 256;
    let guess = (code.bits(&counts) / 8) as usize;
    if guess + (size >> 6) + 2 >= size {
        return raw(out);
    }
    let begin = out.len();
    let head = 3 + usize::from(size >= 1 << 10) + usize::from(size >= 16 << 10);
    out.resize(begin + head, 0);
    if !code.describe(out) {
        out.truncate(begin);
        return raw(out);
    }
    if four {
        let part = size.div_ceil(4);
        let jump = out.len();
        out.resize(jump + 6, 0);
        for (at, piece) in literals.chunks(part).enumerate() {
            let from = out.len();
            code.put(piece, out);
            if at < 3 {
                let wrote = (out.len() - from) as u16;
                out[jump + 2 * at..jump + 2 * at + 2].copy_from_slice(&wrote.to_le_bytes());
            }
        }
    } else {
        code.put(literals, out);
    }
    let packed = out.len() - begin - head;
    if packed + head >= size {
        out.truncate(begin);
        return raw(out);
    }
    let (size, packed) = (size as u64, packed as u64);
    let word = match head {
        3 => 2 | u64::from(four) << 2 | size << 4 | packed << 14,
        4 => 2 | 2 << 2 | size << 4 | packed << 18,
        _ => 2 | 3 << 2 | size << 4 | packed << 22,
    };
    out[begin..begin + head].copy_from_slice(&word.to_le_bytes()[..head]);
}

/// The table for one of the three streams of codes: its mode, its description on `out`, and itself.
fn table(codes: impl Iterator<Item = u8>, total: usize, own: &[i16], own_log: u32, most: u32, out: &mut Vec<u8>) -> (u8, Fse) {
    let mut counts = [0u32; 64];
    codes.for_each(|code| counts[code as usize] += 1);
    let last = counts.iter().rposition(|&n| n > 0).expect("a sequence");
    let counts = &counts[..=last];
    if counts[last] as usize == total && total > 2 {
        out.push(last as u8);
        return (1, Fse::one());
    }
    let given = cost(counts, own, own_log);
    let distinct = counts.iter().filter(|&&n| n > 0).count();
    if distinct > 1 {
        let log = fse_log(most, total, last);
        let norm = normalise(counts, total, log);
        let mut told = Vec::new();
        put_norm(&norm, log, &mut told);
        let made = cost(counts, &norm, log).expect("its own counts") + 8.0 * told.len() as f64;
        if given.is_none_or(|given| made < given) {
            out.extend_from_slice(&told);
            return (2, Fse::of(&norm, log));
        }
    } else if given.is_none() {
        out.push(last as u8);
        return (1, Fse::one());
    }
    (0, Fse::of(own, own_log))
}

fn put_sequences(sequences: &[Sequence], out: &mut Vec<u8>) {
    let total = sequences.len();
    match total {
        0..=127 => out.push(total as u8),
        128..=0x7eff => out.extend_from_slice(&[(total >> 8) as u8 + 128, total as u8]),
        _ => {
            out.push(255);
            out.extend_from_slice(&((total - 0x7f00) as u16).to_le_bytes());
        }
    }
    if total == 0 {
        return;
    }
    let coded: Vec<[(u8, u32, u32); 3]> = sequences
        .iter()
        .map(|s| {
            let log = s.offset.ilog2();
            [coded(s.literals, 0, 16, &LITERAL_FROM), (log as u8, s.offset - (1 << log), log), coded(s.length, 3, 32, &MATCH_FROM)]
        })
        .collect();
    let modes = out.len();
    out.push(0);
    let (a, literal) = table(coded.iter().map(|c| c[0].0), total, &LITERAL_NORM, 6, 9, out);
    let (b, offset) = table(coded.iter().map(|c| c[1].0), total, &OFFSET_NORM, 5, 8, out);
    let (c, length) = table(coded.iter().map(|c| c[2].0), total, &MATCH_NORM, 6, 9, out);
    out[modes] = a << 6 | b << 4 | c << 2;
    let mut bits = Bits::new(out);
    let after = |bits: &mut Bits, of: &[(u8, u32, u32); 3]| {
        bits.put(u64::from(of[0].1), of[0].2);
        bits.put(u64::from(of[2].1), of[2].2);
        bits.flush();
        bits.put(u64::from(of[1].1), of[1].2);
        bits.flush();
    };
    let end = coded.last().expect("a sequence");
    let (mut l, mut o, mut m) = (literal.start(end[0].0), offset.start(end[1].0), length.start(end[2].0));
    after(&mut bits, end);
    for of in coded[..total - 1].iter().rev() {
        offset.put(&mut o, of[1].0, &mut bits);
        length.put(&mut m, of[2].0, &mut bits);
        literal.put(&mut l, of[0].0, &mut bits);
        bits.flush();
        after(&mut bits, of);
    }
    length.end(m, &mut bits);
    offset.end(o, &mut bits);
    literal.end(l, &mut bits);
    bits.close();
}

/// `data` as one Zstandard frame.
pub fn compress(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / 2 + 64);
    out.extend_from_slice(&[0x28, 0xb5, 0x2f, 0xfd, 0]);
    let log = (10..WINDOW_LOG).find(|&log| data.len() <= 1 << log).unwrap_or(WINDOW_LOG);
    out.push(((log - 10) << 3) as u8);
    let head = |kind: u32, size: usize, last: bool| (u32::from(last) | kind << 1 | (size as u32) << 3).to_le_bytes();
    if data.is_empty() {
        out.extend_from_slice(&head(0, 0, true)[..3]);
        return out;
    }
    assert!(data.len() < u32::MAX as usize, "a chunk of 4 GiB or more");
    let mut matches = Matches { seen: vec![0; 1 << HASH_LOG], last: Last([1, 4, 8]) };
    let (mut literals, mut sequences) = (Vec::with_capacity(BLOCK), Vec::new());
    let mut start = 0;
    while start < data.len() {
        let end = data.len().min(start + BLOCK);
        let (block, last) = (&data[start..end], end == data.len());
        if block.iter().all(|&byte| byte == block[0]) {
            out.extend_from_slice(&head(1, block.len(), last)[..3]);
            out.push(block[0]);
        } else {
            let before = matches.last;
            literals.clear();
            sequences.clear();
            matches.find(data, start, end, &mut literals, &mut sequences);
            let at = out.len();
            out.extend_from_slice(&[0; 3]);
            put_literals(&literals, &mut out);
            put_sequences(&sequences, &mut out);
            let packed = out.len() - at - 3;
            if packed < block.len() {
                out[at..at + 3].copy_from_slice(&head(2, packed, last)[..3]);
            } else {
                // The decoder keeps no offsets of a block that was not packed.
                matches.last = before;
                out.truncate(at);
                out.extend_from_slice(&head(0, block.len(), last)[..3]);
                out.extend_from_slice(block);
            }
        }
        start = end;
    }
    out
}
