//! A deflate encoder for byte-shuffled fields, in Rust alone.
//!
//! History frames are floats whose bytes were shuffled first (HDF5 filter 2): each chunk is then one plane of sign and
//! exponent bytes (long repeats), one of high mantissa bytes (skewed counts) and one or two of low mantissa bytes
//! (close to noise). A general LZ encoder looks for matches everywhere, which on the last two planes finds nothing and
//! takes most of the time. This one decides block by block, planes never sharing a block:
//!
//! * stored, where no code would save anything;
//! * literals only, with a Huffman code of their own (no search at all);
//! * greedy matches (one hash of four bytes, 32 KiB window) and a Huffman code, where a sample says bytes repeat.
//!
//! The stream is ordinary zlib (RFC 1950 and 1951): every reader of HDF5's deflate filter opens it. The same input
//! always gives the same bytes. Measured on a 3 km regional frame (27 Dec 2026): the size of libdeflate's level 1, at
//! more than its speed, where zlib-rs's level 1 made the file 9 percent larger.

/// Input bytes of one deflate block.
const BLOCK: usize = 1 << 16;
const HASH_BITS: u32 = 14;
const WINDOW: usize = 32768;
const MIN_MATCH: usize = 4;
const MAX_MATCH: usize = 258;
/// The longest literal code: four literals and the 7 bits left over fit one 64-bit store.
const LITERAL_LIMIT: u32 = 14;
const DISTANCE_LIMIT: u32 = 15;

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
    8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u8; 30] =
    [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const CODE_LENGTH_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/// One worker's reusable memory.
pub struct Encoder {
    /// Position plus one of the last place each hash was seen (0: never).
    heads: Vec<u32>,
    /// Literal runs and matches of the block at hand: (literals, length, distance).
    matches: Vec<(u32, u16, u16)>,
    /// Length code of every match length.
    length_code: [u8; MAX_MATCH + 1],
    /// Distance code by distance minus one (up to 256), then by (distance minus one) >> 7.
    distance_code: [u8; 512],
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

struct Bits<'a> {
    out: &'a mut Vec<u8>,
    held: u64,
    count: u32,
}

impl Bits<'_> {
    /// Room for `n` more bytes past the length, so the stores below stay inside the allocation.
    fn reserve(&mut self, n: usize) {
        self.out.reserve(n + 16);
    }
    #[inline(always)]
    fn put(&mut self, value: u64, bits: u32) {
        self.held |= value << self.count;
        self.count += bits;
    }
    /// Store whole bytes. The caller has reserved room.
    #[inline(always)]
    fn flush(&mut self) {
        let len = self.out.len();
        debug_assert!(self.out.capacity() - len >= 8);
        // SAFETY: `reserve` keeps at least 8 bytes of capacity past every flush of the block being written.
        unsafe {
            self.out.as_mut_ptr().add(len).cast::<[u8; 8]>().write_unaligned(self.held.to_le_bytes());
            let bytes = self.count >> 3;
            self.out.set_len(len + bytes as usize);
            self.held = if bytes == 8 { 0 } else { self.held >> (bytes * 8) };
            self.count &= 7;
        }
    }
    fn align(&mut self) {
        if self.count % 8 != 0 {
            self.count += 8 - self.count % 8;
        }
        self.flush();
    }
}

/// Lengths of a Huffman code over `counts`, none longer than `limit`; symbols never seen get 0.
fn code_lengths(counts: &[u32], limit: u32, lengths: &mut [u8]) {
    lengths.fill(0);
    let mut order: Vec<(u32, u16)> =
        counts.iter().enumerate().filter(|&(_, &c)| c > 0).map(|(i, &c)| (c, i as u16)).collect();
    if order.is_empty() {
        return;
    }
    if order.len() == 1 {
        lengths[order[0].1 as usize] = 1;
        return;
    }
    order.sort_unstable();
    let n = order.len();
    // Two queues: leaves in order, and the inner nodes, made in rising weight.
    let mut weight = vec![0u64; n - 1];
    let mut parent = vec![0u32; 2 * n - 1];
    let (mut leaf, mut inner) = (0usize, 0usize);
    for made in 0..n - 1 {
        let mut take = |weight: &[u64]| -> (u64, usize) {
            if leaf < n && (inner >= made || u64::from(order[leaf].0) <= weight[inner]) {
                leaf += 1;
                (u64::from(order[leaf - 1].0), leaf - 1)
            } else {
                inner += 1;
                (weight[inner - 1], n + inner - 1)
            }
        };
        let (a, i) = take(&weight);
        let (b, j) = take(&weight);
        weight[made] = a + b;
        parent[i] = (n + made) as u32;
        parent[j] = (n + made) as u32;
    }
    let mut depth = vec![0u32; 2 * n - 1];
    let mut at_length = [0u32; 64];
    for node in (0..2 * n - 2).rev() {
        depth[node] = depth[parent[node] as usize] + 1;
        if node < n {
            at_length[depth[node].min(limit) as usize] += 1;
        }
    }
    // Codes cut to `limit` overfill the code: lengthen the longest shorter ones until it fits exactly.
    let full = 1u64 << limit;
    let mut used: u64 = (1..=limit).map(|l| u64::from(at_length[l as usize]) << (limit - l)).sum();
    while used > full {
        let mut l = limit - 1;
        while at_length[l as usize] == 0 {
            l -= 1;
        }
        at_length[l as usize] -= 1;
        at_length[l as usize + 1] += 2;
        at_length[limit as usize] -= 1;
        used -= 1;
    }
    // The rarest symbols take the longest codes.
    let mut next = 0;
    for l in (1..=limit).rev() {
        for _ in 0..at_length[l as usize] {
            lengths[order[next].1 as usize] = l as u8;
            next += 1;
        }
    }
}

/// Canonical codes of `lengths`, bit-reversed as deflate stores them.
fn codes(lengths: &[u8], out: &mut [u32]) {
    let mut at_length = [0u32; 17];
    for &l in lengths {
        at_length[l as usize] += 1;
    }
    at_length[0] = 0;
    let mut next = [0u32; 17];
    let mut code = 0;
    for l in 1..=16 {
        code = (code + at_length[l - 1]) << 1;
        next[l] = code;
    }
    for (o, &l) in out.iter_mut().zip(lengths) {
        *o = 0;
        if l > 0 {
            *o = next[l as usize].reverse_bits() >> (32 - u32::from(l));
            next[l as usize] += 1;
        }
    }
}

/// The two code tables of a dynamic block, as RFC 1951 3.2.7 packs them.
struct Tables {
    /// (symbol, extra bits' value, extra bits)
    symbols: Vec<(u8, u8, u8)>,
    lengths: [u8; 19],
    codes: [u32; 19],
    literals: usize,
    distances: usize,
    sent: usize,
    bits: u64,
}

fn tables(literal: &[u8; 286], distance: &[u8; 30]) -> Tables {
    let literals = (257..=286).rev().find(|&n| literal[n - 1] != 0).unwrap_or(257).max(257);
    let distances = (1..=30).rev().find(|&n| distance[n - 1] != 0).unwrap_or(1);
    let all: Vec<u8> = literal[..literals].iter().chain(&distance[..distances]).copied().collect();
    let mut symbols = Vec::with_capacity(all.len());
    let mut i = 0;
    while i < all.len() {
        let value = all[i];
        let mut run = 1;
        while i + run < all.len() && all[i + run] == value {
            run += 1;
        }
        i += run;
        if value == 0 {
            while run >= 3 {
                let take = run.min(138);
                symbols.push(if take <= 10 { (17, (take - 3) as u8, 3) } else { (18, (take - 11) as u8, 7) });
                run -= take;
            }
        } else {
            symbols.push((value, 0, 0));
            run -= 1;
            while run >= 3 {
                let take = run.min(6);
                symbols.push((16, (take - 3) as u8, 2));
                run -= take;
            }
        }
        symbols.extend(std::iter::repeat_n((value, 0, 0), run));
    }
    let mut counts = [0u32; 19];
    for s in &symbols {
        counts[s.0 as usize] += 1;
    }
    let mut lengths = [0u8; 19];
    code_lengths(&counts, 7, &mut lengths);
    let mut words = [0u32; 19];
    codes(&lengths, &mut words);
    let sent = (4..=19).rev().find(|&n| lengths[CODE_LENGTH_ORDER[n - 1]] != 0).unwrap_or(4);
    let bits = 14 + 3 * sent as u64
        + symbols.iter().map(|s| u64::from(lengths[s.0 as usize]) + u64::from(s.2)).sum::<u64>();
    Tables { symbols, lengths, codes: words, literals, distances, sent, bits }
}

fn put_tables(bits: &mut Bits<'_>, t: &Tables) {
    bits.put((t.literals - 257) as u64, 5);
    bits.put((t.distances - 1) as u64, 5);
    bits.put((t.sent - 4) as u64, 4);
    bits.flush();
    for &s in &CODE_LENGTH_ORDER[..t.sent] {
        bits.put(u64::from(t.lengths[s]), 3);
        bits.flush();
    }
    for &(s, extra, n) in &t.symbols {
        bits.put(u64::from(t.codes[s as usize]), u32::from(t.lengths[s as usize]));
        bits.put(u64::from(extra), u32::from(n));
        bits.flush();
    }
}

fn counts_of(block: &[u8]) -> [u32; 256] {
    let mut t = [[0u32; 256]; 4];
    let mut groups = block.chunks_exact(8);
    for g in &mut groups {
        let w = u64::from_le_bytes(g.try_into().unwrap());
        t[0][(w & 255) as usize] += 1;
        t[1][(w >> 8 & 255) as usize] += 1;
        t[2][(w >> 16 & 255) as usize] += 1;
        t[3][(w >> 24 & 255) as usize] += 1;
        t[0][(w >> 32 & 255) as usize] += 1;
        t[1][(w >> 40 & 255) as usize] += 1;
        t[2][(w >> 48 & 255) as usize] += 1;
        t[3][(w >> 56) as usize] += 1;
    }
    for &b in groups.remainder() {
        t[0][b as usize] += 1;
    }
    let mut out = [0u32; 256];
    for i in 0..256 {
        out[i] = t[0][i] + t[1][i] + t[2][i] + t[3][i];
    }
    out
}

#[inline(always)]
fn word4(input: &[u8], at: usize) -> u32 {
    debug_assert!(at + 4 <= input.len());
    // SAFETY: every caller keeps `at + 4` inside the input.
    unsafe { input.as_ptr().add(at).cast::<u32>().read_unaligned() }
}

#[inline(always)]
fn hash(word: u32) -> usize {
    (word.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize
}

/// How many bytes agree from `a` and `b` on (`b` later), at most `max` (`b + max` stays inside the input).
#[inline(always)]
fn agree(input: &[u8], a: usize, b: usize, max: usize) -> usize {
    let mut n = 0;
    while n + 8 <= max {
        // SAFETY: a < b and b + n + 8 <= b + max <= input.len().
        let x = unsafe {
            input.as_ptr().add(a + n).cast::<u64>().read_unaligned()
                ^ input.as_ptr().add(b + n).cast::<u64>().read_unaligned()
        };
        if x != 0 {
            return n + (u64::from_le(x).trailing_zeros() >> 3) as usize;
        }
        n += 8;
    }
    while n < max && input[a + n] == input[b + n] {
        n += 1;
    }
    n
}

/// Adler-32 (RFC 1950), in blocks the sums cannot overflow in.
pub fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let (mut a, mut b) = (1u32, 0u32);
    for part in data.chunks(4096) {
        let mut groups = part.chunks_exact(32);
        for g in &mut groups {
            // b gains 32 * a, and each byte once for every byte after it and itself.
            let (mut sum, mut weighted) = (0u32, 0u32);
            for (i, &x) in g.iter().enumerate() {
                sum += u32::from(x);
                weighted += u32::from(x) * (32 - i as u32);
            }
            b += 32 * a + weighted;
            a += sum;
        }
        for &x in groups.remainder() {
            a += u32::from(x);
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    b << 16 | a
}

impl Encoder {
    pub fn new() -> Self {
        let mut length_code = [0u8; MAX_MATCH + 1];
        for (code, &base) in LENGTH_BASE.iter().enumerate() {
            let top = if code == 28 { 258 } else { base as usize + (1 << LENGTH_EXTRA[code]) - 1 };
            for l in base as usize..=top.min(MAX_MATCH) {
                length_code[l] = code as u8;
            }
        }
        let mut distance_code = [0u8; 512];
        for (code, &base) in DISTANCE_BASE.iter().enumerate() {
            for d in base as usize - 1..base as usize - 1 + (1 << DISTANCE_EXTRA[code]) {
                if d < 256 {
                    distance_code[d] = code as u8;
                } else {
                    distance_code[256 + (d >> 7)] = code as u8;
                }
            }
        }
        Self { heads: vec![0; 1 << HASH_BITS], matches: Vec::new(), length_code, distance_code }
    }

    /// `input` as one zlib stream, appended to `out`. `plane`: the length of one shuffled byte plane (blocks end where
    /// planes do), 0 where the input was not shuffled.
    pub fn zlib(&mut self, input: &[u8], plane: usize, out: &mut Vec<u8>) {
        out.reserve(input.len() + input.len() / 4096 + 1024);
        out.extend_from_slice(&[0x78, 0x01]);
        self.heads.fill(0);
        let plane = if plane == 0 { input.len().max(1) } else { plane };
        let mut bits = Bits { out, held: 0, count: 0 };
        let mut at = 0;
        loop {
            let end = (at + BLOCK).min((at / plane + 1) * plane).min(input.len());
            self.block(input, at, end, end == input.len(), &mut bits);
            at = end;
            if at >= input.len() {
                break;
            }
        }
        bits.align();
        out.extend_from_slice(&adler32(input).to_be_bytes());
    }

    fn block(&mut self, input: &[u8], start: usize, end: usize, last: bool, bits: &mut Bits<'_>) {
        let block = &input[start..end];
        let last = u64::from(last);
        bits.reserve(block.len() + block.len() / 8 + 1024);
        let counts = counts_of(block);
        let mut literal = [0u32; 286];
        literal[..256].copy_from_slice(&counts);
        literal[256] = 1;
        let mut lengths = [0u8; 286];
        let repeats = self.repeats(input, start, end);
        if repeats {
            self.search(input, start, end, &mut literal);
        } else {
            self.matches.clear();
        }
        // The literals-only block's price, where matches were not looked for.
        let mut distance = [0u32; 30];
        for &(_, length, away) in &self.matches {
            if length > 0 {
                literal[257 + self.length_code[length as usize] as usize] += 1;
                distance[self.distance_code_of(away)] += 1;
            }
        }
        code_lengths(&literal, LITERAL_LIMIT, &mut lengths);
        let mut distance_lengths = [0u8; 30];
        code_lengths(&distance, DISTANCE_LIMIT, &mut distance_lengths);
        let head = tables(&lengths, &distance_lengths);
        let mut price = head.bits + 3;
        for s in 0..286 {
            let extra = if s > 256 { LENGTH_EXTRA[s - 257] } else { 0 };
            price += u64::from(literal[s]) * u64::from(lengths[s] + extra);
        }
        for d in 0..30 {
            price += u64::from(distance[d]) * u64::from(distance_lengths[d] + DISTANCE_EXTRA[d]);
        }
        if price + price / 256 >= 8 * (block.len() as u64 + 5) {
            // Stored: a byte count is 16 bits, so a full block takes two.
            let parts = block.len().div_ceil(65535).max(1);
            for (i, part) in block.chunks(65535).chain(block.is_empty().then_some(&block[..0])).enumerate() {
                bits.put(last & u64::from(i + 1 == parts), 1);
                bits.put(0, 2);
                bits.align();
                bits.out.extend_from_slice(&(part.len() as u16).to_le_bytes());
                bits.out.extend_from_slice(&(!(part.len() as u16)).to_le_bytes());
                bits.out.extend_from_slice(part);
                bits.reserve(block.len() / 8 + 64);
            }
            return;
        }
        bits.put(last, 1);
        bits.put(2, 2);
        put_tables(bits, &head);
        let mut words = [0u32; 286];
        codes(&lengths, &mut words);
        // Code and length in one word, read once per literal.
        let mut packed = [0u32; 256];
        for i in 0..256 {
            packed[i] = words[i] << 8 | u32::from(lengths[i]);
        }
        let mut at = 0usize;
        if self.matches.is_empty() {
            put_literals(bits, &packed, block);
        } else {
            let mut distance_words = [0u32; 30];
            codes(&distance_lengths, &mut distance_words);
            for &(run, length, away) in &self.matches {
                put_literals(bits, &packed, &block[at..at + run as usize]);
                at += run as usize;
                if length == 0 {
                    continue;
                }
                let code = self.length_code[length as usize] as usize;
                bits.put(u64::from(words[257 + code]), u32::from(lengths[257 + code]));
                bits.put(u64::from(length - LENGTH_BASE[code]), u32::from(LENGTH_EXTRA[code]));
                let code = self.distance_code_of(away);
                bits.put(u64::from(distance_words[code]), u32::from(distance_lengths[code]));
                bits.put((u32::from(away) + 1 - u32::from(DISTANCE_BASE[code])).into(), u32::from(DISTANCE_EXTRA[code]));
                bits.flush();
                at += length as usize;
            }
        }
        bits.put(u64::from(words[256]), u32::from(lengths[256]));
        bits.flush();
    }

    /// The distance code of a distance stored minus one (32768 fits 16 bits that way).
    #[inline(always)]
    fn distance_code_of(&self, away: u16) -> usize {
        let d = away as usize;
        (if d < 256 { self.distance_code[d] } else { self.distance_code[256 + (d >> 7)] }) as usize
    }

    /// Whether the block is worth a search: four short samples, and the share of their bytes a match would cover.
    fn repeats(&mut self, input: &[u8], start: usize, end: usize) -> bool {
        const SAMPLE: usize = 1024;
        if end - start < 64 {
            return false;
        }
        let mut covered = 0;
        let mut looked = 0;
        let step = ((end - start) / 4).max(1);
        for part in 0..4 {
            let from = start + part * step;
            let to = (from + SAMPLE).min(end.saturating_sub(8)).min(from + step);
            let mut table = [0u16; 512];
            let mut at = from;
            while at < to {
                let word = word4(input, at);
                let slot = (word.wrapping_mul(0x9E37_79B1) >> 23) as usize;
                let seen = table[slot] as usize;
                table[slot] = (at - from + 1) as u16;
                if seen > 0 && word4(input, from + seen - 1) == word {
                    let n = agree(input, from + seen - 1, at, (to + 8 - at).min(MAX_MATCH));
                    covered += n;
                    at += n;
                } else {
                    at += 1;
                }
            }
            looked += to.saturating_sub(from);
        }
        covered * 16 > looked
    }

    /// Greedy matches of the block, and the literal counts less what they cover.
    fn search(&mut self, input: &[u8], start: usize, end: usize, literal: &mut [u32; 286]) {
        self.matches.clear();
        let mut at = start;
        let mut run_from = start;
        let mut misses = 0u32;
        let stop = end.saturating_sub(MIN_MATCH);
        while at <= stop && at + 4 <= input.len() {
            let word = word4(input, at);
            let slot = hash(word);
            let seen = self.heads[slot] as usize;
            self.heads[slot] = at as u32 + 1;
            if seen > 0 && at + 1 - seen <= WINDOW && word4(input, seen - 1) == word {
                let from = seen - 1;
                let mut length = 4 + agree(input, from + 4, at + 4, (end - at).min(MAX_MATCH) - 4);
                let (mut to, mut from) = (at, from);
                // Bytes before it that agree too (skipped over while nothing matched).
                while to > run_from && from > 0 && length < MAX_MATCH && input[to - 1] == input[from - 1] {
                    to -= 1;
                    from -= 1;
                    length += 1;
                }
                self.matches.push(((to - run_from) as u32, length as u16, (to - from - 1) as u16));
                for &b in &input[to..to + length] {
                    literal[b as usize] -= 1;
                }
                at = to + length;
                run_from = at;
                misses = 0;
                if at <= stop && at + 2 <= input.len() {
                    let before = at - 2;
                    self.heads[hash(word4(input, before))] = before as u32 + 1;
                }
            } else {
                misses += 1;
                at += 1 + (misses >> 6) as usize;
            }
        }
        if run_from < end {
            self.matches.push(((end - run_from) as u32, 0, 0));
        }
    }
}

#[inline(always)]
fn put_literals(bits: &mut Bits<'_>, packed: &[u32; 256], run: &[u8]) {
    let mut groups = run.chunks_exact(4);
    for g in &mut groups {
        for &b in g {
            let w = packed[b as usize];
            bits.put(u64::from(w >> 8), w & 255);
        }
        bits.flush();
    }
    for &b in groups.remainder() {
        let w = packed[b as usize];
        bits.put(u64::from(w >> 8), w & 255);
    }
    bits.flush();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    /// Every length around a block and a match limit, seven kinds of bytes, with and without planes: another
    /// inflate (zlib-rs) gives the input back, and an encoder that has been used gives the bytes a new one gives.
    #[test]
    fn every_stream_inflates_to_its_input() {
        let mut state = 12345u64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut used = Encoder::new();
        for n in [0usize, 1, 2, 3, 4, 5, 63, 64, 65, 255, 258, 259, 1000, 32768, 65535, 65536, 65537, 131070, 200_000, 700_001] {
            for kind in 0..7 {
                let bytes: Vec<u8> = (0..n)
                    .map(|i| match kind {
                        0 => 0,
                        1 => random() as u8,
                        2 => (random() % 3) as u8,
                        3 => (i / 700) as u8,
                        4 => if random() % 50 == 0 { random() as u8 } else { 7 },
                        5 => (random() as u8) & (random() as u8) & (random() as u8),
                        _ => (i % 251) as u8,
                    })
                    .collect();
                for plane in [0, n / 4] {
                    let (mut out, mut again) = (Vec::new(), Vec::new());
                    Encoder::new().zlib(&bytes, plane, &mut out);
                    used.zlib(&bytes, plane, &mut again);
                    assert!(out == again, "a used encoder writes other bytes: {n} {kind} {plane}");
                    let mut back = Vec::new();
                    flate2::read::ZlibDecoder::new(&out[..]).read_to_end(&mut back).unwrap();
                    assert!(back == bytes, "{n} bytes of kind {kind}, plane {plane}");
                }
            }
        }
    }
}
