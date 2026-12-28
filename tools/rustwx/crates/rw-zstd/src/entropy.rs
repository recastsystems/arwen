//! The two entropy coders of the format: finite state entropy tables and Huffman codes of at most eleven bits.

/// Bits written from the lowest of the first byte up, as the format's streams lie; the decoder reads them from the end.
pub struct Bits<'a> {
    pub out: &'a mut Vec<u8>,
    held: u64,
    count: u32,
}

impl<'a> Bits<'a> {
    pub fn new(out: &'a mut Vec<u8>) -> Self {
        Bits { out, held: 0, count: 0 }
    }
    /// The low `count` bits of `value`; at most 56 between two calls of [`Bits::flush`].
    #[inline(always)]
    pub fn put(&mut self, value: u64, count: u32) {
        debug_assert!(count < 57 && self.count + count <= 64);
        self.held |= (value & ((1u64 << count) - 1)) << self.count;
        self.count += count;
    }
    #[inline(always)]
    pub fn flush(&mut self) {
        let whole = (self.count >> 3) as usize;
        self.out.extend_from_slice(&self.held.to_le_bytes()[..whole]);
        self.held = if whole == 8 { 0 } else { self.held >> (whole * 8) };
        self.count &= 7;
    }
    /// The bits left over, filled up with zeros to a whole byte.
    pub fn pad(mut self) {
        self.flush();
        if self.count > 0 {
            self.out.push(self.held as u8);
        }
    }
    /// The one bit that marks where a stream ends, and the padding.
    pub fn close(mut self) {
        self.flush();
        self.put(1, 1);
        self.pad();
    }
}

#[derive(Clone, Copy, Default)]
struct Step {
    bits: u32,
    find: i32,
}

/// An FSE table for writing.  `log` 0 is the table of one symbol, which costs no bits.
pub struct Fse {
    pub log: u32,
    next: Vec<u16>,
    steps: Vec<Step>,
}

impl Fse {
    pub fn one() -> Self {
        Fse { log: 0, next: Vec::new(), steps: Vec::new() }
    }

    /// The table of normalised counts, which sum to `1 << log` (-1 counts one, for a symbol rarer than that).
    pub fn of(norm: &[i16], log: u32) -> Self {
        let size = 1usize << log;
        let (step, mask) = ((size >> 1) + (size >> 3) + 3, size - 1);
        let mut symbols = vec![0u8; size];
        let mut from = vec![0usize; norm.len() + 1];
        let mut high = size;
        for (symbol, &n) in norm.iter().enumerate() {
            from[symbol + 1] = from[symbol] + n.unsigned_abs() as usize;
            if n == -1 {
                high -= 1;
                symbols[high] = symbol as u8;
            }
        }
        let mut at = 0;
        for (symbol, &n) in norm.iter().enumerate() {
            for _ in 0..n.max(0) {
                symbols[at] = symbol as u8;
                at = (at + step) & mask;
                while at >= high && high < size {
                    at = (at + step) & mask;
                }
            }
        }
        let mut next = vec![0u16; size];
        for (state, &symbol) in symbols.iter().enumerate() {
            next[from[symbol as usize]] = (size + state) as u16;
            from[symbol as usize] += 1;
        }
        let mut total = 0i32;
        let steps = norm
            .iter()
            .map(|&n| match n {
                0 => Step::default(),
                -1 | 1 => {
                    total += 1;
                    Step { bits: (log << 16) - (1 << log), find: total - 2 }
                }
                n => {
                    let most = log - (n as u32 - 1).ilog2();
                    total += i32::from(n);
                    Step { bits: (most << 16) - ((n as u32) << most), find: total - 2 * i32::from(n) }
                }
            })
            .collect();
        Fse { log, next, steps }
    }

    #[inline(always)]
    pub fn start(&self, symbol: u8) -> u32 {
        if self.log == 0 {
            return 0;
        }
        let step = self.steps[symbol as usize];
        let bits = (step.bits + (1 << 15)) >> 16;
        let value = (bits << 16) - step.bits;
        u32::from(self.next[((value >> bits) as i32 + step.find) as usize])
    }

    #[inline(always)]
    pub fn put(&self, state: &mut u32, symbol: u8, bits: &mut Bits) {
        if self.log == 0 {
            return;
        }
        let step = self.steps[symbol as usize];
        let count = (*state + step.bits) >> 16;
        bits.put(u64::from(*state), count);
        *state = u32::from(self.next[((*state >> count) as i32 + step.find) as usize]);
    }

    #[inline(always)]
    pub fn end(&self, state: u32, bits: &mut Bits) {
        bits.put(u64::from(state), self.log);
    }
}

/// The table size for `total` symbols up to `last`.
pub fn fse_log(most: u32, total: usize, last: usize) -> u32 {
    let by_length = ((total - 1).max(1).ilog2()).saturating_sub(2);
    let least = (total.ilog2() + 1).min(last.max(1).ilog2() + 2);
    most.min(by_length).max(least).clamp(5, most.max(5))
}

/// `counts` scaled to sum to `1 << log`, no present symbol below one.
pub fn normalise(counts: &[u32], total: usize, log: u32) -> Vec<i16> {
    let size = 1i64 << log;
    let mut norm: Vec<i16> = counts
        .iter()
        .map(|&n| if n == 0 { 0 } else { ((i64::from(n) * size + total as i64 / 2) / total as i64).max(1) as i16 })
        .collect();
    let mut over = norm.iter().map(|&n| i64::from(n)).sum::<i64>() - size;
    while over != 0 {
        // One slot at a time goes where it changes the cost least: from or to the symbol that has the most.
        let (at, _) = norm.iter().enumerate().max_by_key(|&(_, &n)| n).expect("a symbol");
        let change = if over > 0 { -(over.min((i64::from(norm[at]) / 4).max(1))) } else { -over };
        norm[at] += change as i16;
        over += change;
    }
    norm
}

/// The normalised counts as a table description.
pub fn put_norm(norm: &[i16], log: u32, out: &mut Vec<u8>) {
    let mut bits = Bits::new(out);
    bits.put(u64::from(log - 5), 4);
    let size = 1i32 << log;
    let (mut left, mut threshold, mut width) = (size + 1, size, log + 1);
    let (mut symbol, mut after_none) = (0, false);
    while symbol < norm.len() && left > 1 {
        if after_none {
            let mut start = symbol;
            while symbol < norm.len() && norm[symbol] == 0 {
                symbol += 1;
            }
            if symbol == norm.len() {
                break;
            }
            while symbol >= start + 3 {
                start += 3;
                bits.put(3, 2);
                bits.flush();
            }
            bits.put((symbol - start) as u64, 2);
        }
        let n = i32::from(norm[symbol]);
        symbol += 1;
        let most = 2 * threshold - 1 - left;
        left -= n.abs();
        let mut value = n + 1;
        if value >= threshold {
            value += most;
        }
        bits.put(value as u64, width - u32::from(value < most));
        bits.flush();
        after_none = n == 0;
        while left < threshold {
            width -= 1;
            threshold >>= 1;
        }
    }
    bits.pad();
}

/// What `counts` cost in a table of `norm`, in bits; none where a present symbol has no place in it.
pub fn cost(counts: &[u32], norm: &[i16], log: u32) -> Option<f64> {
    let mut sum = 0.0;
    for (symbol, &n) in counts.iter().enumerate().filter(|&(_, &n)| n > 0) {
        let share = norm.get(symbol).copied().filter(|&share| share != 0)?;
        sum += f64::from(n) * (f64::from(log) - f64::from(share.unsigned_abs()).log2());
    }
    Some(sum)
}

pub const HUFFMAN_BITS: u8 = 11;

/// A Huffman code: for every byte its word and its length.
pub struct Huffman {
    word: [u16; 256],
    length: [u8; 256],
    last: usize,
    most: u8,
}

impl Huffman {
    /// The code of `counts`, of which at least two are not zero.
    pub fn of(counts: &[u32; 256]) -> Self {
        let mut present: Vec<(u32, u8)> = (0..256).filter(|&s| counts[s] > 0).map(|s| (counts[s], s as u8)).collect();
        present.sort_unstable();
        let count = present.len();
        // Two queues: the leaves in order and the pairs as they are made, which come in order of themselves.
        let mut weight: Vec<u64> = present.iter().map(|&(n, _)| u64::from(n)).collect();
        let mut parent = vec![0usize; 2 * count - 1];
        let (mut leaf, mut pair) = (0, count);
        for made in count..2 * count - 1 {
            let mut sum = 0;
            for _ in 0..2 {
                let take_leaf = leaf < count && (pair >= made || weight[leaf] <= weight[pair]);
                let taken = if take_leaf { &mut leaf } else { &mut pair };
                sum += weight[*taken];
                parent[*taken] = made;
                *taken += 1;
            }
            weight.push(sum);
        }
        let mut depth = vec![0u8; 2 * count - 1];
        for node in (0..2 * count - 2).rev() {
            depth[node] = depth[parent[node]].saturating_add(1);
        }
        // No code longer than the limit, and the code complete: the format leaves the last length to be worked out.
        let full = 1u32 << HUFFMAN_BITS;
        let share = |bits: u8| full >> bits;
        let mut used = 0;
        for bits in depth[..count].iter_mut() {
            *bits = (*bits).min(HUFFMAN_BITS);
            used += share(*bits);
        }
        while used > full {
            // The rarest symbol that can still be made longer, from the longest lengths on.
            let at = (0..count).filter(|&i| depth[i] < HUFFMAN_BITS).max_by_key(|&i| (depth[i], count - i)).expect("room");
            used -= share(depth[at]) - share(depth[at] + 1);
            depth[at] += 1;
        }
        while used < full {
            for at in (0..count).rev() {
                while depth[at] > 1 && used + share(depth[at]) <= full {
                    used += share(depth[at]);
                    depth[at] -= 1;
                }
            }
        }
        let mut length = [0u8; 256];
        for (at, &(_, symbol)) in present.iter().enumerate() {
            length[symbol as usize] = depth[at];
        }
        let most = *depth[..count].iter().max().expect("a symbol");
        let mut of_length = [0u16; HUFFMAN_BITS as usize + 2];
        length.iter().filter(|&&bits| bits > 0).for_each(|&bits| of_length[bits as usize] += 1);
        let mut first = [0u16; HUFFMAN_BITS as usize + 2];
        let mut low = 0;
        for bits in (1..=most as usize).rev() {
            first[bits] = low;
            low = (low + of_length[bits]) >> 1;
        }
        let mut word = [0u16; 256];
        for symbol in 0..256 {
            if length[symbol] > 0 {
                word[symbol] = first[length[symbol] as usize];
                first[length[symbol] as usize] += 1;
            }
        }
        let last = (0..256).rev().find(|&s| length[s] > 0).expect("a symbol");
        Huffman { word, length, last, most }
    }

    pub fn bits(&self, counts: &[u32; 256]) -> u64 {
        (0..256).map(|s| u64::from(counts[s]) * u64::from(self.length[s])).sum()
    }

    /// The description of the code; false where the format has no way to write it.
    pub fn describe(&self, out: &mut Vec<u8>) -> bool {
        let weights: Vec<u8> =
            self.length[..self.last].iter().map(|&bits| if bits == 0 { 0 } else { self.most + 1 - bits }).collect();
        let mut packed = Vec::new();
        let small = pack_weights(&weights, &mut packed) && packed.len() < 128;
        if small && (weights.len() > 128 || packed.len() < weights.len().div_ceil(2)) {
            out.push(packed.len() as u8);
            out.extend_from_slice(&packed);
            return true;
        }
        if weights.len() > 128 {
            return false;
        }
        out.push(127 + weights.len() as u8);
        out.extend(weights.chunks(2).map(|two| two[0] << 4 | two.get(1).copied().unwrap_or(0)));
        true
    }

    pub fn put(&self, data: &[u8], out: &mut Vec<u8>) {
        // Eleven bits a byte at the most, the end mark, and room for the eight bytes every store writes.
        let begin = out.len();
        out.resize(begin + data.len() * HUFFMAN_BITS as usize / 8 + 16, 0);
        let room = &mut out[begin..];
        let code: [u32; 256] = std::array::from_fn(|s| u32::from(self.word[s]) | u32::from(self.length[s]) << 16);
        let (mut at, mut held, mut count) = (0usize, 0u64, 0u32);
        let mut take = |four: &[u8]| {
            for &byte in four.iter().rev() {
                let word = code[byte as usize];
                held |= u64::from(word & 0xffff) << count;
                count += word >> 16;
            }
            room[at..at + 8].copy_from_slice(&held.to_le_bytes());
            at += (count >> 3) as usize;
            held >>= count & 56;
            count &= 7;
        };
        let mut fives = data.rchunks_exact(5);
        (&mut fives).for_each(&mut take);
        take(fives.remainder());
        held |= 1 << count;
        room[at] = held as u8;
        out.truncate(begin + at + 1);
    }
}

/// The weights of a Huffman code through an FSE table of their own, two states in turn; false where that cannot be.
fn pack_weights(weights: &[u8], out: &mut Vec<u8>) -> bool {
    if weights.len() < 3 {
        return false;
    }
    let mut counts = [0u32; HUFFMAN_BITS as usize + 2];
    weights.iter().for_each(|&w| counts[w as usize] += 1);
    let last = counts.iter().rposition(|&n| n > 0).expect("a weight");
    if counts[last] as usize == weights.len() || counts.iter().all(|&n| n <= 1) {
        return false;
    }
    let log = fse_log(6, weights.len(), last);
    let norm = normalise(&counts[..=last], weights.len(), log);
    put_norm(&norm, log, out);
    let table = Fse::of(&norm, log);
    let mut bits = Bits::new(out);
    let mut from = weights.iter().rev().copied();
    let mut take = || from.next();
    let (mut one, mut two);
    if weights.len() % 2 == 1 {
        one = table.start(take().expect("three weights"));
        two = table.start(take().expect("three weights"));
        table.put(&mut one, take().expect("three weights"), &mut bits);
    } else {
        two = table.start(take().expect("four weights"));
        one = table.start(take().expect("four weights"));
    }
    while let Some(weight) = take() {
        table.put(&mut two, weight, &mut bits);
        table.put(&mut one, take().expect("a pair"), &mut bits);
        bits.flush();
    }
    table.end(two, &mut bits);
    table.end(one, &mut bits);
    bits.close();
    true
}
