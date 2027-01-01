//! Deterministic zlib framing for HRRR disposition receipts.
//! The entire encoded text participates in the evidence hash. In addition to
//! the RFC 1950/1951 wire format, preserve the level-9 parser, window slides,
//! symbol budget and Huffman tie order of the original one-shot encoder.
//! Only the single default window and byte input of this receipt are needed.
#![forbid(unsafe_code)]

const WINDOW: usize = 32768;
const LOOKAHEAD: usize = 258 + 3 + 1;
const FAR: usize = WINDOW - LOOKAHEAD;
// The previous encoder used the default 16K symbol buffer with one spare slot.
const TOKENS: usize = 16383;
const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

#[derive(Default)]
struct Bits {
    buf: Vec<u8>,
    word: u32,
    used: u8,
}

impl Bits {
    fn put(&mut self, v: usize, n: u8) {
        self.word |= (v as u32 & ((1 << n) - 1)) << self.used;
        self.used += n;
        while self.used >= 8 {
            self.buf.push(self.word as u8);
            self.word >>= 8;
            self.used -= 8;
        }
    }
    fn align(&mut self) {
        self.put(0, (8 - self.used) & 7);
    }
}

struct Book {
    lengths: Vec<u8>,
    codes: Vec<u16>,
}

impl Book {
    // Canonical prefix codes, reversed for the least-significant-bit-first stream.
    fn from_lengths(lengths: Vec<u8>) -> Self {
        let mut next = [0u16; 16];
        for &len in &lengths {
            next[len as usize] += 1;
        }
        let mut base = 0;
        for count in &mut next[1..] {
            let old = *count;
            *count = base;
            base = (base + old) << 1;
        }
        let codes = lengths
            .iter()
            .map(|&n| {
                if n == 0 {
                    return 0;
                }
                let v = &mut next[n as usize];
                *v += 1;
                (*v - 1).reverse_bits() >> (16 - n)
            })
            .collect();
        Self { lengths, codes }
    }

    fn write(&self, out: &mut Bits, sym: usize) {
        out.put(self.codes[sym] as usize, self.lengths[sym]);
    }

    fn cost(&self, freq: &[usize]) -> usize {
        self.lengths.iter().zip(freq).map(|(&l, &f)| l as usize * f).sum()
    }

    fn optimal(freq: &[usize], limit: usize) -> Self {
        // Retain the ordering of equal-weight subtrees. The code lengths,
        // including those of unused padding symbols, are serialized.
        let mut nodes: Vec<_> = freq.iter().map(|&f| (f, 0usize)).collect();
        let mut heap: Vec<_> = (0..freq.len()).filter(|&i| freq[i] != 0).collect();
        let mut width = heap.last().map_or(0, |&i| i + 1);
        while heap.len() < 2 {
            let dummy = if width < 3 {
                width += 1;
                width - 1
            } else {
                0
            };
            nodes[dummy].0 = 1;
            heap.push(dummy);
        }
        fn sift(q: &mut [usize], nodes: &[(usize, usize)], mut i: usize) {
            let x = q[i];
            while 2 * i + 1 < q.len() {
                let mut j = 2 * i + 1;
                if j + 1 < q.len() && nodes[q[j + 1]] <= nodes[q[j]] {
                    j += 1;
                }
                if nodes[x] <= nodes[q[j]] {
                    break;
                }
                q[i] = q[j];
                i = j;
            }
            q[i] = x;
        }
        for i in (0..heap.len() / 2).rev() {
            sift(&mut heap, &nodes, i);
        }
        let mut edges = Vec::new();
        while heap.len() > 1 {
            let x = heap.swap_remove(0);
            sift(&mut heap, &nodes, 0);
            let y = heap[0];
            heap[0] = nodes.len();
            edges.push((x, y));
            nodes.push((nodes[x].0 + nodes[y].0, 1 + nodes[x].1.max(nodes[y].1)));
            sift(&mut heap, &nodes, 0);
        }
        let mut lens = vec![0u8; nodes.len()];
        let mut counts = [0usize; 16];
        let mut overflow = 0i32;
        for (k, &(x, y)) in edges.iter().enumerate().rev() {
            for i in [x, y] {
                let depth = lens[freq.len() + k] as usize + 1;
                if depth > limit {
                    overflow += 1;
                }
                lens[i] = depth.min(limit) as u8;
                if i < freq.len() {
                    counts[lens[i] as usize] += 1;
                }
            }
        }
        // Split shorter codes to fit the format's depth limit. Assign the
        // resulting longest codes to leaves removed from the queue first.
        if overflow > 0 {
            while overflow > 0 {
                let b = (1..limit).rev().find(|&b| counts[b] > 0).unwrap();
                counts[b] -= 1;
                counts[b + 1] += 2;
                counts[limit] -= 1;
                overflow -= 2;
            }
            let mut leaves = edges
                .iter()
                .flat_map(|&(x, y)| [x, y])
                .filter(|&x| x < freq.len());
            for b in (1..=limit).rev() {
                for _ in 0..counts[b] {
                    lens[leaves.next().unwrap()] = b as u8;
                }
            }
        }
        lens.truncate(width);
        Self::from_lengths(lens)
    }
}

// RFC 1951 §3.2.7, with runs restarted at the distance alphabet.
fn runs(lens: &[u8], out: &mut Vec<(usize, usize, u8)>) {
    let mut i = 0;
    while i < lens.len() {
        let a = lens[i];
        let mut n = lens[i..].iter().take_while(|&&b| b == a).count();
        i += n;
        if a == 0 {
            while n >= 11 {
                let k = n.min(138);
                out.push((18, k - 11, 7));
                n -= k;
            }
            if n >= 3 {
                out.push((17, n - 3, 3));
                n = 0;
            }
        } else {
            out.push((a as usize, 0, 0));
            n -= 1;
            while n >= 3 {
                let k = n.min(6);
                out.push((16, k - 3, 2));
                n -= k;
            }
        }
        for _ in 0..n {
            out.push((a as usize, 0, 0));
        }
    }
}

#[derive(Default)]
struct Token {
    symbol: usize,
    len: usize,
    lbits: u8,
    distance: usize,
    ds: usize,
    dbits: u8,
}

impl Token {
    // Each doubling of length adds four codes, each doubling of
    // distance adds two. The longest match has a single dedicated code.
    fn copy(len: usize, distance: usize) -> Self {
        let x = len - 3;
        let y = distance - 1;
        let lbits = if len == 258 { 0 } else { x.max(4).ilog2() as u8 - 2 };
        let symbol = if len == 258 {
            285
        } else {
            257 + 4 * lbits as usize + (x >> lbits)
        };
        let dbits = y.max(2).ilog2() as u8 - 1;
        let ds = 2 * dbits as usize + (y >> dbits);
        Self {
            symbol,
            len: x,
            lbits,
            distance: y,
            ds,
            dbits,
        }
    }
}

fn block(out: &mut Bits, tokens: &[Token], raw: Option<&[u8]>, last: bool) {
    let mut lf = [0usize; 286];
    let mut df = [0usize; 30];
    lf[256] = 1;
    let mut extra = 0;
    for t in tokens {
        lf[t.symbol] += 1;
        if t.symbol > 256 {
            df[t.ds] += 1;
            extra += (t.lbits + t.dbits) as usize;
        }
    }
    let lit = Book::optimal(&lf, 15);
    let dist = Book::optimal(&df, 15);
    let mut pairs = Vec::new();
    runs(&lit.lengths, &mut pairs);
    runs(&dist.lengths, &mut pairs);
    let mut cf = [0usize; 19];
    for &(c, ..) in &pairs {
        cf[c] += 1;
    }
    let mut cl = Book::optimal(&cf, 7);
    cl.lengths.resize(19, 0);
    let ncl = (ORDER.iter().rposition(|&i| cl.lengths[i] > 0).unwrap() + 1).max(4);
    let header = 14 + 3 * ncl + cl.cost(&cf) + pairs.iter().map(|p| p.2 as usize).sum::<usize>();
    let fixed_lit = Book::from_lengths(
        (0..288)
            .map(|s| match s {
                0..=143 => 8,
                144..=255 => 9,
                256..=279 => 7,
                _ => 8,
            })
            .collect(),
    );
    let fixed_dist = Book::from_lengths(vec![5; 32]);
    let fixed = (3 + extra + fixed_lit.cost(&lf) + fixed_dist.cost(&df)).div_ceil(8);
    let dynamic = (3 + extra + header + lit.cost(&lf) + dist.cost(&df)).div_ceil(8);
    // Break cost ties in bytes, preferring a stored block, then fixed codes.
    out.put(last as usize, 1);
    if let Some(raw) = raw.filter(|p| p.len() + 4 <= fixed.min(dynamic)) {
        out.put(0, 2);
        out.align();
        out.put(raw.len(), 16);
        out.put(!raw.len(), 16);
        out.buf.extend_from_slice(raw);
        return;
    }
    let (lit, dist) = if fixed <= dynamic {
        out.put(1, 2);
        (fixed_lit, fixed_dist)
    } else {
        out.put(2, 2);
        out.put(lit.lengths.len() - 257, 5);
        out.put(dist.lengths.len() - 1, 5);
        out.put(ncl - 4, 4);
        for &i in &ORDER[..ncl] {
            out.put(cl.lengths[i] as usize, 3);
        }
        for (c, value, bits) in pairs {
            cl.write(out, c);
            out.put(value, bits);
        }
        (lit, dist)
    };
    for t in tokens {
        lit.write(out, t.symbol);
        if t.symbol > 256 {
            out.put(t.len, t.lbits);
            dist.write(out, t.ds);
            out.put(t.distance, t.dbits);
        }
    }
    lit.write(out, 256);
}

struct Dictionary {
    first: Vec<usize>,
    back: Vec<usize>,
}

impl Dictionary {
    #[inline]
    fn insert(&mut self, b: &[u8], i: usize) -> usize {
        if i + 2 >= b.len() {
            return 0;
        }
        let h = ((b[i] as usize) << 10 ^ (b[i + 1] as usize) << 5 ^ b[i + 2] as usize) & 32767;
        let head = std::mem::replace(&mut self.first[h], i);
        self.back[i & (WINDOW - 1)] = head;
        head
    }
    // Search newest matches first. Only a strictly longer match can
    // displace the one pending from the preceding input position.
    fn longest(&self, b: &[u8], i: usize, mut j: usize, prev: usize, base: usize) -> (usize, usize) {
        let n = (b.len() - i).min(258);
        if prev >= n || j <= base || i - j > FAR {
            return (0, 0);
        }
        let limit = i.saturating_sub(FAR).max(base);
        let mut best = prev.max(2);
        let mut found = 0;
        let here = &b[i..i + n];
        for _ in 0..if prev >= 32 { 1024 } else { 4096 } {
            let there = &b[j..j + n];
            if there[best] == here[best] && there[best - 1] == here[best - 1] && there[..2] == here[..2] {
                let mut k = 2;
                while k + 8 <= n && here[k..k + 8] == there[k..k + 8] {
                    k += 8;
                }
                while k < n && here[k] == there[k] {
                    k += 1;
                }
                if k > best {
                    found = i - j;
                    best = k;
                    if best == n {
                        break;
                    }
                }
            }
            j = self.back[j & (WINDOW - 1)];
            if j <= limit {
                break;
            }
        }
        if found == 0 || (best == 3 && found > 4096) {
            (0, 0)
        } else {
            (best, found)
        }
    }
}

/// Encode the byte planes of a hydrometeor receipt as one zlib stream.
pub fn encode(data: &[u8]) -> Vec<u8> {
    let mut out = Bits::default();
    out.buf.extend_from_slice(&[0x78, 0xda]);
    let mut dict = Dictionary {
        first: vec![0; WINDOW],
        back: vec![0; WINDOW],
    };
    let mut tokens = Vec::with_capacity(TOKENS);
    let mut base = 0;
    let mut begin = 0;
    let mut i = 0;
    let mut pending = false;
    let mut prev = (0, 0);
    while i < data.len() {
        // Position zero is the empty-chain sentinel in each rebased
        // window. Preserve its exclusion while using absolute positions.
        let slide = base + WINDOW + FAR;
        if i > slide || (i == slide && data.len() - i < LOOKAHEAD) {
            base += WINDOW;
        }
        let head = dict.insert(data, i);
        let new = dict.longest(data, i, head, prev.0, base);
        if prev.0 >= 3 && new.0 <= prev.0 {
            tokens.push(Token::copy(prev.0, prev.1));
            let end = i + prev.0 - 1;
            for p in i + 1..end {
                dict.insert(data, p);
            }
            i = end;
            pending = false;
            prev = (0, 0);
        } else {
            if pending {
                tokens.push(Token {
                    symbol: data[i - 1] as usize,
                    ..Token::default()
                });
            }
            i += 1;
            pending = true;
            prev = new;
        }
        if tokens.len() == TOKENS {
            let end = i - pending as usize;
            block(
                &mut out,
                &tokens,
                (begin >= base).then(|| &data[begin..end]),
                false,
            );
            begin = end;
            tokens.clear();
        }
    }
    if pending {
        tokens.push(Token {
            symbol: data[i - 1] as usize,
            ..Token::default()
        });
    }
    block(&mut out, &tokens, (begin >= base).then(|| &data[begin..]), true);
    out.align();
    // Adler-32, reducing before either accumulator can overflow.
    let (mut a, mut c) = (1u32, 0u32);
    for part in data.chunks(5552) {
        for &byte in part {
            a += byte as u32;
            c += a;
        }
        a %= 65521;
        c %= 65521;
    }
    out.buf.extend_from_slice(&((c << 16) | a).to_be_bytes());
    out.buf
}
