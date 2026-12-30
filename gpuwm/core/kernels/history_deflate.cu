// One zlib stream per chunk. All positions within a block are shuffled bytes.
using u8 = unsigned char;
using u32 = unsigned int;
using u64 = unsigned long long;
#define INLINE __device__ __forceinline__
#ifndef RAW_BLOCK
#define RAW_BLOCK 32768
#endif
constexpr int SPAN = 258;
constexpr int WARPS = 16;
constexpr int SPANS = (RAW_BLOCK + SPAN - 1) / SPAN;
constexpr u32 FULL = 0xffffffffu;
constexpr u32 MOD = 65521;

struct Chunk {
    const u8* src;
    u64 row, level;
    u32 w, h, inv_w, inv_h;
    u32 nx, ny, nk, elements, first, count;
};

struct Plan {
    u32 code[288];             // Histogram first, then reversed codes.
    u32 header[80];
    u32 start, stop;           // Payload in bits, excluding end of block.
    u32 reserved[10];
    u32 ends[SPANS][9];        // One bit per token end.
};

struct Stats {
    u32 sums, bytes, offset, checksum;
};

static_assert(sizeof(Chunk) == 64 && sizeof(Plan) + sizeof(Stats) == 6144);

INLINE Stats* stats(Plan* plans, u32 blocks) {
    return reinterpret_cast<Stats*>(plans + blocks);
}

INLINE u32 owner(const Chunk* chunks, u32 n) {
    u32 lo = 0;
    while (lo + 1 < n) {
        u32 mid = (lo + n) >> 1;
        if (chunks[mid].first <= blockIdx.x) lo = mid;
        else n = mid;
    }
    return lo;
}

// Schedule corresponding parts of the four byte planes close together.
INLINE u32 local_block(const Chunk& c) {
    u32 b = blockIdx.x - c.first, m = c.count / 4;
    return b < 4 * m ? (b & 3) * m + b / 4 : b;
}

INLINE u32 quotient(u32 i, u32 d, u32 inv) {
    u32 q = __umulhi(i, inv);
    return q + (i - q * d >= d);
}

INLINE u32 gather(const Chunk& c, u32 pos) {
    u32 n = c.elements;
    u32 plane = (pos >= n) + (pos >= 2*n) + (pos >= 3*n);
    u32 cell = pos - plane * n;
    u64 address = cell;
    if (c.row != c.w || c.level != c.w * c.h || c.nk * c.w * c.h != n) {
        u32 row = quotient(cell, c.w, c.inv_w);
        u32 k = quotient(row, c.h, c.inv_h);
        u32 x = cell - row * c.w, y = row - k * c.h;
        if (x >= c.nx || y >= c.ny || k >= c.nk) return 0;
        address = k * c.level + y * c.row + x;
    }
    return c.src[4 * address + plane];
}

INLINE u32 scan(u32 x) {
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        u32 y = __shfl_up_sync(FULL, x, d);
        if ((threadIdx.x & 31) >= d) x += y;
    }
    return x;
}

// Distance one. The low extra bits come directly from length - 3.
INLINE u32 length_symbol(u32 length) {
    if (length == 258) return 285;
    u32 v = length - 3;
    if (v < 8) return 257 + v;
    u32 e = 29 - __clz(v);
    return 257 + 4 * e + (v >> e);
}

INLINE u32 extra_bits(u32 sym) {
    return sym >= 265 && sym < 285 ? (sym - 261) / 4 : 0;
}

// Distance back to the preceding end, even across empty stripes.
INLINE u32 token_length(u32 ends, u32 lane, u32& carry) {
    u32 before = ends & ((1u << lane) - 1);
    u32 length = before ? lane + __clz(before) - 31 : lane + carry;
    carry = ends ? __clz(ends) + 1 : carry + 32;
    return length;
}

extern "C" __global__ void __launch_bounds__(512) history_count(
    const Chunk* chunks, u32 n, Plan* plans, u32 blocks)
{
    __shared__ u32 freq[WARPS][288], sums[2][WARPS];
    const Chunk c = chunks[owner(chunks, n)];
    u32 b = local_block(c), id = c.first + b;
    u32 base = b * RAW_BLOCK, size = min(u32(RAW_BLOCK), 4 * c.elements - base);
    u32 t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = lane; i < 288; i += 32) freq[warp][i] = 0;
    __syncwarp();
    u32 a = 0, s = 0;
    for (u32 span = warp; span * SPAN < size; span += WARPS) {
        u32 pos = span * SPAN, left = min(258u, size - pos);
        u32 value[9], diff[10];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u32 at = 32 * i + lane;
            value[i] = at < left ? gather(c, base + pos + at) : 0;
        }
        // The ninth load supplies the lookbehind and two tail bytes.
        u32 edge = 0;
        if (!lane && pos) edge = gather(c, base + pos - 1);
        if (lane && lane <= 2 && lane + 255 < left)
            edge = gather(c, base + pos + 255 + lane);
        value[8] = __shfl_down_sync(FULL, edge, 1);
        if (lane >= 2) value[8] = 0;
        u32 prev = __shfl_sync(FULL, edge, 0);
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            u32 v = value[i], at = i * 32 + lane;
            a += v;
            s += v * (size - pos - at);
            u32 prior = __shfl_up_sync(FULL, v, 1);
            if (!lane) prior = prev;
            prev = __shfl_sync(FULL, v, 31);
            diff[i] = __ballot_sync(FULL, v != prior || pos + at == 0 || at >= left);
        }
        diff[9] = FULL;
        u32 carry = 1, saved = 0, prior_bit = 1;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            // End at a change, just before a change, or inside a pair
            // of repeats too short for a match.
            u32 d = diff[i], next = diff[i+1];
            u32 ends = d | (d >> 1) | (next << 31)
                     | (((d << 1) | prior_bit) & ((d >> 2) | (next << 30)));
            prior_bit = d >> 31;
            ends &= __ballot_sync(FULL, i * 32 + lane < left);
            if (lane == i) saved = ends;
            u32 len = token_length(ends, lane, carry);
            if ((ends >> lane) & 1) {
                u32 sym = len == 1 ? value[i] : length_symbol(len);
                atomicAdd(&freq[warp][sym], 1u);
            }
        }
        if (lane < 9) plans[id].ends[span][lane] = saved;
    }
    // At most 72 byte contributions per lane before reduction.
    a = __reduce_add_sync(FULL, a);
    s = __reduce_add_sync(FULL, s % MOD);
    if (!lane) {
        sums[0][warp] = a;
        sums[1][warp] = s;
    }
    __syncthreads();
    if (t < 288) {
        u32 total = t == 256;
        #pragma unroll
        for (int i = 0; i < WARPS; ++i) total += freq[i][t];
        plans[id].code[t] = total;
    }
    if (!warp) {
        a = __reduce_add_sync(FULL, lane < WARPS ? sums[0][lane] : 0u);
        s = __reduce_add_sync(FULL, lane < WARPS ? sums[1][lane] : 0u);
        if (!lane) stats(plans, blocks)[id].sums = (s % MOD << 16) | (a % MOD);
    }
}

// Leaves sorted by (frequency, symbol) and a FIFO of internal nodes.
struct Tree {
    u32 leaf[288], parent[288], node[288];

    INLINE void lengths(int n, u32* lens, int limit) {
        // Halving with round-up preserves order and converges to equal weights.
        for (int shift = 0; ; ++shift) {
            int head = 0, next = 0;
            for (int i = 0; i < n - 1; ++i) {
                u32 sum = 0;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    u32 weight = next < n ? 1 + (((leaf[next] >> 9) - 1) >> shift) : FULL;
                    if (head == i || weight <= node[head]) {
                        sum += weight;
                        parent[next++] = i;
                    } else {
                        sum += node[head];
                        node[head++] = i;
                    }
                }
                node[i] = sum;
            }
            node[n - 2] = 0;
            for (int i = n - 3; i >= 0; --i) node[i] = 1 + node[node[i]];
            if (node[parent[0]] + 1 <= limit) break;
        }
        for (int i = 0; i < n; ++i) lens[leaf[i] & 511] = node[parent[i]] + 1;
    }
};

INLINE u32 codeword(u32 code, u32 bits) {
    return (bits << 16) | (__brev(code) >> (32 - bits));
}

INLINE u32 fixed_code(u32 sym) {
    if (sym < 144) return codeword(48 + sym, 8);
    if (sym < 256) return codeword(400 + sym - 144, 9);
    if (sym < 280) return codeword(sym - 256, 7);
    return codeword(192 + sym - 280, 8);
}

INLINE void canonical(const u32* lens, int n, u32* codes, u32* bins) {
    for (int i = 0; i <= 15; ++i) bins[i] = 0;
    for (int i = 0; i < n; ++i) ++bins[lens[i]];
    u32 first = 0;
    for (int i = 1; i <= 15; ++i) {
        u32 count = bins[i];
        bins[i] = first;
        first = (first + count) << 1;
    }
    for (int i = 0; i < n; ++i) {
        u32 len = lens[i];
        codes[i] = len ? codeword(bins[len]++, len) : 0;
    }
}

__constant__ u8 cl_order[19] = {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};

struct Header {
    u32 word[80], bits;
    u32 seq[288], freq[19], lens[19], code[19], bins[16];

    INLINE void put(u32 value, u32 width) {
        u32 i = bits >> 5, shift = bits & 31;
        word[i] |= value << shift;
        if (shift + width > 32) word[i+1] = value >> (32 - shift);
        bits += width;
    }

    INLINE void build(u32* ll, Tree& tree, bool last) {
        int top = 285;
        while (!ll[top]) --top;
        ll[top+1] = 1;  // Only distance one.
        for (int i = 0; i < 19; ++i) freq[i] = lens[i] = 0;
        int tokens = 0;
        for (int i = 0; i < top + 2; ) {
            u32 len = ll[i];
            int end = i + 1;
            while (end < top + 2 && ll[end] == len) ++end;
            bool first = true;
            while (i < end) {
                int left = end - i;
                u32 sym = len, extra = 0;
                if (!len && left >= 11) {
                    sym = 18;
                    extra = min(left, 138) - 11;
                    i += extra + 11;
                } else if (!len && left >= 3) {
                    sym = 17;
                    extra = left - 3;
                    i = end;
                } else if (len && !first && left >= 3) {
                    sym = 16;
                    extra = min(left, 6) - 3;
                    i += extra + 3;
                } else {
                    ++i;
                }
                first = false;
                seq[tokens++] = sym | (extra << 5);
                ++freq[sym];
            }
        }
        ll[top+1] = 0;
        int count = 0;
        for (int i = 0; i < 19; ++i) {
            if (!freq[i]) continue;
            u32 key = (freq[i] << 9) | i;
            int j = count++;
            while (j && key < tree.leaf[j-1]) {
                tree.leaf[j] = tree.leaf[j-1];
                --j;
            }
            tree.leaf[j] = key;
        }
        if (count == 1) {
            lens[tree.leaf[0] & 511] = 1;
            lens[(tree.leaf[0] & 511) == 0 ? 1 : 0] = 1;
        } else {
            tree.lengths(count, lens, 7);
        }
        canonical(lens, 19, code, bins);
        int nc = 19;
        while (nc > 4 && !lens[cl_order[nc-1]]) --nc;
        bits = 0;
        put(4 | u32(last) | ((top - 256) << 3) | ((nc - 4) << 13), 17);
        for (int i = 0; i < nc; ++i) put(lens[cl_order[i]], 3);
        for (int i = 0; i < tokens; ++i) {
            u32 sym = seq[i] & 31, c = code[sym];
            u32 width = sym == 18 ? 7 : sym == 17 ? 3 : sym == 16 ? 2 : 0;
            put((c & 65535) | ((seq[i] >> 5) << (c >> 16)), (c >> 16) + width);
        }
    }
};

// Append an empty stored block to align a nonfinal coded block.
INLINE u32 coded_size(u32 bits, bool last) {
    return ((bits + (last ? 0 : 3) + 7) >> 3) + (last ? 0 : 4);
}

extern "C" __global__ void history_codes(
    const Chunk* chunks, u32 n, Plan* plans, u32 blocks)
{
    __shared__ Tree tree;
    __shared__ Header header;
    __shared__ u32 key[288], lens[288], table[288];
    u32 t = threadIdx.x, id = blockIdx.x;
    const Chunk c = chunks[owner(chunks, n)];
    u32 b = id - c.first;
    bool last = b + 1 == c.count;
    u32 size = min(u32(RAW_BLOCK), 4 * c.elements - b * RAW_BLOCK);
    Plan& p = plans[id];
    u32 count = 0;
    for (int i = t; i < 80; i += 32) header.word[i] = 0;
    for (int i = t; i < 288; i += 32) {
        u32 f = p.code[i];
        key[i] = f ? (f << 9) | i : FULL;
        lens[i] = 0;
        count += f != 0;
    }
    count = __reduce_add_sync(FULL, count);
    __syncwarp();
    for (int i = t; i < 288; i += 32) {
        u32 k = key[i];
        if (k == FULL) continue;
        int rank = 0;
        #pragma unroll 16
        for (int j = 0; j < 288; ++j) rank += key[j] < k;
        tree.leaf[rank] = k;
    }
    __syncwarp();
    if (!t) {
        tree.lengths(count, lens, 15);
        canonical(lens, 286, table, header.bins);
        header.build(lens, tree, last);
    }
    __syncwarp();
    u32 dynamic_bits = 0, fixed_bits = 0;
    for (int i = t; i < 286; i += 32) {
        u32 f = key[i] == FULL ? 0 : key[i] >> 9;
        u32 extra = extra_bits(i);
        dynamic_bits += f * (lens[i] + extra + (i > 256 ? 1 : 0));
        fixed_bits += f * ((fixed_code(i) >> 16) + extra + (i > 256 ? 5 : 0));
    }
    dynamic_bits = __reduce_add_sync(FULL, dynamic_bits) + header.bits;
    fixed_bits = __reduce_add_sync(FULL, fixed_bits) + 3;
    bool fixed = fixed_bits <= dynamic_bits;
    u32 bits = fixed ? fixed_bits : dynamic_bits;
    u32 bytes = coded_size(bits, last);
    bool stored = bytes >= size + 5;
    if (!t) {
        stats(plans, blocks)[id].bytes = stored ? size + 5 : bytes;
        p.start = stored ? 0 : fixed ? 3 : header.bits;
        p.stop = bits - (fixed ? 7 : lens[256]);
        if (fixed) p.header[0] = 2 | u32(last);
    }
    if (stored) return;
    if (!fixed) {
        for (int i = t; i * 32 < header.bits; i += 32) p.header[i] = header.word[i];
    }
    for (int i = t; i < 286; i += 32) {
        u32 code = fixed ? fixed_code(i) : table[i];
        // The distance code is zero in both alphabets.
        if (i > 256) code += ((fixed ? 5u : 1u) + extra_bits(i)) << 16;
        p.code[i] = code;
    }
}

// One warp scans a chunk. Combine byte sums with their remaining distances.
extern "C" __global__ void history_offsets(
    const Chunk* chunks, u32 n, Plan* plans, u32 blocks, u32* bounds)
{
    __shared__ u32 sizes[WARPS];
    Stats* st = stats(plans, blocks);
    u32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    u32 base = 0;
    for (u32 group = 0; group < n; group += WARPS) {
        u32 i = group + warp, bytes = 0;
        if (i < n) {
            const Chunk c = chunks[i];
            u32 a = 0, s = 0, raw = 4 * c.elements;
            bytes = 2;
            for (u32 k = 0; k < c.count; k += 32) {
                u32 b = k + lane, id = c.first + b, len = 0;
                if (b < c.count) {
                    len = st[id].bytes;
                    u32 sums = st[id].sums;
                    u32 after = raw - min(raw, (b + 1) * RAW_BLOCK);
                    a += sums & 65535;
                    s += ((sums >> 16) + (after % MOD) * (sums & 65535)) % MOD;
                }
                u32 prefix = scan(len);
                if (b < c.count) st[id].offset = bytes + prefix - len;
                bytes += __shfl_sync(FULL, prefix, 31);
            }
            bytes += 4;
            a = (1 + __reduce_add_sync(FULL, a)) % MOD;
            s = (raw + __reduce_add_sync(FULL, s)) % MOD;
            if (!lane) st[c.first + c.count - 1].checksum = (s << 16) | a;
        }
        if (!lane) sizes[warp] = bytes;
        __syncthreads();
        u32 v = lane < WARPS ? sizes[lane] : 0;
        u32 start = base + __reduce_add_sync(FULL, lane < warp ? v : 0u);
        base += __reduce_add_sync(FULL, v);
        if (!lane && i < n) {
            bounds[i] = start;
            if (i + 1 == n) bounds[n] = base;
        }
        __syncthreads();
    }
}

INLINE void insert_bits(u32* out, u32 pos, u32 value, u32 width) {
    if (!value) return;
    u32 shift = pos & 31;
    atomicOr(out + (pos >> 5), value << shift);
    if (shift + width > 32) atomicOr(out + (pos >> 5) + 1, value >> (32 - shift));
}

// The high byte holds the bit count, including any distance bits.
INLINE u32 match_code(const u32* table, u32 length, bool fixed) {
    u32 sym = length_symbol(length), extra = extra_bits(sym);
    u32 c = table[sym], bits = c >> 16;
    u32 low = (length - 3) & ((1u << extra) - 1);
    u32 shift = bits - extra - (fixed ? 5 : 1);
    return (bits << 24) | (c & 65535) | (low << shift);
}

extern "C" __global__ void __launch_bounds__(512) history_write(
    const Chunk* chunks, u32 n, Plan* plans, u32 blocks, const u32* bounds, u8* data)
{
    __shared__ u32 out[RAW_BLOCK / 4 + 2], table[288], totals[WARPS];
    u32 t = threadIdx.x, lane = t & 31, warp = t >> 5;
    u32 i = owner(chunks, n);
    const Chunk c = chunks[i];
    u32 b = local_block(c), id = c.first + b;
    u32 base = b * RAW_BLOCK, size = min(u32(RAW_BLOCK), 4 * c.elements - base);
    bool last = b + 1 == c.count;
    const Plan& p = plans[id];
    const Stats& st = stats(plans, blocks)[id];
    u32 bytes = st.bytes, start = p.start;
    u8* dst = data + bounds[i] + st.offset;
    if (!t) {
        if (!b) {
            dst[-2] = 0x78;
            dst[-1] = 0x01;
        }
        if (last) {
            u32 check = st.checksum;
            #pragma unroll
            for (int j = 0; j < 4; ++j) dst[bytes+j] = check >> (24 - 8*j);
        }
    }
    if (!start) {
        if (!t) {
            dst[0] = last;
            dst[1] = size;
            dst[2] = size >> 8;
            dst[3] = ~size;
            dst[4] = (~size) >> 8;
        }
        for (u32 j = t; j < size; j += blockDim.x) dst[5+j] = gather(c, base+j);
        return;
    }

    if (t < 286) table[t] = p.code[t];
    for (u32 j = t; j * 4 < bytes; j += blockDim.x)
        out[j] = j * 32 < start ? p.header[j] : 0;
    __syncthreads();
    if (!t) insert_bits(out, p.stop, table[256] & 65535, table[256] >> 16);

    u32 cursor = start;
    for (u32 group = 0; group * SPAN < size; group += WARPS) {
        u32 span = group + warp, pos = span * SPAN;
        u32 mask = lane < 9 && pos < size ? p.ends[span][lane] : 0;
        u32 token[10], carry = 1, bits = 0;
        #pragma unroll
        for (int j = 0; j < 9; ++j) {
            u32 ends = __shfl_sync(FULL, mask, j);
            u32 len = token_length(ends, lane, carry);
            u32 v = 0;
            if ((ends >> lane) & 1) {
                if (len == 1) {
                    u32 symbol = gather(c, base + pos + j * 32 + lane);
                    u32 code = table[symbol];
                    v = ((code >> 16) << 24) | (code & 65535);
                } else {
                    v = match_code(table, len, start == 3);
                }
            }
            token[j] = v;
            bits += v >> 24;
        }
        token[9] = 0;
        bits = __reduce_add_sync(FULL, bits);
        if (!lane) totals[warp] = bits;
        __syncthreads();
        u32 v = lane < WARPS ? totals[lane] : 0;
        u32 at = cursor + __reduce_add_sync(FULL, lane < warp ? v : 0u);
        cursor += __reduce_add_sync(FULL, v);
        __syncthreads();

        // Scan two stripes together. Each sum fits in sixteen bits.
        #pragma unroll
        for (int j = 0; j < 10; j += 2) {
            u32 x = token[j], y = token[j+1];
            u32 widths = (x >> 24) | ((y >> 24) << 16);
            u32 prefix = scan(widths), before = prefix - widths;
            u32 total = __shfl_sync(FULL, prefix, 31);
            insert_bits(out, at + (before & 65535), x & 0xffffff, x >> 24);
            at += total & 65535;
            insert_bits(out, at + (before >> 16), y & 0xffffff, y >> 24);
            at += total >> 16;
        }
    }
    __syncthreads();
    for (u32 j = t; j < bytes; j += blockDim.x) {
        u32 value = out[j >> 2] >> (8 * (j & 3));
        dst[j] = !last && j >= bytes - 2 ? 255 : value;
    }
}
