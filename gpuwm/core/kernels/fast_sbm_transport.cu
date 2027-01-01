// Transport of the spectral bins, four at a time.
// Four bins lie side by side, so one load brings four, and one address, one set of velocities and one reciprocal serve
// four. The rows of a group buffer start on a cache line and are padded on every side: a block of 32 x 8 cells reads
// whole lines, and a stencil at the edge of the domain stays inside the buffer (what it reads there is not used).
// A word a column of blocks of 32 x 8 cells and 64 levels marks the levels in which a pack holds something there (the mixing
// and every stage mark what they write). Where a stencil reaches no mark its fluxes are zeros: the block is left out.
// Every rounding is written out. The values are those of scalar_pack.cu's ordered units, word for word.
//
// BINS_LAST 0: the first two stages, the mixing's rows into a group, the flow boundary of a group (LANES 4)
// BINS_LAST 1: the last stage, positive definite, from a group into the state's own bins (LANES 2)
#ifndef VORDER
#define VORDER 5
#endif
#ifndef LANES
#define LANES 4
#endif
#define SUBS (4 / LANES)
#ifndef H
#define H 16
#endif
#define PACKS (gridDim.x / blocks.across)
#define WIDE 29
#define LPACKS (gridDim.x / ((b.nx + WIDE - 1) / WIDE))
#define BX (blockIdx.x / LPACKS)
#ifndef LEVELS
#define LEVELS 8
#endif
#ifndef BH
#define BH 8
#endif
struct V { float v[LANES]; };
#define EACH for (int c = 0; c < LANES; ++c)
typedef unsigned long long Marks;
struct Blocks { int across, along, words; };      // columns of blocks in x and y, words of one
// What a mark says: something in the block at all, in its three columns to the west, to the east, its three rows to the south, to the
// north. A stencil is a cross: it reaches three levels in its own column, and at its own level three cells into the next block.
enum { ANY, WEST, EAST, SOUTH, NORTH, KINDS };
#define MARKS(part, y, x) ((((part) * blocks.along + (y)) * blocks.across + (x)) * (KINDS * blocks.words))
static __device__ __forceinline__ unsigned bits(const V& a) { unsigned r = 0; EACH r |= __float_as_uint(a.v[c]); return r; }
// The marks of one cell that holds something.
static __device__ __forceinline__ void note(Marks* marks, Blocks blocks, int part, int k, int j, int i)
{
    Marks* at = marks + MARKS(part, j >> 3, i >> 5) + (k >> 6); const Marks bit = 1ull << (k & 63);
    atomicOr(at, bit);
    if ((i & 31) < 3) atomicOr(at + WEST * blocks.words, bit);
    if ((i & 31) > 28) atomicOr(at + EAST * blocks.words, bit);
    if ((j & 7) < 3) atomicOr(at + SOUTH * blocks.words, bit);
    if ((j & 7) > 4) atomicOr(at + NORTH * blocks.words, bit);
}
// The levels of 64 in which a warp (one row of a block) wrote something, by kind; bits come from a vote, one thread writes them.
struct Seen { Marks any, west, east; };
static __device__ __forceinline__ void see(Seen& s, int k, bool holds, int column)
{
    const Marks bit = 1ull << (k & 63);
    if (__any_sync(0xffffffffu, holds)) {
        s.any |= bit;
        if (__any_sync(0xffffffffu, holds && column < 3)) s.west |= bit;
        if (__any_sync(0xffffffffu, holds && column > 28)) s.east |= bit;
    }
}
static __device__ __forceinline__ void tell(Marks* at, Blocks blocks, Seen& s, int column, int row)
{
    if (column == 0 && s.any) {
        atomicOr(at, s.any);
        if (s.west) atomicOr(at + WEST * blocks.words, s.west);
        if (s.east) atomicOr(at + EAST * blocks.words, s.east);
        if (row < 3) atomicOr(at + SOUTH * blocks.words, s.any);
        if (row > 4) atomicOr(at + NORTH * blocks.words, s.any);
    }
    s.any = s.west = s.east = 0;
}
// Levels word * 64 .. word * 64 + 63 at which a cell of a block has something within reach.
static __device__ __forceinline__ Marks reach(const Marks* __restrict__ marks, Blocks blocks, int part, int y, int x, int word)
{
    const Marks* at = marks + MARKS(part, y, x) + word;
    const Marks here = at[0], below = word > 0 ? at[-1] : 0, above = word + 1 < blocks.words ? at[1] : 0;
    Marks r = here | here << 1 | here << 2 | here << 3 | here >> 1 | here >> 2 | here >> 3
            | below >> 63 | below >> 62 | below >> 61 | above << 63 | above << 62 | above << 61;
    if (x > 0) r |= marks[MARKS(part, y, x - 1) + EAST * blocks.words + word];
    if (x + 1 < blocks.across) r |= marks[MARKS(part, y, x + 1) + WEST * blocks.words + word];
    if (y > 0) r |= marks[MARKS(part, y - 1, x) + NORTH * blocks.words + word];
    if (y + 1 < blocks.along) r |= marks[MARKS(part, y + 1, x) + SOUTH * blocks.words + word];
    return r;
}
#if LANES == 4
typedef float4 Cell;
static __device__ __forceinline__ V get(const Cell* p, long long n) { Cell a = p[n]; V r; r.v[0] = a.x; r.v[1] = a.y; r.v[2] = a.z; r.v[3] = a.w; return r; }
static __device__ __forceinline__ void put(Cell* p, long long n, const V& r) { p[n] = make_float4(r.v[0], r.v[1], r.v[2], r.v[3]); }
#else
typedef float2 Cell;
static __device__ __forceinline__ V get(const Cell* p, long long n) { Cell a = p[2 * n]; V r; r.v[0] = a.x; r.v[1] = a.y; return r; }
static __device__ __forceinline__ void put(Cell* p, long long n, const V& r) { p[2 * n] = make_float2(r.v[0], r.v[1]); }
#endif

template<int SIGN> static __device__ __forceinline__ V fifth(const V& a, const V& b, const V& c0, const V& d, const V& e, const V& f, float vel)
{
    V r; const float av = fabsf(vel);
    EACH {
        float s = __fadd_rn(__fmaf_rn(__fadd_rn(d.v[c], c0.v[c]), 37.0f, __fmul_rn(__fadd_rn(e.v[c], b.v[c]), -8.0f)), __fadd_rn(f.v[c], a.v[c]));
        float t = __fadd_rn(__fmaf_rn(__fsub_rn(d.v[c], c0.v[c]), 10.0f, __fmul_rn(__fsub_rn(e.v[c], b.v[c]), -5.0f)), __fsub_rn(f.v[c], a.v[c]));
        t = __fmul_rn(t, av); r.v[c] = __fmul_rn(__fmaf_rn(s, vel, SIGN < 0 ? -t : t), 0.01666666753590107f);
    }
    return r;
}
template<int SIGN> static __device__ __forceinline__ V third(const V& b, const V& c0, const V& d, const V& e, float vel)
{
    V r; const float av = fabsf(vel);
    EACH {
        float s = __fmaf_rn(__fadd_rn(d.v[c], c0.v[c]), 7.0f, -__fadd_rn(e.v[c], b.v[c]));
        float t = __fmul_rn(__fmaf_rn(__fsub_rn(d.v[c], c0.v[c]), 3.0f, -__fsub_rn(e.v[c], b.v[c])), av);
        r.v[c] = __fmul_rn(__fmaf_rn(s, vel, SIGN < 0 ? -t : t), 0.0833333358168602f);
    }
    return r;
}
// The flux through a side face `near` cells from the nearer edge of the domain: fifth order inside, one test for the whole pack.
static __device__ __forceinline__ V side(const V& a, const V& b, const V& c0, const V& d, const V& e, const V& f, float vel, int near)
{
    V r = fifth<-1>(a, b, c0, d, e, f, vel);
    if (near < 3) {
        if (near == 2) r = third<-1>(b, c0, d, e, vel);
        else EACH r.v[c] = near == 1 ? __fmul_rn(__fmul_rn(vel, 0.5f), __fadd_rn(d.v[c], c0.v[c])) : 0.0f;
    }
    return r;
}
// The flux through the level face kf; a..f are the levels kf-3 .. kf+2.
static __device__ __forceinline__ V level(const V& a, const V& b, const V& c0, const V& d, const V& e, const V& f, float vel, int kf, int nz, float fnm, float fnp)
{
    V r;
    if (VORDER == 5 && kf >= 3 && kf <= nz - 3) r = fifth<1>(a, b, c0, d, e, f, vel);
    else if (kf >= 2 && kf <= nz - 2) r = third<1>(b, c0, d, e, vel);
    else if (kf > 0 && kf < nz) EACH r.v[c] = __fmul_rn(__fmaf_rn(d.v[c], fnm, __fmul_rn(fnp, c0.v[c])), vel);
    else EACH r.v[c] = 0.0f;
    return r;
}
// a / b rounded to nearest, with r = 1 / b rounded to nearest (Markstein). Below 2^-75 the remainder would be flushed: there, and far
// above the usual range, the divide itself.
static __device__ __forceinline__ float over(float a, float b, float r)
{
    float q = __fmul_rn(a, r); q = __fmaf_rn(__fmaf_rn(-q, b, a), r, q);
    const float m = fabsf(a);
    if (!(m > 0x1p-75f && m < 0x1p90f)) q = a == 0.0f ? a : __fdiv_rn(a, b);
    return q;
}

struct Box { int nz, ny, nx, sy, sx, oy, ox; };   // cells; padded rows and row length; where cell 0 lies
#define AT(k, j, i) (((k) * b.sy + (j) + b.oy) * b.sx + (i) + b.ox)

#if !BINS_LAST
// The end of a stage in one cell: the divergence, the held rate and the new value. FOLD also adds the held rate over the
// whole step to the time-t value, which is what the last stage starts from; it needs the rate itself no more.
struct Done { V out, fold; };
template<bool FOLD> static __device__ __forceinline__ Done finish(
    const V& w, const V& e, const V& s, const V& n, const V& bottom, const V& top, const V& p, const V& f,
    bool in_x, bool in_y, bool ring, float dx_inv, float dy_inv, float rk, float m, float old, float now, float dt, float dt_final)
{
    Done r; const float rn = __frcp_rn(now), ro = FOLD ? __frcp_rn(old) : 0.0f;
    EACH {
#if VORDER == 5
        // At the edge of the domain the divergence across it is left out; a product with zero would keep a NaN.
        float t = in_x ? __fmaf_rn(-__fsub_rn(e.v[c], w.v[c]), dx_inv, 0.0f) : 0.0f;
        t = in_y ? __fmaf_rn(-__fsub_rn(n.v[c], s.v[c]), dy_inv, t) : t;
        t = __fmaf_rn(__fsub_rn(top.v[c], bottom.v[c]), -rk, __fmul_rn(t, m));
#else
        float t = __fmaf_rn(__fsub_rn(s.v[c], n.v[c]), dy_inv, __fmul_rn(__fsub_rn(w.v[c], e.v[c]), dx_inv));
        t = __fadd_rn(0.0f, __fmaf_rn(__fsub_rn(bottom.v[c], top.v[c]), rk, __fmul_rn(m, t)));
        if (ring) t = 0.0f;
#endif
        t = __fadd_rn(__fmul_rn(t, m), f.v[c]);
        r.out.v[c] = over(__fadd_rn(__fmul_rn(old, p.v[c]), __fmul_rn(dt, t)), now, rn);
        if (FOLD) r.fold.v[c] = __fadd_rn(p.v[c], over(__fmul_rn(dt_final, f.v[c]), old, ro));
    }
    return r;
}

// One stage, a thread walking up its column: q is the stencil, q0 the time-t value, fix the held rate (with FOLD replaced by the
// folded value). out may be q0's own buffer in the second stage: a cell's own time-t value is read before the cell is written.
// A flux through the top of a level is the flux through the bottom of the next. `before` marks what out still holds of the group
// before (null: unknown): elsewhere it is zero already.
template<bool FOLD> static __device__ __forceinline__ void stage(
    const Cell* __restrict__ q, const Cell* q0, Cell* fix, Cell* out,
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ rdnw, const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ c1h, const float* __restrict__ c2h, const float* __restrict__ mu0, const float* __restrict__ mu,
    const float* __restrict__ msf, float dx_inv, float dy_inv, float dt, float dt_final, int spec_zone, Box b,
    const Marks* __restrict__ marks, const Marks* __restrict__ own, Marks* __restrict__ made, const Marks* __restrict__ before, Blocks blocks)
{
    const int nz = b.nz, ny = b.ny, nx = b.nx, runs = (nz + LEVELS - 1) / LEVELS, part = blockIdx.x % PACKS, k0 = blockIdx.z * LEVELS, k1 = min(k0 + LEVELS, nz);
    const int tx = threadIdx.x, y = blockIdx.y * BH + threadIdx.y, block = y >> 3;
    int across = blockIdx.x / PACKS, i = across * 32 + tx, j = y;
    if (j >= ny) return;
    const bool inside = i < nx;
    if (!inside) i = nx - 1;
    const int row = b.sx, plane = b.sy * b.sx, col = j * nx + i, cells = ny * nx;
    const long long pack = (long long)(part / SUBS) * nz * plane * SUBS + part % SUBS;
    q += pack; q0 += pack; fix += pack; out += pack;
    const int wn = min(i, nx - i), en = min(i + 1, nx - 1 - i), sn = min(j, ny - j), nn = min(j + 1, ny - 1 - j);
    const float m = msf[col], m0 = mu0[col], m1 = mu[col];
    const bool ring = i < spec_zone || i >= nx - spec_zone || j < spec_zone || j >= ny - spec_zone;
    const int home = MARKS(part, block, across);
    V none; EACH none.v[c] = 0.0f;
    V z1 = none, z2 = none, h = none, z4 = none, z5 = none, bottom = none;
    float w = 0.0f; bool open = false; Marks near = 0, dirty = 0; Seen seen = {};
    int g = AT(k0, j, i), u = (k0 * ny + j) * (nx + 1) + i, v = (k0 * (ny + 1) + j) * nx + i, r = k0 * cells + col;
#pragma unroll 1
    for (int k = k0; k < k1; ++k, g += plane, u += ny * (nx + 1), v += (ny + 1) * nx, r += cells) {
        if (k == k0 || (k & 63) == 0) {
            near = reach(marks, blocks, part, block, across, k >> 6);
            if (FOLD) near |= own[home + (k >> 6)];
            else dirty = before ? before[home + (k >> 6)] : ~0ull;
        }
        if (near >> (k & 63) & 1) {
            if (!open) {
                z1 = k > 1 ? get(q, g - 2 * plane) : none; z2 = k > 0 ? get(q, g - plane) : none; h = get(q, g);
                z4 = k + 1 < nz ? get(q, g + plane) : none; z5 = k + 2 < nz ? get(q, g + 2 * plane) : none; w = rw[r];
                bottom = level(k > 2 ? get(q, g - 3 * plane) : none, z1, z2, h, z4, z5, w, k, nz, fnm[k], fnp[k]);
                open = true;
            }
            const V z6 = k + 3 < nz ? get(q, g + 3 * plane) : none;
            const float c1 = c1h[k], c2 = c2h[k], wt = rw[r + cells];
            const V top = level(z1, z2, h, z4, z5, z6, wt, k + 1, nz, k + 1 < nz ? fnm[k + 1] : 0.0f, k + 1 < nz ? fnp[k + 1] : 0.0f);
            const V x0 = get(q, g - 3), x1 = get(q, g - 2), x2 = get(q, g - 1), x4 = get(q, g + 1), x5 = get(q, g + 2), x6 = get(q, g + 3);
            const V fw = side(x0, x1, x2, h, x4, x5, ru[u], wn), fe = side(x1, x2, h, x4, x5, x6, ru[u + 1], en);
            const V y0 = get(q, g - 3 * row), y1 = get(q, g - 2 * row), y2 = get(q, g - row), y4 = get(q, g + row), y5 = get(q, g + 2 * row), y6 = get(q, g + 3 * row);
            const V fs = side(y0, y1, y2, h, y4, y5, rv[v], sn), fn = side(y1, y2, h, y4, y5, y6, rv[v + nx], nn);
            const Done r1 = finish<FOLD>(fw, fe, fs, fn, bottom, top, FOLD ? get(q0, g) : h, get(fix, g),
                i > 0 && i < nx - 1, j > 0 && j < ny - 1, ring, dx_inv, dy_inv, rdnw[k], m,
                __fadd_rn(__fmul_rn(c1, m0), c2), __fadd_rn(__fmul_rn(c1, m1), c2), dt, dt_final);
            if (inside) { put(out, g, r1.out); if (FOLD) put(fix, g, r1.fold); }
            see(seen, k, inside && bits(r1.out) != 0, tx);
            z1 = z2; z2 = h; h = z4; z4 = z5; z5 = z6; bottom = top; w = wt;
        } else {
            open = false;      // the second stage writes over the time-t value, which is zero here like the rate
            if (!FOLD && inside && (dirty >> (k & 63) & 1)) put(out, g, none);
        }
        if ((k & 63) == 63 || k + 1 == k1) tell(made + home + (k >> 6), blocks, seen, tx, y & 7);
    }
}
#define STAGE(NAME, FOLD) \
extern "C" __global__ void NAME(const Cell* q, const Cell* q0, Cell* fix, Cell* out, const float* ru, const float* rv, const float* rw, \
    const float* rdnw, const float* fnm, const float* fnp, const float* c1h, const float* c2h, const float* mu0, const float* mu, \
    const float* msf, float dx_inv, float dy_inv, float dt, float dt_final, int spec_zone, Box b, \
    const Marks* marks, const Marks* own, Marks* made, const Marks* before, Blocks blocks) \
{ stage<FOLD>(q, q0, fix, out, ru, rv, rw, rdnw, fnm, fnp, c1h, c2h, mu0, mu, msf, dx_inv, dy_inv, dt, dt_final, spec_zone, b, marks, own, made, before, blocks); }
STAGE(bins_first_stage, false)
STAGE(bins_second_stage, true)

// Separate rows of the grid into a group; `mask` holds the bits that count as something (a rate's zero may carry a sign).
extern "C" __global__ void bins_gather(const float* __restrict__ s, Cell* __restrict__ d, int count, Box b,
    Marks* __restrict__ made, const Marks* __restrict__ before, Blocks blocks, unsigned mask)
{
    int i = blockIdx.x * 32 + threadIdx.x, j = blockIdx.y * 8 + threadIdx.y, k = blockIdx.z % b.nz, p = blockIdx.z / b.nz;
    if (j >= b.ny) return;
    long long n = (long long)b.nz * b.ny * b.nx; int o = (k * b.ny + j) * b.nx + i; V r;
    EACH r.v[c] = i < b.nx ? s[min(p * LANES + c, count - 1) * n + o] : 0.0f;
    const int home = MARKS(p, blockIdx.y, blockIdx.x) + (k >> 6); Seen seen = {};
    if (bits(r) || !before || (before[home] >> (k & 63) & 1)) put(d + (long long)(p / SUBS) * b.nz * b.sy * b.sx * SUBS + p % SUBS, AT(k, j, i), r);
    see(seen, k, (bits(r) & mask) != 0, threadIdx.x); tell(made + home, blocks, seen, threadIdx.x, threadIdx.y);
}

// Point p of the specified ring: its cell, the nearest inner cell, and the mass flux that says whether the flow leaves there.
struct Rim { int j, i, jj, ii; bool x, high; };
static __device__ __forceinline__ bool rim(int p, int width, const Box& b, Rim& r)
{
    const int ny = b.ny, nx = b.nx; int j = 0, i = 0, d = 0;
    for (; d < width; ++d) {
        const int ni = nx - 2 * d, nj = max(ny - 2 * d - 2, 0);
        if (p >= 2 * ni + 2 * nj) { p -= 2 * ni + 2 * nj; continue; }
        if (p < ni) { j = d; i = d + p; }
        else if (p < 2 * ni) { j = ny - 1 - d; i = d + p - ni; }
        else if (p < 2 * ni + nj) { j = d + 1 + p - 2 * ni; i = d; }
        else { j = d + 1 + p - 2 * ni - nj; i = nx - 1 - d; }
        break;
    }
    const bool south = j == d, north = !south && j == ny - 1 - d, west = !south && !north && i == d;
    r.j = j; r.i = i; r.x = !south && !north; r.high = north || (r.x && !west);
    r.jj = south ? width : north ? ny - 1 - width : min(max(j, width), ny - 1 - width);
    r.ii = west ? width : r.x ? nx - 1 - width : min(max(i, width), nx - 1 - width);
    return d < width;
}
static __device__ __forceinline__ bool leaves(const Rim& r, const Box& b, int k, const float* __restrict__ ru, const float* __restrict__ rv)
{
    const float flux = r.x ? ru[(k * b.ny + r.j) * (b.nx + 1) + r.i + r.high] : rv[(k * (b.ny + 1) + r.j + r.high) * b.nx + r.i];
    return r.high ? flux > 0.0f : flux < 0.0f;
}
// lbc_flow.cu's flow_dependent_list on a group: in the specified ring outflow copies the nearest inner cell, inflow is zero.
extern "C" __global__ void bins_flow_ring(Cell* q, const float* __restrict__ ru, const float* __restrict__ rv, int width, int frame, Box b,
    Marks* __restrict__ made, Blocks blocks)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x, k = tid / frame; Rim at;
    if (tid >= b.nz * frame || !rim(tid - k * frame, width, b, at)) return;
    const long long pack = (long long)blockIdx.y * b.nz * b.sy * b.sx;
    V r; EACH r.v[c] = 0.0f;
    if (leaves(at, b, k, ru, rv)) r = get(q, pack + AT(k, at.jj, at.ii));
    put(q, pack + AT(k, at.j, at.i), r);
    if (bits(r)) note(made, blocks, blockIdx.y, k, at.j, at.i);
}
// The same on the state's own bins behind the last stage. Without a mark within reach of either cell both hold zeros and keep them.
extern "C" __global__ void bins_outer_ring(float* __restrict__ out, const float* __restrict__ ru, const float* __restrict__ rv, int count, int width,
    int frame, Box b, const Marks* __restrict__ marks, const Marks* __restrict__ own, Blocks blocks)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x, run = tid / frame, part = blockIdx.y; Rim at;
    if (run * LEVELS >= b.nz || !rim(tid - run * frame, width, b, at)) return;
    const int y = at.j >> 3, x = at.i >> 5, yy = at.jj >> 3, xx = at.ii >> 5, cells = b.ny * b.nx, to = at.j * b.nx + at.i, from = at.jj * b.nx + at.ii;
    const long long field = (long long)b.nz * cells;
    Marks near = 0;
#pragma unroll 1
    for (int k = run * LEVELS; k < min((run + 1) * LEVELS, b.nz); ++k) {
        if (k == run * LEVELS || (k & 63) == 0) {
            near = reach(marks, blocks, part, y, x, k >> 6) | reach(own, blocks, part, y, x, k >> 6);
            if (yy != y || xx != x) near |= reach(marks, blocks, part, yy, xx, k >> 6) | reach(own, blocks, part, yy, xx, k >> 6);
        }
        if (near >> (k & 63) & 1) {
            const bool out_there = leaves(at, b, k, ru, rv);
            EACH if (part * LANES + c < count) {
                float* level = out + (part * LANES + c) * field + (long long)k * cells;
                level[to] = out_there ? level[from] : 0.0f;
            }
        }
    }
}
#else
// The last stage: positive definite, a block walking up its columns. The outer cells of a block give their neighbours' scale only.
struct Edge { float vel, scale, up, dn; };      // a face: the mass flux, the low-order flux's scale and its two upwind shares
static __device__ __forceinline__ Edge edge(float vel, float layer, float spacing, float dt, float inv_dt)
{
    const float md = __fmul_rn(layer, spacing), cr = __fdiv_rn(__fmul_rn(vel, dt), md), a = fabsf(cr);
    Edge f; f.vel = vel; f.scale = __fmul_rn(md, inv_dt);
    f.up = __fmul_rn(fminf(1.0f, __fadd_rn(cr, a)), 0.5f); f.dn = __fmul_rn(fmaxf(-1.0f, __fsub_rn(cr, a)), 0.5f);
    return f;
}
static __device__ __forceinline__ V low(const Edge& f, const V& below, const V& above)
{
    V r; EACH r.v[c] = __fmul_rn(f.scale, __fmaf_rn(below.v[c], f.up, __fmul_rn(above.v[c], f.dn))); return r;
}
// The next thread's value: the face a cell has to the east is the one its neighbour has to the west, of the same words.
static __device__ __forceinline__ V next(const V& a) { V r; EACH r.v[c] = __shfl_down_sync(0xffffffffu, a.v[c], 1); return r; }
static __device__ __forceinline__ V less(const V& a, const V& s) { V r; EACH r.v[c] = __fsub_rn(a.v[c], s.v[c]); return r; }
static __device__ __forceinline__ float donor(float flux, float below, float above) { return flux > 0.0f ? below : (flux < 0.0f ? above : 1.0f); }
// third<1> and fifth<1> with the divide itself, as beside a step of more than one level
static __device__ __forceinline__ float slow_level(float a, float b, float c, float d, float e, float f, float vel, bool wide)
{
    if (wide) {
        float s = __fadd_rn(__fmaf_rn(__fadd_rn(d, c), 37.0f, __fmul_rn(__fadd_rn(e, b), -8.0f)), __fadd_rn(f, a));
        float t = __fadd_rn(__fmaf_rn(__fsub_rn(d, c), 10.0f, __fmul_rn(__fsub_rn(e, b), -5.0f)), __fsub_rn(f, a));
        return __fdiv_rn(__fmaf_rn(s, vel, __fmul_rn(t, fabsf(vel))), 60.0f);
    }
    float s = __fmaf_rn(__fadd_rn(d, c), 7.0f, -__fadd_rn(e, b));
    float t = __fmul_rn(__fmaf_rn(__fsub_rn(d, c), 3.0f, -__fsub_rn(e, b)), fabsf(vel));
    return __fdiv_rn(__fmaf_rn(s, vel, t), 12.0f);
}
struct Held { V part, x, y, z, source; float mass, rate, rk; };
static __device__ __forceinline__ void close(const Held& h, const V& scale, const V& flux, bool ring, float mdx, float mdy, float m, float dt, float* out, long long field, long long at)
{
    EACH {
        float t = __fmaf_rn(-h.rk, __fmaf_rn(scale.v[c], flux.v[c], -h.z.v[c]), h.part.v[c]);
        t = __fmaf_rn(mdx, h.x.v[c], t); t = __fmaf_rn(mdy, h.y.v[c], t); t = __fmul_rn(t, m);
        if (ring) t = 0.0f;
        const float r = over(__fadd_rn(h.source.v[c], __fmul_rn(dt, t)), h.mass, h.rate);
        out[c * field + at] = isnan(r) || r > 0.0f ? r : 0.0f;
    }
}
extern "C" __global__ void bins_last_stage(
    const Cell* __restrict__ q, const Cell* __restrict__ q0, float* __restrict__ out,
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ rdnw, const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ c1h, const float* __restrict__ c2h, const float* __restrict__ mu0, const float* __restrict__ mu,
    const float* __restrict__ msf, float dx, float dy, float dx_inv, float dy_inv, float dt, int spec_zone, Box b,
    const Marks* __restrict__ marks, const Marks* __restrict__ own, Blocks blocks)
{
    __shared__ float share[2][LANES][H][32];
    const int nz = b.nz, ny = b.ny, nx = b.nx, tx = threadIdx.x, ty = threadIdx.y;
    int i = BX * WIDE + tx - 1, j = blockIdx.y * (H - 2) + ty - 1;
    const bool active = unsigned(i) < unsigned(nx) && unsigned(j) < unsigned(ny);
    const bool inside = active && i > 0 && j > 0 && i < nx - 1 && j < ny - 1;
    const bool ring = i < spec_zone || i >= nx - spec_zone || j < spec_zone || j >= ny - spec_zone;
    const bool write = active && tx > 0 && tx <= WIDE && ty > 0 && ty < H - 1;
    if (!active) i = j = 0;
    const int wn = active ? min(i, nx - i) : 0, en = active ? min(i + 1, nx - 1 - i) : 0;
    const int sn = active ? min(j, ny - j) : 0, nn = active ? min(j + 1, ny - 1 - j) : 0;
    const int part = blockIdx.x % LPACKS, row = b.sx, plane = b.sy * b.sx, col = j * nx + i, cells = ny * nx;
    const long long pack = (long long)(part / SUBS) * nz * plane * SUBS + part % SUBS, field = (long long)nz * cells;
    q += pack; q0 += pack; out += part * LANES * field;
    const float m = msf[col], mass = mu[col], old = mu0[col], inv_dt = __fdiv_rn(1.0f, dt), m2 = __fmul_rn(m, m);
    const float mdx = __fmul_rn(m, -dx_inv), mdy = __fmul_rn(m, -dy_inv);
    float wm = 1.0f, sm = 1.0f, nm = 1.0f, ws = dx, ss = dy, ns = dy;
    if (wn > 0) { wm = __fadd_rn(mass, mu[col - 1]); ws = __fdiv_rn(__fmul_rn(dx, 2.0f), __fadd_rn(m, msf[col - 1])); }
    if (sn > 0) { sm = __fadd_rn(mass, mu[col - nx]); ss = __fdiv_rn(__fmul_rn(dy, 2.0f), __fadd_rn(m, msf[col - nx])); }
    if (nn > 0) { nm = __fadd_rn(mu[col + nx], mass); ns = __fdiv_rn(__fmul_rn(dy, 2.0f), __fadd_rn(msf[col + nx], m)); }
    int g = AT(0, j, i);
    V none, one; EACH { none.v[c] = 0.0f; one.v[c] = 1.0f; }
    V z1 = none, z2 = none, h = get(q, g), z4 = get(q, g + plane), z5 = get(q, g + 2 * plane), p = get(q0, g), zl = none, zc = none, before = one;
    // The columns of blocks within reach of this block. A column may stand in the next word: 32 levels are taken at a time.
    const int left = max((int)BX * WIDE - 4, 0) / 32, right = min((int)BX * WIDE + 33, nx - 1) / 32;
    const int front = max((int)blockIdx.y * (H - 2) - 4, 0) / 8, back = min((int)blockIdx.y * (H - 2) + H + 1, ny - 1) / 8;
    const int west = max((int)BX * WIDE - 1, 0) / 32, east = min((int)BX * WIDE + 30, nx - 1) / 32;
    const int south = max((int)blockIdx.y * (H - 2) - 1, 0) / 8, north = min((int)blockIdx.y * (H - 2) + H - 2, ny - 1) / 8;
    Marks near = 0; bool open = false;      // near: bit n says whether levels k-3 .. k+3 hold a mark, k the n-th of the 32
    Held held;
#pragma unroll 1
    for (int k = 0; k < nz; ++k, g += plane) {
        const int face = k + 1;
        if (k % 32 == 0) {
            Marks beside = 0; near = 0;
            for (int y = front; y <= back; ++y) for (int x = left; x <= right; ++x) {
                const bool across = x < west || x > east, along = y < south || y > north;
                if (!(across && along)) {
                    const int kind = across ? (x < west ? EAST : WEST) : along ? (y < south ? NORTH : SOUTH) : ANY;
                    const int at = MARKS(part / SUBS, y, x) + kind * blocks.words, lo = k - 3, n = lo >> 6, shift = lo & 63;
                    Marks s;
                    if (k == 0) s = (marks[at] | own[at]) << 3;
                    else {
                        s = (marks[at + n] | own[at + n]) >> shift;
                        if (n + 1 < blocks.words) s |= (marks[at + n + 1] | own[at + n + 1]) << (64 - shift);
                    }
                    if (kind == ANY) near |= s; else beside |= s;
                }
            }
            near |= near >> 1; near |= near >> 2; near |= near >> 3; near |= beside >> 3;
        }
        if (!(near >> (k % 32) & 1)) {      // nothing within reach: no flux, and the bins stay the zeros they are
            if (open && write) close(held, one, none, ring, mdx, mdy, m, dt, out, field, (k - 1) * cells + col);
            open = false; z1 = z2 = h = z4 = z5 = p = zl = zc = none; before = one;
            continue;
        }
        const V z6 = k + 3 < nz ? get(q, g + 3 * plane) : none, pu = face < nz ? get(q0, g + plane) : none;
        const V x0 = get(q, g - 3), x1 = get(q, g - 2), x2 = get(q, g - 1), x4 = get(q, g + 1), x5 = get(q, g + 2);
        const V y0 = get(q, g - 3 * row), y1 = get(q, g - 2 * row), y2 = get(q, g - row), y4 = get(q, g + row), y5 = get(q, g + 2 * row), y6 = get(q, g + 3 * row);
        const V pw = get(q0, g - 1), ps = get(q0, g - row), pn = get(q0, g + row);
        const int u = (k * ny + j) * (nx + 1) + i, v = (k * (ny + 1) + j) * nx + i;
        const float ul = ru[u], vl = rv[v], vr = rv[v + nx], wt = rw[face * cells + col];
        const float c1 = c1h[k], c2 = c2h[k], rk = rdnw[k], half = __fmul_rn(c1, 0.5f);
        V wl = low(edge(ul, __fmaf_rn(wm, half, c2), ws, dt, inv_dt), pw, p), wc = less(side(x0, x1, x2, h, x4, x5, ul, wn), wl);
        V sl = low(edge(vl, __fmaf_rn(sm, half, c2), ss, dt, inv_dt), ps, p), sc = less(side(y0, y1, y2, h, y4, y5, vl, sn), sl);
        V nl = low(edge(vr, __fmaf_rn(nm, half, c2), ns, dt, inv_dt), p, pn), nc = less(side(y1, y2, h, y4, y5, y6, vr, nn), nl);
        if (min(min(wn, en), min(sn, nn)) <= 0) {        // nothing crosses the edge of the domain
            if (wn <= 0) wl = wc = none; if (sn <= 0) sl = sc = none; if (nn <= 0) nl = nc = none;
        }
        V el = next(wl), ec = next(wc);
        if (en <= 0) el = ec = none;
        V tl = none, tc = none;
        if (face < nz) {
            const float spacing = __fdiv_rn(2.0f, __fadd_rn(rdnw[face], rk)), layer = __fmaf_rn(mass, c1h[face], c2h[face]);
            tl = low(edge(wt, layer, spacing, dt, inv_dt), p, pu);
            tc = less(level(z1, z2, h, z4, z5, z6, wt, face, nz, fnm[face], fnp[face]), tl);
#if VORDER == 5
            const float cr = __fdiv_rn(__fdiv_rn(__fmul_rn(wt, dt), spacing), layer);
            if (face > 1 && face < nz - 1 && (cr > 1.0f || cr < -1.0f)) {      // the bounded sum of the cells a long step takes along
                int shift = (int)copysignf(floorf(fabsf(cr)), cr);
                shift = min(max(shift, face == nz - 2 ? -2 : -3), face == 2 ? 2 : 3);
                const int first = cr > 1.0f ? face - shift : face, final = cr > 1.0f ? face - 1 : face - shift - 1;
                V sum = none;
#pragma unroll 1
                for (int l = first; l <= final; ++l) { const V s = get(q0, g + (l - k) * plane); EACH sum.v[c] = __fadd_rn(sum.v[c], s.v[c]); }
                EACH {
                    tl.v[c] = __double2float_rn(__ddiv_rn((double)__fmul_rn(wt, sum.v[c]), fmax(1.0e-15, (double)fabsf(cr))));
                    tc.v[c] = __fsub_rn(slow_level(z1.v[c], z2.v[c], h.v[c], z4.v[c], z5.v[c], z6.v[c], wt, face >= 3 && face <= nz - 3), tl.v[c]);
                }
            }
#endif
            if (!active) tl = tc = none;
        }
        const float across = __fmul_rn(m, rk), chm = __fmaf_rn(old, c1, c2);
        V own, dh, dz, bottom;
        EACH {
            const float sideways = __fadd_rn(__fmul_rn(dx_inv, __fsub_rn(el.v[c], wl.v[c])), __fmul_rn(dy_inv, __fsub_rn(nl.v[c], sl.v[c])));
            const float upward = __fmul_rn(rk, __fsub_rn(tl.v[c], zl.v[c]));
            const float loss = __fmaf_rn(m, upward, __fmul_rn(m2, sideways)), left = __fmaf_rn(chm, p.v[c], -__fmul_rn(dt, loss));
            const float xo = __fsub_rn(fmaxf(0.0f, ec.v[c]), fminf(0.0f, wc.v[c])), yo = __fsub_rn(fmaxf(0.0f, nc.v[c]), fminf(0.0f, sc.v[c]));
            const float zo = __fsub_rn(fminf(0.0f, tc.v[c]), fmaxf(0.0f, zc.v[c]));
            const float gone = __fmul_rn(dt, __fmaf_rn(m2, __fmaf_rn(dx_inv, xo, __fmul_rn(dy_inv, yo)), __fmul_rn(across, zo)));
            float s = 1.0f;
            if (inside && gone > left) s = fminf(1.0f, fmaxf(0.0f, __fdiv_rn(left, __fadd_rn(gone, 1e-20f))));
            own.v[c] = s; dh.v[c] = sideways; dz.v[c] = upward; share[k & 1][c][ty][tx] = s;
            bottom.v[c] = donor(zc.v[c], s, before.v[c]);
        }
        if (write && open) close(held, bottom, zc, ring, mdx, mdy, m, dt, out, field, (k - 1) * cells + col);
        __syncthreads();           // this level's scales are there, and the level before's are read
        const float now = __fadd_rn(__fmul_rn(c1, mass), c2), then = __fadd_rn(__fmul_rn(c1, old), c2);
        EACH {
            const float s = own.v[c], (*at)[32] = share[k & 1][c];
            const float l = donor(wc.v[c], at[ty][max(tx - 1, 0)], s), r = donor(ec.v[c], s, at[ty][min(tx + 1, 31)]);
            const float d = donor(sc.v[c], at[max(ty - 1, 0)][tx], s), a = donor(nc.v[c], s, at[min(ty + 1, H - 1)][tx]);
            held.part.v[c] = __fmaf_rn(-m, dh.v[c], -dz.v[c]);
            held.x.v[c] = __fmaf_rn(r, ec.v[c], -__fmul_rn(l, wc.v[c]));
            held.y.v[c] = __fmaf_rn(a, nc.v[c], -__fmul_rn(d, sc.v[c]));
            held.z.v[c] = __fmul_rn(bottom.v[c], zc.v[c]);
            held.source.v[c] = __fmul_rn(then, p.v[c]);
        }
        held.mass = now; held.rate = __frcp_rn(now); held.rk = rk; open = true;
        z1 = z2; z2 = h; h = z4; z4 = z5; z5 = z6; p = pu; zl = tl; zc = tc; before = own;
    }
    if (write && open) close(held, one, none, ring, mdx, mdy, m, dt, out, field, (nz - 1) * cells + col);
}
#endif
