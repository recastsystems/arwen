// joined_planes.cu -- small elementwise steps of a model step, several arrays to a launch.
//
// Each entry does to every array of its list what one CuPy call did to one array, operation by
// operation in the same order and rounding (__fadd_rn, __fmul_rn), so the words are the same.
// gpuwm/core/joined_planes.py lists the callers.

#define JOIN_MAX 48

struct Joined { real* a[JOIN_MAX]; };
struct JoinedRules { int rule[JOIN_MAX]; };

// a[n] = b[n]
extern "C" __global__
void joined_copy(Joined a, Joined b, int count, int size)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x, n = blockIdx.y;
    if (c < size && n < count) a.a[n][c] = b.a[n][c];
}

// a[n] = where(ice, a[n] * share + (1 - share) * sea[n], a[n])
extern "C" __global__
void joined_blend(Joined a, Joined sea, const real* __restrict__ share, const bool* __restrict__ ice,
                  int count, int size)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x, n = blockIdx.y;
    if (c >= size || n >= count || !ice[c]) return;
    real part = share[c];
    a.a[n][c] = __fadd_rn(__fmul_rn(a.a[n][c], part), __fmul_rn(__fsub_rn(1.0f, part), sea.a[n][c]));
}

// a[n] += b[n] * dt
extern "C" __global__
void joined_accumulate(Joined a, Joined b, real dt, int count, int size)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x, n = blockIdx.y;
    if (c < size && n < count) a.a[n][c] = __fadd_rn(a.a[n][c], __fmul_rn(b.a[n][c], dt));
}

#define JOINED_RUN 16

// microphysics_zero_out: the outermost ring floored at zero, then inside the first `skip` rings the
// field's rule: 0 zeroes what is below `least`, 1 floors at zero, 2 leaves it.
extern "C" __global__
void joined_zero_out(Joined a, JoinedRules rules, real least, int count, int skip, int nz, int ny, int nx)
{
    // A thread takes JOINED_RUN cells: with one each, starting the threads costs more than reading the cells.
    const int size = nz * ny * nx, step = blockDim.x, n = blockIdx.y;
    if (n >= count) return;
    real* field = a.a[n];
    const int rule = rules.rule[n];
    for (int r = 0, c = blockIdx.x * step * JOINED_RUN + threadIdx.x; r < JOINED_RUN && c < size; ++r, c += step) {
        const real x = field[c];
        // No rule changes such a cell, and a zero (half of the bins' cells) need not be written again.
        if (__float_as_uint(x) == 0u || !(x < 0.0f || x < least)) continue;
        const int i = c % nx, j = (c / nx) % ny;
        bool zero = (i == 0 || j == 0 || i == nx - 1 || j == ny - 1) && x < 0.0f;
        if (i >= skip && j >= skip && i < nx - skip && j < ny - skip) {
            if (rule == 0) zero = (zero ? 0.0f : x) < least || zero;
            else if (rule == 1) zero = zero || x < 0.0f;
        }
        if (zero) field[c] = 0.0f;
    }
}

// `out` (levels, ny + 2 low + 1, nx + 2 low + 1) from `in` (levels, ny, nx) with `low` cells on each
// low side and one more on each high side: the nearest cell of `in` (edge), or zero outside it.
extern "C" __global__
void joined_pad(real* __restrict__ out, const real* __restrict__ in, int levels, int ny, int nx, int low, int edge)
{
    int wide = nx + 2 * low + 1, tall = ny + 2 * low + 1;
    int c = blockIdx.x * blockDim.x + threadIdx.x, k = blockIdx.y;
    if (c >= wide * tall || k >= levels) return;
    int j = c / wide - low, i = c % wide - low;
    int js = min(max(j, 0), ny - 1), is = min(max(i, 0), nx - 1);
    real x = in[((size_t)k * ny + js) * nx + is];
    if (!edge && (js != j || is != i)) x = 0.0f;
    out[(size_t)k * wide * tall + c] = x;
}

// The core of a padded array back into `out`.
extern "C" __global__
void joined_unpad(real* __restrict__ out, const real* __restrict__ in, int levels, int ny, int nx, int low)
{
    int wide = nx + 2 * low + 1, tall = ny + 2 * low + 1;
    int c = blockIdx.x * blockDim.x + threadIdx.x, k = blockIdx.y;
    if (c >= nx * ny || k >= levels) return;
    out[(size_t)k * ny * nx + c] = in[((size_t)k * tall + c / nx + low) * wide + c % nx + low];
}

// Bit n of `word` is flags[n] != 0.
extern "C" __global__
void joined_flag_word(const int* flags, unsigned int* word, int count)
{
    if (blockIdx.x * blockDim.x + threadIdx.x) return;
    unsigned int bits = 0u;
    for (int n = 0; n < count; ++n) if (flags[n] != 0) bits |= 1u << n;
    *word = bits;
}
