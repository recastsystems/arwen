// The air of a live run (gpuwm/live/air.py): starting columns, open edges, level means, steering, bubbles.
// Columns are summed in binary64, as the base state they stand on is (gpuwm/core/grid.py). They run at a build, a nest
// move and once a minute of the weather; only live_steer runs every step.
#define GPUWM_OWN_WIDTHS 1

#ifndef LIVE_NZ
#define LIVE_NZ 128
#endif

struct LiveSample {
    int lo, hi;
    double f;

    __device__ double value(const double *row) const {
        return row[lo] + f * (row[hi] - row[lo]);
    }
};

static __device__ LiveSample live_sample(const double *z, int np, double h)
{
    int lo = 0, hi = np - 1;
    if (h <= z[lo]) return {lo, lo, 0.0};
    if (h >= z[hi]) return {hi, hi, 0.0};
    while (hi - lo > 1) {
        int mid = lo + (hi - lo) / 2;
        if (h < z[mid]) hi = mid;
        else lo = mid;
    }
    return {lo, hi, (h - z[lo]) / (z[hi] - z[lo])};
}

static __device__ double live_dmu(const double *air, int np, double ph0)
{
    return live_sample(air, np, __ddiv_rn(ph0, G)).value(air + 3 * (size_t)np);
}

// Base and output pointers start at the column's first level.
static __device__ __forceinline__ void live_solve(
    const double *co, const double *air, int np, double ptop, int hyps,
    int tm, int keep, bool edge, const float *thb, const float *phb,
    size_t bs, double mb, double dm, float *thp, float *qv, float *php,
    size_t stride, int nz)
{
    const size_t n = nz + 1;
    const double *c1h = co, *c2h = co + n, *c3h = co + 2*n, *c4h = co + 3*n;
    const double *rdnw = co + 4*n, *rdn = co + 5*n;
    const double *c1f = co + 6*n, *c2f = co + 7*n, *c3f = co + 8*n, *c4f = co + 9*n;
    const double m = mb + dm;
    // Each downward sweep replaces centre heights with specific volumes.
    double work[LIVE_NZ];
    php[0] = 0.0f;
    for (int pass = keep ? 3 : 0; pass < 4; ++pass) {
        double pp = 0.0, above = 0.0;
        for (int k = nz - 1; k >= 0; --k) {
            const size_t h = k * stride, b = k * bs;
            double q, thm;
            if (keep) {
                q = qv[h];
                thm = (double)thb[b] + thp[h];
                if (!tm) thm *= 1.0 + RVOVRD * q;
            } else {
                double z = pass ? work[k] : __ddiv_rn(0.5 * ((double)phb[b] + phb[b+bs]), G);
                LiveSample at = live_sample(air, np, z);
                double th = at.value(air + np);
                q = at.value(air + 2 * (size_t)np);
                thm = th * (1.0 + RVOVRD * q);
                if (pass == 3) {
                    double scale = edge ? c1h[k] * m + c2h[k] : 1.0;
                    thp[h] = scale * ((tm ? thm : th) - (edge ? (double)T0 : thb[b]));
                    qv[h] = scale * q;
                }
            }
            const int f = k + 1;
            double q1 = f == nz ? q : 0.5 * (q + above);
            above = q;
            double q2 = 1.0 / (1.0 + q1);
            q1 *= q2;
            double dp = c1f[f] * dm + q1 * (c1f[f] * mb + c2f[f]);
            if (f == nz) pp = -0.5 * dp / rdnw[k] / q2;
            else pp -= dp / q2 / rdn[f];
            double p = pp + c3h[k] * mb + c4h[k] + ptop;
            work[k] = __ddiv_rn(RD * thm, P0) * pow(__ddiv_rn(p, P0), RCP - 1.0);
        }

        double ph = phb[0];
        for (int k = 0; k < nz; ++k) {
            const int f = k + 1;
            double lower = ph, alpha = work[k];
            if (hyps == 2) {
                double pfu = c3f[f] * m + c4f[f] + ptop;
                double pfd = c3f[k] * m + c4f[k] + ptop;
                double phm = c3h[k] * m + c4h[k] + ptop;
                ph += alpha * phm * log(pfd / pfu);
            } else {
                ph -= (c1h[k] * m + c2h[k]) * alpha / rdnw[k];
            }
            if (pass == 3) {
                double scale = edge ? c1f[f] * m + c2f[f] : 1.0;
                php[f * stride] = scale * (ph - phb[f * bs]);
            } else {
                work[k] = __ddiv_rn(0.5 * (lower + ph), G);
            }
        }
    }
}

extern "C" __global__
void live_column(const double *co, const double *air, int np, double ptop,
                 int hyps, int tm, int base3d, int keep, const float *thb,
                 const float *phb, const float *mub, float *thp, float *qv,
                 float *php, float *mup, int nz, int ny, int nx)
{
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t plane = (size_t)ny * nx;
    if (id >= plane || nz > LIVE_NZ) return;
    size_t base = base3d ? id : 0;
    double dm = keep ? (double)mup[id] : live_dmu(air, np, phb[base]);
    if (!keep) mup[id] = dm;
    live_solve(co, air, np, ptop, hyps, tm, keep, false, thb + base, phb + base,
               base3d ? plane : 1, mub[id], dm, thp + id, qv + id, php + id, plane, nz);
}

extern "C" __global__
void live_edge(const double *co, const double *air, const double *wind, int np,
               double ptop, int hyps, int tm, int base3d, int side, int width,
               const float *thb, const float *phb, const float *mub,
               float *tu, float *tv, float *tth, float *tph, float *tmu,
               float *tqv, int nz, int ny, int nx)
{
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    bool west_east = side < 2;
    int len = west_east ? ny : nx;
    if (id >= (size_t)(len + 1) * width || nz > LIVE_NZ) return;
    int s = id / width, b = id % width;
    // The extra tangential face uses the last mass cell along the side.
    int along = min(s, len - 1);
    int i = west_east ? (side == 0 ? b : nx - 1 - b) : along;
    int j = west_east ? along : (side == 2 ? b : ny - 1 - b);
    size_t cell = (size_t)j * nx + i;
    size_t base = base3d ? cell : 0;
    size_t off = west_east ? id : (size_t)b * nx + s;
    size_t stride = (size_t)len * width;
    double dm = live_dmu(air, np, phb[base]);
    double m = mub[cell] + dm;
    if (s < len) {
        tmu[off] = dm;
        live_solve(co, air, np, ptop, hyps, tm, 0, true, thb, phb + base,
                   base3d ? (size_t)ny * nx : 1, mub[cell], dm, tth + off,
                   tqv + off, tph + off, stride, nz);
    }

    bool has_u = !west_east || s < len;
    bool has_v = west_east || s < len;
    int fi = west_east ? i + (side == 1) : s;
    int fj = west_east ? s : j + (side == 3);
    double mux = m, muy = m;
    if (has_u && fi > 0 && fi < nx) {
        size_t other = side == 1 ? cell + 1 : cell - 1;
        mux = 0.5 * (m + (mub[other] + live_dmu(air, np, phb[base3d ? other : 0])));
    }
    if (has_v && fj > 0 && fj < ny) {
        size_t other = side == 3 ? cell + nx : cell - nx;
        muy = 0.5 * (m + (mub[other] + live_dmu(air, np, phb[base3d ? other : 0])));
    }
    size_t uoff = west_east ? id : (size_t)b * (nx + 1) + s;
    size_t us = (size_t)width * (west_east ? ny : nx + 1);
    size_t vs = (size_t)width * (west_east ? ny + 1 : nx);
    const double *c2h = co + nz + 1;
    for (int k = 0; k < nz; ++k) {
        if (has_u)
            tu[k * us + uoff] = (co[k] * mux + c2h[k]) * wind[k];
        if (has_v)
            tv[k * vs + off] = (co[k] * muy + c2h[k]) * wind[(size_t)nz + k];
    }
}

extern "C" __global__
void live_mean(const float *thp, const float *thb, const float *php,
               const float *phb, const float *u, const float *v, const float *qv,
               const float *mup, int tm, int base3d, int dlo, int dhi, int nseg,
               int nz, int ny, int nx, float *out)
{
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)nz * nseg;
    if (id >= stride) return;
    int k = id / nseg, s = id % nseg;
    size_t plane = (size_t)ny * nx, bs = base3d ? plane : 1;
    double st = 0.0, sq = 0.0, su = 0.0, sv = 0.0, sz = 0.0, sm = 0.0, count = 0.0;
    int lo = max(dlo, 0);
    for (int j = s; j < ny - lo && lo < dhi; j += nseg) {
        if (j < lo) continue;
        bool split = j >= dhi && j < ny - dhi && dhi < nx - dhi;
        for (int part = 0; part <= (int)split; ++part) {
            int begin = part ? nx - dhi : lo;
            int end = split && !part ? dhi : nx - lo;
            for (int i = begin; i < end; ++i) {
                size_t h = IDX3(k, j, i), b = base3d ? h : (size_t)k;
                size_t x = I3(k, j, i, ny, nx + 1), y = I3(k, j, i, ny + 1, nx);
                double q = qv[h], th = (double)thb[b] + thp[h];
                st += tm ? th / (1.0 + RVOVRD * q) : th;
                sq += q;
                su += 0.5 * ((double)u[x] + u[x+1]);
                sv += 0.5 * ((double)v[y] + v[y+nx]);
                sz += __ddiv_rn(0.5 * ((double)phb[b] + php[h] + phb[b+bs] + php[h+plane]), G);
                sm += mup[(size_t)j * nx + i];
                count += 1.0;
            }
        }
    }
    out[id] = st;
    out[stride + id] = sq;
    out[2*stride + id] = su;
    out[3*stride + id] = sv;
    out[4*stride + id] = sz;
    out[5*stride + id] = sm;
    out[6*stride + id] = count;
}

extern "C" __global__
void live_steer(const float *add, float *thp, const float *thb, float *qv,
                float *u, float *v, int tm, int base3d, int nz, int ny, int nx)
{
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (size_t)(ny + 1) * (nx + 1)) return;
    int j = id / (nx + 1), i = id % (nx + 1);
    size_t n = nz;
    for (int k = 0; k < nz; ++k) {
        if (j < ny) u[I3(k, j, i, ny, nx + 1)] += (double)add[k];
        if (i < nx) v[I3(k, j, i, ny + 1, nx)] += (double)add[n+k];
        if (i >= nx || j >= ny) continue;
        size_t h = IDX3(k, j, i);
        double base = thb[base3d ? h : (size_t)k], q = qv[h];
        double th = base + thp[h];
        if (tm) th /= 1.0 + RVOVRD * q;
        th += add[2*n+k];
        q = fmax(0.0, q * add[3*n+k] + add[4*n+k]);
        qv[h] = q;
        thp[h] = (tm ? th * (1.0 + RVOVRD * q) : th) - base;
    }
}

extern "C" __global__
void live_bubble(float *thp, const float *thb, const float *php, const float *phb,
                 float *qv, const float *p, float x0, float y0, float dx,
                 float bx, float by, float radius, float height, float depth,
                 float kelvin, int keep_rh, int tm, int base3d, int nz, int ny, int nx)
{
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t plane = (size_t)ny * nx;
    if (id >= plane) return;
    int j = id / nx, i = id % nx;
    double rx = (x0 + i * (double)dx - bx) / radius;
    double ry = (y0 + j * (double)dx - by) / radius;
    double rxy2 = rx * rx + ry * ry;
    if (rxy2 >= 1.0) return;
    size_t bs = base3d ? plane : 1;
    double ground = (double)phb[base3d ? id : 0] + php[id];
    for (int k = 0; k < nz; ++k) {
        size_t h = k * plane + id, b = base3d ? h : (size_t)k;
        double centre = 0.5 * ((double)phb[b] + php[h] + phb[b+bs] + php[h+plane]);
        double rz = (__ddiv_rn(centre - ground, G) - height) / depth;
        double r2 = rxy2 + rz * rz;
        if (r2 >= 1.0) continue;
        double c = cos(1.5707963267948966 * sqrt(r2));
        double base = thb[b], q = qv[h], th = base + thp[h];
        if (tm) th /= 1.0 + RVOVRD * q;
        double next = th + kelvin * c * c;
        if (keep_rh) {
            double exner = pow(__ddiv_rn((double)p[h], P0), (double)RCP);
            double t = th * exner, tn = next * exner;
            q *= exp(17.67 * ((tn - 273.15) / (tn - 29.65) - (t - 273.15) / (t - 29.65)));
            qv[h] = q;
        }
        thp[h] = (tm ? next * (1.0 + RVOVRD * q) : next) - base;
    }
}
