// Pack weather fields directly into byte volumes and byte or short ground planes.
// Each thread walks one column, averaging and resampling the volume in height
// or collecting ground diagnostics, with a second ascent only for parcel energy.

struct LiveGrid {
    const unsigned long long *ptr;
    size_t plane;
    int ny, nx, tm, base3d;

    __device__ float get(int f, size_t h) const {
        const float *p = (const float *)ptr[f];
        return p ? p[h] : 0.0f;
    }
    __device__ float water(int f, size_t h) const {
        return fmaxf(0.0f, get(f, h));
    }
    __device__ float phi(int k, size_t h) const {
        return get(3, base3d ? h : k) + get(2, h);
    }
    __device__ float temp(int k, size_t h, float p, float q) const {
        float th = get(1, base3d ? h : k) + get(0, h);
        if (tm) th /= fmaxf(1.0f + RVOVRD * q, 1.0e-6f);
        return th * powf(__fdiv_rn(p, P0), RCP);
    }
    __device__ float u(int k, int j, int i) const {
        size_t h = I3(k, j, i, ny, (size_t)nx + 1);
        return 0.5f * (get(5, h) + get(5, h + 1));
    }
    __device__ float v(int k, int j, int i) const {
        size_t h = I3(k, j, i, (size_t)ny + 1, nx);
        return 0.5f * (get(6, h) + get(6, h + nx));
    }
    __device__ float w(size_t h) const {
        return 0.5f * (get(7, h) + get(7, h + plane));
    }
    __device__ float vort(int k, int j, int i, float dx) const {
        int l = max(0, i - 1), r = min(nx - 1, i + 1);
        int b = max(0, j - 1), t = min(ny - 1, j + 1);
        float dv = r > l ? (v(k, j, r) - v(k, j, l)) / (r - l) : 0.0f;
        float du = t > b ? (u(k, t, i) - u(k, b, i)) / (t - b) : 0.0f;
        return dx > 0.0f ? (dv - du) / dx : 0.0f;
    }
};

static __device__ float density(float p, float T, float q)
{
    float d = RD * T * (1.0f + 0.608f * q);
    return d > 0.0f ? p / d : 0.0f;
}

static __device__ float clip(float x, float lo, float hi)
{
    return fminf(hi, fmaxf(lo, x));
}

// With a fixed intercept, M/(pi*r*N0) is the inverse fourth power of the slope.
static __device__ float z_fixed(float M, float r, float N0)
{
    float x = __fdiv_rn(M, 3.14159265f * r * N0);    // r and N0 are constants in two calls
    float y = sqrtf(x);
    return (720.0e18f * N0 * x) * y * sqrtf(y);
}

static __device__ float z_eff(float rho, float T, float qr, float nr,
                              bool has_nr, float qs, float qg)
{
    if (rho <= 0.0f) return 0.0f;
    float Z = 0.0f;
    if (qr >= 1.0e-9f) {
        float M = rho * qr;
        if (has_nr && nr > 0.0f) {
            // Cancel density in N/M and clamp the cube of the slope directly.
            float pi_r = 3.14159265f * 1000.0f;
            float l3 = clip(pi_r * nr / qr, 6.4e7f, 1.0e15f);
            Z = (720.0e18f / pi_r) * M / l3;
        } else Z = z_fixed(M, 1000.0f, 8.0e6f);
    }
    float ice = T > 273.15f ? 1.0f : 0.224f;
    if (qs >= 1.0e-9f) {
        float N0 = fminf(2.0e8f, 2.0e6f * expf(0.12f * fmaxf(0.0f, 273.15f - T)));
        Z += ice * 0.01f * z_fixed(rho * qs, 100.0f, N0);
    }
    if (qg >= 1.0e-9f) Z += ice * 0.16f * z_fixed(rho * qg, 400.0f, 4.0e6f);
    return Z;
}

static __device__ float dbz(float Z)
{
    return 10.0f * log10f(fmaxf(Z, 1.0e-4f));
}

extern "C" __global__ void live_volume(const unsigned long long *ptr, const int *field,
    const float *law, int nfield, float z0, float a, float c, int tm, int base3d,
    int nz, int ny, int nx, int stride, int onz, int ony, int onx, unsigned char *out)
{
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t area = (size_t)ony * onx;
    if (id >= area || nfield <= 0 || onz <= 0) return;
    int j0 = (id / onx) * stride, i0 = (id % onx) * stride;
    int j1 = min(ny, j0 + stride), i1 = min(nx, i0 + stride);
    if (j0 >= j1 || i0 >= i1) return;
    float scale = 1.0f / ((j1 - j0) * (i1 - i0));
    LiveGrid g = {ptr, (size_t)ny * nx, ny, nx, tm, base3d};
    int mask = 0;
    for (int f = 0; f < nfield; ++f) mask |= 1 << field[f];
    const int cloud = 1, precip = 2, graupel = 4, radar = 8;
    const int mass = cloud | precip | graupel | radar;
    const int vertical = 16, east = 32, north = 64, temperature = 128;

    float prev[8] = {}, ground = 0.0f, last = 0.0f, bottom = 0.0f;
    int l = 0;
    // Compare in geopotential units to avoid rounding a boundary down on division.
    float z = z0 * G;
    for (int k = 0; k < nz && l < onz; ++k) {
        float cur[8] = {}, top = 0.0f;
        for (int j = j0; j < j1; ++j) {
            for (int i = i0; i < i1; ++i) {
                size_t h = IDX3(k, j, i);
                if (!k) bottom += g.phi(0, h);
                top += g.phi(k + 1, h + g.plane);
                if (mask & vertical) cur[4] += g.w(h);
                if (mask & east) cur[5] += g.u(k, j, i);
                if (mask & north) cur[6] += g.v(k, j, i);
                if (!(mask & (mass | temperature))) continue;
                float p = g.get(4, h);
                float q = (tm || (mask & mass)) ? g.get(8, h) : 0.0f;
                float T = g.temp(k, h, p, q);
                if (mask & temperature) cur[7] += T - 273.15f;
                if (!(mask & mass)) continue;
                float rho = density(p, T, q);
                float qs = (mask & (cloud | precip | radar)) ? g.water(12, h) : 0.0f;
                float qr = (mask & (precip | radar)) ? g.water(10, h) : 0.0f;
                float qg = (mask & (precip | graupel | radar)) ? g.water(13, h) : 0.0f;
                if (mask & cloud) cur[0] += rho * (g.water(9, h) + g.water(11, h) + qs) * 1000.0f;
                if (mask & precip) cur[1] += rho * (qr + qg + (T > 271.15f ? qs : 0.0f)) * 1000.0f;
                if (mask & graupel) cur[2] += rho * qg * 1000.0f;
                if (mask & radar) cur[3] += z_eff(rho, T, qr, g.get(14, h), ptr[14] != 0, qs, qg);
            }
        }
        if (!k) ground = bottom * scale;
        float center = 0.5f * (bottom + top) * scale;
        bottom = top;
        #pragma unroll
        for (int b = 0; b < 8; ++b) cur[b] *= scale;
        while (l < onz && (z <= center || k == nz - 1)) {
            float t = k && center > last ? clip((z - last) / (center - last), 0.0f, 1.0f) : 1.0f;
            for (int f = 0; f < nfield; ++f) {
                int b = field[f];
                // Constant indices keep both levels in registers.
                float v = 0.0f;
                #pragma unroll
                for (int m = 0; m < 8; ++m)
                    if (m == b) v = t == 1.0f ? cur[m] : prev[m] + t * (cur[m] - prev[m]);
                if (b < 4 && (z < ground || z > center)) v = 0.0f;
                if (b == 3) v = dbz(v);
                float A = law[2*f], B = law[2*f + 1];
                float raw = b < 3 ? log1pf(fmaxf(v, 0.0f) * B) * A : (v - A) * B;
                out[((size_t)f * onz + l) * area + id] = __float2uint_rn(clip(raw, 0.0f, 255.0f));
            }
            ++l;
            z = (z0 + a * l + c * l * l) * G;
        }
        last = center;
        #pragma unroll
        for (int b = 0; b < 8; ++b) prev[b] = cur[b];
    }
}

static __device__ float dew(float q, float p)
{
    q = fmaxf(q, 0.0f);
    float e = fmaxf(1.0f, q * p / (0.622f + q));
    float x = logf(__fdiv_rn(e, 611.2f));
    return 243.5f * x / fmaxf(17.67f - x, 1.0e-6f);
}

static __device__ float hail(float M)
{
    if (M < 1.0e-5f) return 0.0f;
    float zs = clip(3.0f + (2.0f / 7.0f) * (log10f(M) + 8.0f), 2.0f, 6.0f);
    float d = 10050.0f * sqrtf(sqrtf(M / (powf(10.0f, zs) * 3.14159265f * 500.0f)));
    return d >= 5.0f ? fminf(d, 120.0f) : 0.0f;
}

static __device__ float speed(float u, float v)
{
    return sqrtf(u*u + v*v);
}

// Work in log equivalent potential temperature for both selection and ascent.
static __device__ float log_ep(float T, float tl, float q, float lp)
{
    return logf(T) + 0.2854f * (1.0f - 0.28f*q) * lp
         + (3376.0f / tl - 2.54f) * q * (1.0f + 0.81f*q);
}

static __device__ float sat_q(float T, float p)
{
    float e = 611.2f * expf(17.67f * (T - 273.15f) / (T - 29.65f));
    e = fminf(e, 0.99f * p);
    return 0.622f * e / (p - e);
}

struct Parcel {
    int level;
    float p, T, q, tl, target;

    __device__ void consider(int k, float pk, float Tk, float qk) {
        if (!(pk > 0.0f && Tk > 56.0f)) return;
        qk = fmaxf(0.0f, qk);
        float td = fminf(Tk, dew(qk, pk) + 273.15f);
        float lcl = 56.0f + 1.0f / (1.0f / (td - 56.0f) + __fdiv_rn(logf(Tk / td), 800.0f));
        float ep = log_ep(Tk, lcl, qk, logf(P0 / pk));
        if (level < 0 || ep > target) {
            level = k;
            p = pk;
            T = Tk;
            q = qk;
            tl = qk > 0.0f ? lcl : 0.0f;
            target = ep;
        }
    }

    __device__ float energy(const LiveGrid &g, size_t id, int nz) const {
        if (level < 0) return 0.0f;
        size_t h = id + (size_t)(level + 1) * g.plane;
        float bottom = g.phi(level + 1, h), Tp = T, sum = 0.0f;
        for (int k = level + 1; k < nz; ++k, h += g.plane) {
            float top = g.phi(k + 1, h + g.plane), dphi = top - bottom;
            bottom = top;
            float pk = g.get(4, h), qk = g.get(8, h);
            if (!(pk > 0.0f)) continue;
            float env = g.temp(k, h, pk, qk) * (1.0f + 0.608f*qk);
            float dry = T * powf(pk / p, RCP), qp = q;
            if (dry >= tl) Tp = dry;
            else {
                float lp = logf(P0 / pk);
                Tp = fmaxf(100.0f, fminf(Tp, tl));
                for (int n = 0; n < 4; ++n) {
                    float s = sat_q(Tp, pk), d = Tp - 29.65f;
                    float ds = s * (1.0f + __fdiv_rn(s, 0.622f)) * (17.67f * 243.5f) / (d*d);
                    float slope = (1.0f - 3376.0f * s * (1.0f + 0.81f*s) / Tp) / Tp
                        + ds * ((3376.0f / Tp - 2.54f) * (1.0f + 1.62f*s) - 0.2854f*0.28f*lp);
                    if (!(slope > 0.0f)) break;
                    float step = (log_ep(Tp, Tp, s, lp) - target) / slope;
                    Tp = fmaxf(100.0f, Tp - step);
                    if (fabsf(step) < 0.001f) break;
                }
                qp = sat_q(Tp, pk);
            }
            float tv = Tp * (1.0f + 0.608f*qp);
            if (env > 0.0f && tv > env) sum += dphi * (tv - env) / env;
        }
        return sum;
    }
};

static __device__ void put_ground(unsigned char *dst, size_t id, int f,
                                  const float *law, float value)
{
    float raw = (value - law[2*f]) * law[2*f + 1];
    if (f == 0 || (f >= 13 && f <= 15)) {
        dst[id] = __float2uint_rn(clip(raw, 0.0f, 255.0f));
    } else {
        unsigned short x = __float2uint_rn(clip(raw, 0.0f, 65535.0f));
        if ((size_t)dst & 1) {
            dst[2*id] = (unsigned char)x;
            dst[2*id + 1] = (unsigned char)(x >> 8);
        } else ((unsigned short *)dst)[id] = x;
    }
}

#define WANT(f) (off[f] >= 0)
#define PUT(f, value) do { if (WANT(f)) put_ground(out + off[f], id, f, law, (value)); } while (0)

extern "C" __global__ void live_ground(const unsigned long long *ptr, const long long *off,
    const float *law, int tm, int base3d, int nz, int ny, int nx, float dx, float dt,
    float span_s, int sj, int si, int from_level, unsigned char *out)
{
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    LiveGrid g = {ptr, (size_t)ny * nx, ny, nx, tm, base3d};
    if (id >= g.plane) return;
    int j = id / nx, i = id % nx;
    PUT(0, ptr[30] ? ((const unsigned char *)ptr[30])[id] : 0);
    PUT(4, g.get(25, id) - 273.15f);
    PUT(16, g.get(31, id));
    PUT(17, g.get(27, id));
    PUT(22, g.get(26, id));
    PUT(32, __fdiv_rn(g.get(28, id), 0.45f));

    if (WANT(9) || WANT(10) || WANT(11)) {
        long long y = (long long)j + sj, x = (long long)i + si;
        bool sums = ptr[34] && span_s > 0.0f && y >= 0 && y < ny && x >= 0 && x < nx;
        size_t old = sums ? (size_t)y * nx + x : 0;
        float seconds = sums ? span_s : dt;
        float rate = seconds > 0.0f ? 3600.0f / seconds : 0.0f;
        float snow = 0.0f, ice = 0.0f;
        if (WANT(9) || WANT(10)) snow = sums ? g.get(32, id) - g.get(35, old) : g.get(38, id);
        if (WANT(9) || WANT(11)) ice = sums ? g.get(33, id) - g.get(36, old) : g.get(39, id);
        if (WANT(9)) {
            float total = sums ? g.get(31, id) - g.get(34, old) : g.get(37, id);
            PUT(9, fmaxf(0.0f, total - snow - ice) * rate);
        }
        PUT(10, snow * rate);
        PUT(11, ice * rate);
    }

    bool clouds = WANT(18) || WANT(19), shear = WANT(26) || WANT(27);
    // Stop after the last required height, including the upper shear bracket.
    float limit = 0.0f;
    if (WANT(21) || WANT(26) || WANT(29)) limit = 1000.0f;
    if (WANT(8)) limit = 1500.0f;
    if (WANT(13)) limit = 2000.0f;
    if (WANT(7) || WANT(25) || WANT(30)) limit = 3000.0f;
    if (WANT(28)) limit = 5000.0f;
    if (WANT(14) || WANT(27)) limit = 6000.0f;
    if (WANT(15) || clouds || WANT(20) || WANT(31)) limit = 1.0e30f;
    bool column = limit > 0.0f;
    float ground = (column || WANT(1) || WANT(24)) ? g.phi(0, id) : 0.0f;
    PUT(1, __fdiv_rn(ground, G));
    float u0 = ((WANT(5) && !ptr[20]) || WANT(7) || shear) ? g.u(0, j, i) : 0.0f;
    float v0 = ((WANT(6) && !ptr[21]) || WANT(7) || shear) ? g.v(0, j, i) : 0.0f;
    float u10 = (WANT(5) || WANT(7)) && ptr[20] ? g.get(20, id) : u0;
    float v10 = (WANT(6) || WANT(7)) && ptr[21] ? g.get(21, id) : v0;
    PUT(5, u10);
    PUT(6, v10);
    float s10 = WANT(7) ? speed(u10, v10) : 0.0f;
    float pbl = WANT(7) ? g.get(29, id) : 0.0f;
    float t2 = (WANT(2) || WANT(3)) ? g.get(22, id) : 0.0f;
    bool need_t2 = (WANT(2) || WANT(3)) && t2 < 150.0f;
    float ps = (WANT(3) || WANT(24)) ? g.get(24, id) : 0.0f;
    if (!need_t2) {
        PUT(2, t2 - 273.15f);
        PUT(3, fminf(t2 - 273.15f, dew(g.get(ptr[23] ? 23 : 8, id), ptr[24] ? ps : g.get(4, id))));
    }
    if (!column && !need_t2 && !WANT(12) && !WANT(23) && !WANT(24)) return;

    float bottom = ground, gust = s10, wlow = 0.0f, warm = 0.0f;
    float low = 0.0f, mid = 0.0f, high = 0.0f, base = 0.0f, roof = 0.0f;
    bool found = false;
    float zmax = 0.0f, zlow = 0.0f, uh = 0.0f, vort = 0.0f;
    float prevZ = 0.0f, prevU = u0, prevV = v0, sh1 = 0.0f, sh6 = 0.0f;
    float nearest = 1.0e30f, flash = 0.0f, frozen = 0.0f;
    Parcel parcel = {};
    parcel.level = -1;
    for (int k = 0; k < nz; ++k) {
        size_t h = (size_t)k * g.plane + id;
        // Face and centre positions are geopotentials. Thickness is in metres.
        float top = (column || WANT(24)) ? g.phi(k + 1, h + g.plane) : bottom;
        float dz = __fdiv_rn(top - bottom, G), center = 0.5f * (bottom + top), z = center - ground;
        bool path = z < 2000.0f*G ? WANT(13) : (z <= 6000.0f*G ? WANT(14) : WANT(15));
        bool radar = WANT(20) || (WANT(21) && z < 1000.0f*G);
        bool nose = WANT(30) && z >= 300.0f*G && z <= 3000.0f*G;
        bool source = WANT(25) && z <= 3000.0f*G;
        bool mass = path || radar || WANT(31) || (!k && (WANT(12) || WANT(23)));
        float qc = (path || clouds || (!k && WANT(23))) ? g.water(9, h) : 0.0f;
        float qi = (path || clouds || WANT(31)) ? g.water(11, h) : 0.0f;
        float qs = (path || clouds || radar || WANT(31)) ? g.water(12, h) : 0.0f;
        float qg = (radar || WANT(31) || (!k && WANT(12))) ? g.water(13, h) : 0.0f;
        float cloud = qc + qi + 0.25f * qs;
        if (clouds && cloud > 1.0e-5f) {
            if (!found) base = bottom;
            found = true;
            roof = top;
        }
        bool up = WANT(28) && z >= 2000.0f*G && z < 5000.0f*G;
        bool wl = WANT(8) && z >= 300.0f*G && z <= 1500.0f*G;
        float w = (up || wl || WANT(31)) ? g.w(h) : 0.0f;
        if (wl && fabsf(w) > fabsf(wlow)) wlow = w;
        if (up || (WANT(29) && z < 1000.0f*G)) {
            float rot = g.vort(k, j, i, dx);
            if (up) uh += fmaxf(w, 0.0f) * rot * dz;
            else if (fabsf(rot) > fabsf(vort)) vort = rot;
        }

        if (mass || nose || source || (!k && (need_t2 || WANT(24)))) {
            bool vapor = tm || mass || source || (!k && need_t2 && WANT(3) && !ptr[23]);
            float p = g.get(4, h), q = vapor ? g.get(8, h) : 0.0f;
            float T = g.temp(k, h, p, q);
            float rho = mass ? density(p, T, q) : 0.0f;
            if (!k) {
                if (need_t2) {
                    PUT(2, T - 273.15f);
                    PUT(3, fminf(T - 273.15f, dew(ptr[23] ? g.get(23, id) : q, ptr[24] ? ps : p)));
                }
                PUT(12, hail(rho * qg));
                if (WANT(23)) {
                    float L = rho * qc * 1000.0f;
                    float scale = rho * 1000.0f;
                    float rain = scale * g.water(10, h);
                    float ice = scale * g.water(11, h);
                    float snow = scale * g.water(12, h);
                    float graupel = scale * g.water(13, h);
                    float fog = L < 1.0e-4f ? 0.0f : 3.912f / (1002.0f * powf(L, -0.6473f));
                    float ext = 0.0f;
                    if (rain > 0.0f) ext += 2.24f * powf(rain, 0.75f);
                    if (graupel > 0.0f) ext += 2.24f * powf(graupel, 0.75f);
                    ext += 327.8f * ice;
                    if (snow > 0.0f) ext += 10.36f * powf(snow, 0.7776f);
                    float beta = fog + 1.0e-3f * ext;
                    PUT(23, beta <= 3.912e-5f ? 100000.0f : clip(3.912f / beta, 20.0f, 100000.0f));
                }
                if (WANT(24)) {
                    // On a fine grid from this level's pressure: psfc is the column's weight, in a storm not the pressure there.
                    if (from_level || !ptr[24]) ps = T > 0.0f ? p * expf(z / (RD * T)) : p;
                    float Tsea = T + 0.0065f * __fdiv_rn(center, G);
                    float ratio = Tsea > 0.0f ? 1.0f - 0.0065f * __fdiv_rn(ground, G) / Tsea : 1.0f;
                    PUT(24, 0.01f * ps * powf(fmaxf(1.0e-6f, ratio), -5.257f));
                }
            }
            if (source) parcel.consider(k, p, T, q);
            if (nose) warm = fmaxf(warm, T);
            if (path) {
                float amount = rho * cloud * dz;
                if (z < 2000.0f*G) low += amount;
                else if (z <= 6000.0f*G) mid += amount;
                else high += amount;
            }
            if (radar) {
                float Z = z_eff(rho, T, g.water(10, h), g.get(14, h), ptr[14] != 0, qs, qg);
                if (WANT(20)) zmax = fmaxf(zmax, Z);
                if (WANT(21) && z < 1000.0f*G) zlow = fmaxf(zlow, Z);
            }
            if (WANT(31)) {
                frozen += rho * (qi + qs + qg) * dz;
                float delta = fabsf(T - 258.15f);
                if (delta < nearest) {
                    nearest = delta;
                    flash = 0.95f * 0.042f * fmaxf(w, 0.0f) * qg * 1000.0f;
                }
            }
        }

        bool mix = WANT(7) && (!k || z <= pbl*G) && z < 3000.0f*G;
        bool s1 = WANT(26) && prevZ < 1000.0f*G, s6 = WANT(27) && prevZ < 6000.0f*G;
        if (mix || s1 || s6) {
            float u = k ? g.u(k, j, i) : u0, v = k ? g.v(k, j, i) : v0;
            if (mix) gust = fmaxf(gust, s10 + (speed(u, v) - s10) * (1.0f - fminf(0.5f, __fdiv_rn(z, 2000.0f*G))));
            if (s1 || s6) {
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    float goal = (m ? 6000.0f : 1000.0f) * G;
                    if ((m ? s6 : s1) && (z >= goal || k == nz - 1)) {
                        float t = z > prevZ ? fminf(1.0f, (goal - prevZ) / (z - prevZ)) : 1.0f;
                        float s = speed(prevU + t*(u - prevU) - u0, prevV + t*(v - prevV) - v0);
                        if (m) sh6 = s;
                        else sh1 = s;
                    }
                }
                prevU = u;
                prevV = v;
                prevZ = z;
            }
        }
        bottom = top;
        if (!column || z >= limit*G) break;
    }
    PUT(7, gust);
    PUT(8, wlow);
    PUT(13, -expm1f(__fdiv_rn(-low, 0.02f)));
    PUT(14, -expm1f(__fdiv_rn(-mid, 0.02f)));
    PUT(15, -expm1f(__fdiv_rn(-high, 0.02f)));
    PUT(18, __fdiv_rn(base, G));
    PUT(19, __fdiv_rn(roof, G));
    PUT(20, fmaxf(-30.0f, dbz(zmax)));
    PUT(21, fmaxf(-30.0f, dbz(zlow)));
    PUT(26, sh1);
    PUT(27, sh6);
    PUT(28, uh);
    PUT(29, vort);
    PUT(30, warm > 0.0f ? warm - 273.15f : 0.0f);
    PUT(31, flash < 0.01f ? 0.0f : flash + 0.01f * frozen);
    PUT(25, parcel.energy(g, id, nz));
}

#undef PUT
#undef WANT
