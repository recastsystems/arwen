// surface_limits bounds skin and soil temperatures and counts affected columns.
// calm_sun_exchange raises weak heat exchange over sunlit, snow-free land.

extern "C" __global__ void surface_limits(real* tsk, real* tslb,
                                         const real lowest, const real highest,
                                         const int nsoil, const int n, unsigned* seen)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    real peak = highest;
    bool below = false;
    // Layer -1 is the skin.
    for (int k = -1; k < nsoil; ++k) {
        real& temp = k < 0 ? tsk[i] : tslb[k * n + i];
        if (temp > highest) {
            if (temp > peak) peak = temp;
            temp = highest;
        } else if (temp < lowest) {
            below = true;
            temp = lowest;
        }
    }
    if (peak > highest) {
        atomicAdd(&seen[0], 1u);
        atomicMax(&seen[2], __float_as_uint(peak));
        atomicExch(&seen[3], (unsigned)i);
    }
    if (below) atomicAdd(&seen[1], 1u);
}

extern "C" __global__ void calm_sun_exchange(const real* swdown, const real* xland,
                                            const real* snow, real* chs, real* chs2,
                                            real* cqs2, const real least, const int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    if (xland[i] < 1.5f && swdown[i] > 50.0f && snow[i] < 1.0f) {
        const real f = least * fminf(__fdiv_rn(swdown[i], 400.0f), 1.0f);
        if (chs[i] < f) {
            chs[i] = f;
            const real f2 = 1.3f * f;
            if (chs2[i] < f2) chs2[i] = f2;
            if (cqs2[i] < f2) cqs2[i] = f2;
        }
    }
}
