// Extra constraint on the longer storm-scale step. Keep the existing WRF
// probe and its compiled module unchanged for ordinary clocks. A graph
// reads the replay step from the same dt buffer as the WRF reduction.
extern "C" __global__
void jet_cfl(const real* __restrict__ u, const real* __restrict__ v,
             const real* __restrict__ msfu, const real* __restrict__ msfv,
             unsigned int* __restrict__ peak, const real* dt_buf,
             real dt, real rdx, real rdy, real weight,
             int nz, int ny, int nx, int i0, int width, int j0, int height)
{
    // Each tile visits its owned mass cells, including the lowest level.
    // Sum locally so peaks from unrelated columns never reinforce.
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int plane = width * height;
    real value = 0.0f;
    if (t < (size_t)nz * plane) {
        int k = t / plane;
        int cell = t - (size_t)k * plane;
        int j = j0 + cell / width, i = i0 + cell % width;
        size_t su = (size_t)j * (nx + 1) + i;
        size_t sv = (size_t)j * nx + i;
        // Match the launch scan: either bounding face can carry the peak.
        size_t uk = (size_t)k * ny * (nx + 1) + su;
        size_t vk = (size_t)k * (ny + 1) * nx + sv;
        real cu = fmaxf(fabsf(u[uk] * msfu[su] * rdx),
                        fabsf(u[uk + 1] * msfu[su + 1] * rdx));
        real cv = fmaxf(fabsf(v[vk] * msfv[sv] * rdy),
                        fabsf(v[vk + nx] * msfv[sv + nx] * rdy));
        value = (cu + cv) * (dt_buf ? dt_buf[0] : dt) * weight;
    }
    for (int offset = 16; offset; offset /= 2)
        value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
    if ((threadIdx.x & 31) == 0)
        atomicMax(peak, __float_as_uint(value));
}
