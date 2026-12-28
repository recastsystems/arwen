    // Each 64-thread block owns one (species, column). These are exactly
    // the velocity gates in the five fallout helpers (hail shares graupel).
    // No eligible layer means a zero Courant rate. As on their zero path
    // write this step's export but leave every prognostic word untouched.
    const int col = blockIdx.x;
    const int level = threadIdx.x;
    const int species = category == 5 ? NSSL2_QC : NSSL2_QR + category;
    const float floor = (species == NSSL2_QR || species >= NSSL2_QG) ? 1.e-12f : 1.e-13f;
    float* receipt = category == 5 ? ignored_accumulator : category_export + category * ncol;
    if (!__syncthreads_or(level < nz && state[species * n + level * ncol + col] > floor)) {
        if (!level) receipt[col] = 0.0f;
        return;
    }
