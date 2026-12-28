    // All collection, phase-change and sediment-input rates need condensate.
    // Only primary ice can start from vapour alone. Its target gradient must
    // be positive even for a rising, supersaturated cell. Keep the entire
    // rate and limiter path in every cell where nucleation can occur.
    if (raw_qc <= 0.0f && raw_qr <= 0.0f && raw_qi <= 0.0f &&
        raw_qs <= 0.0f && raw_qg <= 0.0f && raw_qh <= 0.0f) {
        const int level = idx / ncol;
        const int lower = idx - (level > 0 ? ncol : 0);
        const int upper = idx + (min(level + 1, nz - 2) - level) * ncol;
        if (!(temperature_k[idx] < 268.15f &&
              primary_ice_target_m3[upper] > primary_ice_target_m3[lower])) {
            // normalize_state clears inactive cloud/ice numbers. final_bounds
            // clamps every mass and zeroes all six number moments. CCN and
            // both volumes still get their own independent lower bound.
            state[QV * n + idx] = fmaxf(raw_qv, 0.0f);
            #pragma unroll
            for (int field = QC; field <= NH; ++field)
                state[field * n + idx] = 0.0f;
            state[NN * n + idx] = fmaxf(state[NN * n + idx], 0.0f);
            state[VG * n + idx] = fmaxf(state[VG * n + idx], 0.0f);
            state[VH * n + idx] = fmaxf(state[VH * n + idx], 0.0f);
            return;
        }
    }
