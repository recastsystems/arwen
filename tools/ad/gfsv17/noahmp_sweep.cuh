// SPDX-License-Identifier: Apache-2.0
// Both products use the same column trace, including its last store to each
// output word. Only the linear sums are widened. The primals and edge weights
// come from the ordinary float tape.
__device__ __noinline__ void nmp_linear_sweep(
    ad::RevTape<float>& tape, void* const* inputs, double* work,
    size_t threads, bool tangent)
{
    using namespace ad;
    if (*tape.overflow) return;
    if (tape.peak_nodes) atomicMax(tape.peak_nodes, tape.n_nodes);
    const size_t tid = ad_flat_tid();
    // Coalesce the accumulator reads for all three tape layouts.
    auto accum = [&](uint32_t i) -> double& { return work[size_t(i) * threads + tid]; };
    auto node = [&](uint32_t i) -> RevNode<float> {
#ifdef AD_TAPE_SOA
        size_t pos = size_t(i) * threads + tid;
        RevNode<float> n;
        n.p0 = tape.p0_arr[pos];
        n.p1 = tape.p1_arr[pos];
        n.op.w0 = tape.w0_arr[pos];
        n.op.w1 = tape.w1_arr[pos];
        return n;
#else
        return tape.load_node(i);
#endif
    };
    auto outputs = [&]() {
        auto apply = [&](uint32_t id, const float* ptr) {
            if (tangent) {
                // For TL these addresses belong to private writable output buffers.
                *const_cast<float*>(ptr) = id == AD_NONE ? 0.0f : float(accum(id));
            } else if (id != AD_NONE) {
                accum(id) += *ptr;
            }
        };
#ifdef AD_FAST_STORE_TABLE
        for (unsigned s = 0; s < tape.n_stores; ++s)
            apply(tape.store_idxs[s], tape.store_ptrs[s]);
#endif
        for (uint32_t i = tape.last_store_node; i != AD_NONE; ) {
            auto n = node(i);
            apply(n.p1, reinterpret_cast<const float*>(n.leaf.global_idx));
#ifdef AD_TAPE_SOA
            i = ad_unpack_u32_from_adj(&tape.adj_arr[size_t(i) * threads + tid]);
#else
            i = ad_unpack_u32_from_adj(&tape.adj_lane[size_t(i) * AD_NODE_STRIDE]);
#endif
        }
    };
    if (tangent) {
        for (uint32_t i = 0; i < tape.n_nodes; ++i) {
            auto n = node(i);
            if (n.p0 == AD_STORE_TAG) continue;
            if (n.p0 == AD_LEAF_TAG) {
                accum(i) = static_cast<const float*>(inputs[n.p1])[n.leaf.global_idx];
            } else {
                double d = n.p0 == AD_NONE ? 0.0 : n.op.w0 * accum(n.p0);
                if (n.p1 != AD_NONE) d += n.op.w1 * accum(n.p1);
                accum(i) = d;
            }
        }
        outputs();
    } else {
        for (uint32_t i = 0; i < tape.n_nodes; ++i) accum(i) = 0.0;
        outputs();
        for (uint32_t i = tape.n_nodes; i-- > 0; ) {
            double d = accum(i);
            if (d == 0.0) continue;
            auto n = node(i);
            if (n.p0 == AD_LEAF_TAG) {
                static_cast<double*>(inputs[n.p1])[n.leaf.global_idx] += d;
            } else if (n.p0 != AD_STORE_TAG) {
                if (n.p0 != AD_NONE) accum(n.p0) += n.op.w0 * d;
                if (n.p1 != AD_NONE) accum(n.p1) += n.op.w1 * d;
            }
        }
    }
}
