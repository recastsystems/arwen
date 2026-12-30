# SPDX-License-Identifier: Apache-2.0
"""FP32 stage-checkpointed generated tangent-linear and adjoint for REAL UNREGULARIZED TEMPO v3.2.5.

Zero hand-written adjoint equations. Zero ``regularized=True`` / ``held_precip=True`` shortcuts.
Stage A local differentials and the semi-Lagrangian reverse tape accumulate in binary64.
Primal state, checkpoints and derivative fields are float32.

Generated directly from the unmodified engine ``core/kernels/tempo325/*.cuh`` headers (SHA-256 pinned
against ``gpuwm.ad.tempo_gfs.PINS.json``):
- Exact IEEE FP32 primal division ``a.v / b.v`` with hardware ``__frcp_rn`` + SFU FP32 transcendentals
  (``__expf``, ``__logf``, ``__log10f``, ``__exp2f(y * __log2f(x))``) used identically in primal, TL,
  and AD. Derivative passes share a primal evaluator where cancellation changes branch decisions.
- Non-cancelling post-Stage-A/B mixing-ratio state interface (eliminates ``q0 + qten*dt`` cancellation).
- Stage A (Pointwise microphysics): split zero-tape kernels using one five-direction cell evaluator
  (1 thread per ``(k, col)``, stripped ``TempoWork``, hoisted dry guards, separate Pass 0/1 kernels).
- Stage B (Vertical sedimentation): 5 per-species blocks;
  * TL via generated ``DF32<1>`` (0 tape).
  * AD for Eulerian species (cloud, ice, snow) + ALL 5 fallspeeds + rain/graupel check_and_update:
    100% ZERO-TAPE via inlined 2-color Curtis-Powell-Reid ``DF32<7>`` and pointwise ``DF32<3>/<5>/<7>``
    on the exact generated forward routines!
  * AD for semi-Lagrangian sedimentation (rain, graupel): dedicated SL-only kernels, stripped 10-array
    ``TempoWork``, ``substeps == 1`` zero-checkpoint fast path, 1-word packed ``uint32`` ``MiniTapeCtx``
    (zero ``b_buf``, 32-bit offsets), compacted active-rain/cloud column lists -> all 188 SMs saturated!
- Stage C (Pointwise freeze/melt + final update + surface diagnostics): split-species generated
  ``DF32<K>`` (0 tape).
"""
from __future__ import annotations

import hashlib
import re
import os
from pathlib import Path
import numpy as np

from gpuwm.ad.tempo_gfs import runtime as R
from gpuwm.ad.tempo_gfs.generate import (
    START_MARKER,
    VERSION,
    check_pins,
    forward_digests,
    kernel_dir,
)

# ---------------------------------------------------------------------------
# Checked anchors inside unmodified tempo325 headers
# ---------------------------------------------------------------------------
_MATH_START = "// Elementary functions.  TEMPO's Fortran calls"
_MATH_END = "#ifndef TEMPO_NZ_MAX"
_ANCHOR_MAIN_START = "TEMPO_HDN inline void tempo_main_column("

_MATH_F32_SFU = r"""// Pure-FP32 hardware SFU math (zero .f64 PTX ops; identical in primal, TL, and AD)
__device__ __forceinline__ float tempo_exp(float x) { return __expf(x); }
__device__ __forceinline__ float tempo_log(float x) { return __logf(x); }
__device__ __forceinline__ float tempo_log10(float x) { return __log10f(x); }
__device__ __forceinline__ float tempo_pow(float x, float y) {
  if (x > 0.0f) return __powf(x, y);
  return (x == 0.0f) ? (y == 0.0f ? 1.0f : 0.0f) : ::powf(x, y);
}
"""

_DUAL_CUH = r"""
// =========================================================================
// Vector duals with an FP32 primal and local differential accumulators.
// =========================================================================
namespace DUAL_NAMESPACE {

template<int K>
struct DF32 {
  float v;
  DIFFERENTIAL d[K];
  DF32() = default;
  __device__ __forceinline__ DF32(float x) : v(x) {
    #pragma unroll
    for (int m = 0; m < K; ++m) d[m] = 0.0f;
  }
  __device__ __forceinline__ DF32(int x) : v((float)x) {
    #pragma unroll
    for (int m = 0; m < K; ++m) d[m] = 0.0f;
  }
  __device__ __forceinline__ explicit operator int() const { return (int)v; }
  __device__ __forceinline__ explicit operator bool() const { return v != 0.0f; }
};

template<int K>
__device__ __forceinline__ DF32<K> df_seed(float x, int idx) {
  DF32<K> r(x);
  if (idx >= 0 && idx < K) r.d[idx] = 1.0f;
  return r;
}

template<int K>
__device__ __forceinline__ DF32<K> df_tan(float x, float dx) {
  DF32<K> r(x);
  r.d[0] = dx;
  return r;
}

template<int K>
__device__ __forceinline__ DF32<K> operator+(const DF32<K>& a, const DF32<K>& b) {
  DF32<K> r; r.v = a.v + b.v;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = a.d[m] + b.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> operator+(const DF32<K>& a, float b) { DF32<K> r = a; r.v += b; return r; }
template<int K> __device__ __forceinline__ DF32<K> operator+(float a, const DF32<K>& b) { DF32<K> r = b; r.v += a; return r; }
template<int K> __device__ __forceinline__ DF32<K> operator+(const DF32<K>& a, int b) { return a + (float)b; }
template<int K> __device__ __forceinline__ DF32<K> operator+(int a, const DF32<K>& b) { return (float)a + b; }

template<int K>
__device__ __forceinline__ DF32<K> operator-(const DF32<K>& a, const DF32<K>& b) {
  DF32<K> r; r.v = a.v - b.v;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = a.d[m] - b.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> operator-(const DF32<K>& a, float b) { DF32<K> r = a; r.v -= b; return r; }
template<int K> __device__ __forceinline__ DF32<K> operator-(float a, const DF32<K>& b) {
  DF32<K> r; r.v = a - b.v;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = -b.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> operator-(const DF32<K>& a, int b) { return a - (float)b; }
template<int K> __device__ __forceinline__ DF32<K> operator-(int a, const DF32<K>& b) { return (float)a - b; }
template<int K> __device__ __forceinline__ DF32<K> operator-(const DF32<K>& a) {
  DF32<K> r; r.v = -a.v;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = -a.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> operator+(const DF32<K>& a) { return a; }

template<int K>
__device__ __forceinline__ DF32<K> operator*(const DF32<K>& a, const DF32<K>& b) {
  DF32<K> r; r.v = a.v * b.v;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = a.d[m] * b.v + a.v * b.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> operator*(const DF32<K>& a, float b) {
  DF32<K> r; r.v = a.v * b;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = a.d[m] * b;
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> operator*(float a, const DF32<K>& b) { return b * a; }
template<int K> __device__ __forceinline__ DF32<K> operator*(const DF32<K>& a, int b) { return a * (float)b; }
template<int K> __device__ __forceinline__ DF32<K> operator*(int a, const DF32<K>& b) { return (float)a * b; }

template<int K>
__device__ __forceinline__ DF32<K> operator/(const DF32<K>& a, const DF32<K>& b) {
  const float inv = __frcp_rn(b.v);
  const float q = a.v / b.v;
  DF32<K> r; r.v = q;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = (a.d[m] - q * b.d[m]) * inv;
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> operator/(const DF32<K>& a, float b) {
  const float inv = __frcp_rn(b);
  DF32<K> r; r.v = a.v / b;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = a.d[m] * inv;
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> operator/(float a, const DF32<K>& b) {
  const float inv = __frcp_rn(b.v);
  const float q = (a == 1.0f) ? inv : (a / b.v);
  const float c = -q * inv;
  DF32<K> r; r.v = q;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = c * b.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> operator/(const DF32<K>& a, int b) { return a / (float)b; }
template<int K> __device__ __forceinline__ DF32<K> operator/(int a, const DF32<K>& b) { return (float)a / b; }

template<int K> __device__ __forceinline__ DF32<K>& operator+=(DF32<K>& a, const DF32<K>& b) { a = a + b; return a; }
template<int K> __device__ __forceinline__ DF32<K>& operator-=(DF32<K>& a, const DF32<K>& b) { a = a - b; return a; }
template<int K> __device__ __forceinline__ DF32<K>& operator*=(DF32<K>& a, const DF32<K>& b) { a = a * b; return a; }
template<int K> __device__ __forceinline__ DF32<K>& operator/=(DF32<K>& a, const DF32<K>& b) { a = a / b; return a; }
template<int K> __device__ __forceinline__ DF32<K>& operator+=(DF32<K>& a, float b) { a.v += b; return a; }
template<int K> __device__ __forceinline__ DF32<K>& operator-=(DF32<K>& a, float b) { a.v -= b; return a; }
template<int K> __device__ __forceinline__ DF32<K>& operator*=(DF32<K>& a, float b) { a = a * b; return a; }
template<int K> __device__ __forceinline__ DF32<K>& operator/=(DF32<K>& a, float b) { a = a / b; return a; }

#define DF_CMP(OP) \
template<int K> __device__ __forceinline__ bool operator OP(const DF32<K>& a, const DF32<K>& b) { return a.v OP b.v; } \
template<int K> __device__ __forceinline__ bool operator OP(const DF32<K>& a, float b) { return a.v OP b; } \
template<int K> __device__ __forceinline__ bool operator OP(float a, const DF32<K>& b) { return a OP b.v; } \
template<int K> __device__ __forceinline__ bool operator OP(const DF32<K>& a, int b) { return a.v OP (float)b; } \
template<int K> __device__ __forceinline__ bool operator OP(int a, const DF32<K>& b) { return (float)a OP b.v; }
DF_CMP(<) DF_CMP(>) DF_CMP(<=) DF_CMP(>=) DF_CMP(==) DF_CMP(!=)
#undef DF_CMP

template<int K> __device__ __forceinline__ DF32<K> tempo_exp(const DF32<K>& x) {
  const float z = __expf(x.v);
  DF32<K> r; r.v = z;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = z * x.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> tempo_log(const DF32<K>& x) {
  const float z = __logf(x.v);
  const float inv = __frcp_rn(x.v);
  DF32<K> r; r.v = z;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = inv * x.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> tempo_log10(const DF32<K>& x) {
  const float z = __log10f(x.v);
  const float inv = 0.43429448190325182765f * __frcp_rn(x.v);
  DF32<K> r; r.v = z;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = inv * x.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> tempo_pow(const DF32<K>& x, const DF32<K>& y) {
  const float z = ::tempo_pow(x.v, y.v);
  const float px = (y.v == 0.0f) ? 0.0f : (x.v != 0.0f ? (z != 0.0f ? y.v * (z / x.v) : y.v * ::tempo_pow(x.v, y.v - 1.0f)) : (y.v == 1.0f ? 1.0f : 0.0f));
  const float py = (x.v > 0.0f) ? z * __logf(x.v) : 0.0f;
  DF32<K> r; r.v = z;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = px * x.d[m] + py * y.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> tempo_pow(const DF32<K>& x, float y) {
  const float z = ::tempo_pow(x.v, y);
  const float px = (y == 0.0f) ? 0.0f : (x.v != 0.0f ? (z != 0.0f ? y * (z / x.v) : y * ::tempo_pow(x.v, y - 1.0f)) : (y == 1.0f ? 1.0f : 0.0f));
  DF32<K> r; r.v = z;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = px * x.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> tempo_pow(float x, const DF32<K>& y) {
  const float z = ::tempo_pow(x, y.v);
  const float py = (x > 0.0f) ? z * __logf(x) : 0.0f;
  DF32<K> r; r.v = z;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = py * y.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> sqrt(const DF32<K>& x) {
  const float z = ::sqrtf(x.v);
  const float p = (x.v > 0.0f) ? (0.5f * __frcp_rn(z)) : 0.0f;
  DF32<K> r; r.v = z;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = p * x.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> fabs(const DF32<K>& x) {
  const float s = ::signbit(x.v) ? -1.0f : 1.0f;
  DF32<K> r; r.v = ::fabsf(x.v);
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = s * x.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> trunc(const DF32<K>& x) { return DF32<K>(::truncf(x.v)); }
template<int K> __device__ __forceinline__ DF32<K> copysign(const DF32<K>& a, const DF32<K>& b) {
  const float s = (::signbit(a.v) != ::signbit(b.v)) ? -1.0f : 1.0f;
  DF32<K> r; r.v = ::copysignf(a.v, b.v);
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = s * a.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> cos(const DF32<K>& x) {
  const float s = -::sinf(x.v);
  DF32<K> r; r.v = ::cosf(x.v);
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = s * x.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> sin(const DF32<K>& x) {
  const float c = ::cosf(x.v);
  DF32<K> r; r.v = ::sinf(x.v);
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = c * x.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> tgamma(const DF32<K>& x) {
  float xv = x.v, r = 0.0f;
  while (xv < 6.0f && xv > 0.0f) { r -= 1.0f / xv; xv += 1.0f; }
  const float f = 1.0f / (xv * xv);
  const float dg = r + __logf(xv) - 0.5f / xv - f * (1.0f / 12.0f - f * (1.0f / 120.0f - __fdiv_rn(f, 252.0f)));
  const float z = ::tgammaf(x.v);
  const float p = z * dg;
  DF32<K> out; out.v = z;
  #pragma unroll
  for (int m = 0; m < K; ++m) out.d[m] = p * x.d[m];
  return out;
}
template<int K> __device__ __forceinline__ DF32<K> hypot(const DF32<K>& x, const DF32<K>& y) {
  const float h = ::hypotf(x.v, y.v);
  const float inv = h > 0.0f ? __frcp_rn(h) : 0.0f;
  const float px = x.v * inv, py = y.v * inv;
  DF32<K> r; r.v = h;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = px * x.d[m] + py * y.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> atan2(const DF32<K>& y, const DF32<K>& x) {
  const float den = x.v * x.v + y.v * y.v;
  const float inv = den > 0.0f ? __frcp_rn(den) : 0.0f;
  const float py = x.v * inv, px = -y.v * inv;
  DF32<K> r; r.v = ::atan2f(y.v, x.v);
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = py * y.d[m] + px * x.d[m];
  return r;
}

} // namespace DUAL_NAMESPACE
"""


def _dual_support(namespace: str, differential: str) -> str:
    return _DUAL_CUH.replace("DUAL_NAMESPACE", namespace).replace("DIFFERENTIAL", differential)


_SUPPORT_CUH = r"""

// -------------------------------------------------------------------------
// PACKED 1-WORD uint32 MiniTapeCtx (op:3 | a:14 | b:14 -> ZERO b_buf!)
// 32-bit offsets, tiny shared memory, minimal HBM bandwidth!
// Supports up to 16,383 active nodes per SL substep (actual max ~3,000!).
// -------------------------------------------------------------------------
enum : unsigned {
  ARF_OP_NEG      = 0u,
  ARF_OP_ADD      = 1u,
  ARF_OP_SUB      = 2u,
  ARF_OP_UNARY    = 3u,
  ARF_OP_BIN_PA1  = 4u,
  ARF_OP_BIN_PAM1 = 5u,
  ARF_OP_BIN      = 6u,
};

struct MiniTapeCtx {
  unsigned* tag;
  float*    p_buf;
  double*   av;
  int slab_ops, slab_p, slab_av;
  int nin, n, np, ovf;

  __device__ __forceinline__ void bind(
      unsigned* tg, float* pb, double* avb,
      int s_ops, int s_p, int s_av, int tid) {
    const unsigned warp = (unsigned)(tid >> 5);
    const unsigned lane = (unsigned)(tid & 31);
    tag   = tg  + ((long long)warp * (long long)s_ops * 32LL + lane);
    p_buf = pb  + ((long long)warp * (long long)s_p   * 32LL + lane);
    av    = avb + ((long long)warp * (long long)s_av  * 32LL + lane);
    slab_ops = s_ops; slab_p = s_p; slab_av = s_av;
    ovf = 0;
  }

  __device__ __forceinline__ void reset(int n_in) {
    nin = n_in;
    n = n_in + 1;
    np = 0;
  }

  __device__ __forceinline__ void put_tag(int k, unsigned v) { tag[(unsigned)k << 5] = v; }
  __device__ __forceinline__ unsigned get_tag(int k) const   { return tag[(unsigned)k << 5]; }
  __device__ __forceinline__ void put_p(int ip, float v)     { p_buf[(unsigned)ip << 5] = v; }
  __device__ __forceinline__ float get_p(int ip) const       { return p_buf[(unsigned)ip << 5]; }
  __device__ __forceinline__ double& av_at(unsigned idx)      { return av[idx << 5]; }

  __device__ __forceinline__ int push1(int a, float pa) {
    if (!a || pa == 0.0f) return 0;
    if (pa == 1.0f) return a;
    const int id = n++;
    const int k = id - nin - 1;
    if (pa == -1.0f) {
      if (k < slab_ops && id < slab_av && id < 16384) put_tag(k, (ARF_OP_NEG << 29) | (unsigned)a);
      else ovf = 1;
      return id;
    }
    const int ip = np++;
    if (k < slab_ops && ip < slab_p && id < slab_av && id < 16384) {
      put_tag(k, (ARF_OP_UNARY << 29) | (unsigned)a);
      put_p(ip, pa);
    } else ovf = 1;
    return id;
  }

  __device__ __forceinline__ int push2(int a, float pa, int b, float pb) {
    const bool ha = (a != 0) && (pa != 0.0f);
    const bool hb = (b != 0) && (pb != 0.0f);
    if (!ha) return hb ? push1(b, pb) : 0;
    if (!hb) return push1(a, pa);
    if (a == b) return push1(a, pa + pb);
    const int id = n++;
    const int k = id - nin - 1;
    if (id >= 16384 || k >= slab_ops || id >= slab_av) { ovf = 1; return id; }
    if (pa == 1.0f && pb == 1.0f) {
      put_tag(k, (ARF_OP_ADD << 29) | ((unsigned)b << 14) | (unsigned)a);
      return id;
    }
    if (pa == 1.0f && pb == -1.0f) {
      put_tag(k, (ARF_OP_SUB << 29) | ((unsigned)b << 14) | (unsigned)a);
      return id;
    }
    if (pa == -1.0f && pb == 1.0f) {
      put_tag(k, (ARF_OP_SUB << 29) | ((unsigned)a << 14) | (unsigned)b);
      return id;
    }
    if (pa == 1.0f || pb == 1.0f) {
      const int ip = np++;
      if (ip < slab_p) {
        if (pa == 1.0f) { put_tag(k, (ARF_OP_BIN_PA1 << 29) | ((unsigned)b << 14) | (unsigned)a); put_p(ip, pb); }
        else            { put_tag(k, (ARF_OP_BIN_PA1 << 29) | ((unsigned)a << 14) | (unsigned)b); put_p(ip, pa); }
      } else ovf = 1;
      return id;
    }
    if (pa == -1.0f || pb == -1.0f) {
      const int ip = np++;
      if (ip < slab_p) {
        if (pa == -1.0f) { put_tag(k, (ARF_OP_BIN_PAM1 << 29) | ((unsigned)b << 14) | (unsigned)a); put_p(ip, pb); }
        else             { put_tag(k, (ARF_OP_BIN_PAM1 << 29) | ((unsigned)a << 14) | (unsigned)b); put_p(ip, pa); }
      } else ovf = 1;
      return id;
    }
    const int ip = np;
    np = ip + 2;
    if (ip + 1 < slab_p) {
      put_tag(k, (ARF_OP_BIN << 29) | ((unsigned)b << 14) | (unsigned)a);
      put_p(ip, pa);
      put_p(ip + 1, pb);
    } else ovf = 1;
    return id;
  }

  __device__ __forceinline__ void zero_av() {
    for (int i = 0; i < n; ++i) av_at((unsigned)i) = 0.0f;
  }

  __device__ __forceinline__ void sweep_reverse() {
    const int n_ops = n - (nin + 1);
    int ip = np;
    for (int k = n_ops - 1; k >= 0; --k) {
      const unsigned tg = get_tag(k);
      const unsigned op = tg >> 29;
      const double g = av_at((unsigned)(nin + 1 + k));
      if (g == 0.0f) {
        if (op == ARF_OP_UNARY || op == ARF_OP_BIN_PA1 || op == ARF_OP_BIN_PAM1) ip -= 1;
        else if (op == ARF_OP_BIN) ip -= 2;
        continue;
      }
      const unsigned a = tg & 0x3FFFu;
      const unsigned b = (tg >> 14) & 0x3FFFu;
      if (op == ARF_OP_UNARY) {
        av_at(a) += get_p(--ip) * g;
      } else if (op == ARF_OP_BIN) {
        const float pb = get_p(--ip);
        const float pa = get_p(--ip);
        av_at(a) += pa * g;
        av_at(b) += pb * g;
      } else if (op == ARF_OP_ADD) {
        av_at(a) += g;
        av_at(b) += g;
      } else if (op == ARF_OP_SUB) {
        av_at(a) += g;
        av_at(b) -= g;
      } else if (op == ARF_OP_BIN_PA1) {
        av_at(a) += g;
        av_at(b) += get_p(--ip) * g;
      } else if (op == ARF_OP_BIN_PAM1) {
        av_at(a) -= g;
        av_at(b) += get_p(--ip) * g;
      } else {
        av_at(a) -= g;
      }
    }
  }
};

#ifndef SEDI_BLOCK
#define SEDI_BLOCK 64
#endif
__shared__ MiniTapeCtx g_mt[SEDI_BLOCK];

// A substep updates the mixing ratio using the difference between the
// remapped concentration and the incoming concentration. Keep this cut
// at the remapped concentration when composing adjacent substep Jacobians.
struct SLRemapped {
  int levels;
  float value[TEMPO_NZP];
};

namespace ads_rt {

struct ARf {
  float v;
  int i;
  ARf() = default;
  __device__ __forceinline__ ARf(float x) : v(x), i(0) {}
  __device__ __forceinline__ ARf(int x) : v((float)x), i(0) {}
  __device__ __forceinline__ explicit operator int() const { return (int)v; }
  __device__ __forceinline__ explicit operator bool() const { return v != 0.0f; }
};

__device__ __forceinline__ ARf ar_mk(float v, int i) { ARf z; z.v = v; z.i = i; return z; }
__device__ __forceinline__ MiniTapeCtx& mt() { return g_mt[threadIdx.x]; }

__device__ __forceinline__ ARf operator+(const ARf& a, const ARf& b) { return ar_mk(a.v + b.v, mt().push2(a.i, 1.0f, b.i, 1.0f)); }
__device__ __forceinline__ ARf operator+(const ARf& a, float b)      { return ar_mk(a.v + b, a.i); }
__device__ __forceinline__ ARf operator+(float a, const ARf& b)      { return ar_mk(a + b.v, b.i); }
__device__ __forceinline__ ARf operator+(const ARf& a, int b)        { return ar_mk(a.v + (float)b, a.i); }
__device__ __forceinline__ ARf operator+(int a, const ARf& b)        { return ar_mk((float)a + b.v, b.i); }

__device__ __forceinline__ ARf operator-(const ARf& a, const ARf& b) { return ar_mk(a.v - b.v, mt().push2(a.i, 1.0f, b.i, -1.0f)); }
__device__ __forceinline__ ARf operator-(const ARf& a, float b)      { return ar_mk(a.v - b, a.i); }
__device__ __forceinline__ ARf operator-(float a, const ARf& b)      { return ar_mk(a - b.v, mt().push1(b.i, -1.0f)); }
__device__ __forceinline__ ARf operator-(const ARf& a, int b)        { return ar_mk(a.v - (float)b, a.i); }
__device__ __forceinline__ ARf operator-(int a, const ARf& b)        { return ar_mk((float)a - b.v, mt().push1(b.i, -1.0f)); }
__device__ __forceinline__ ARf operator-(const ARf& a)               { return ar_mk(-a.v, mt().push1(a.i, -1.0f)); }
__device__ __forceinline__ ARf operator+(const ARf& a)               { return a; }

__device__ __forceinline__ ARf operator*(const ARf& a, const ARf& b) { return ar_mk(a.v * b.v, mt().push2(a.i, b.v, b.i, a.v)); }
__device__ __forceinline__ ARf operator*(const ARf& a, float b)      { return ar_mk(a.v * b, mt().push1(a.i, b)); }
__device__ __forceinline__ ARf operator*(float a, const ARf& b)      { return ar_mk(a * b.v, mt().push1(b.i, a)); }
__device__ __forceinline__ ARf operator*(const ARf& a, int b)        { return a * (float)b; }
__device__ __forceinline__ ARf operator*(int a, const ARf& b)        { return (float)a * b; }

__device__ __forceinline__ ARf operator/(const ARf& a, const ARf& b) {
  const float inv = __frcp_rn(b.v);
  const float q = a.v / b.v;
  return ar_mk(q, mt().push2(a.i, inv, b.i, -q * inv));
}
__device__ __forceinline__ ARf operator/(const ARf& a, float b) {
  const float inv = __frcp_rn(b);
  return ar_mk(a.v / b, mt().push1(a.i, inv));
}
__device__ __forceinline__ ARf operator/(float a, const ARf& b) {
  const float inv = __frcp_rn(b.v);
  const float q = (a == 1.0f) ? inv : (a / b.v);
  return ar_mk(q, mt().push1(b.i, -q * inv));
}
__device__ __forceinline__ ARf operator/(const ARf& a, int b) { return a / (float)b; }
__device__ __forceinline__ ARf operator/(int a, const ARf& b) { return (float)a / b; }

__device__ __forceinline__ ARf& operator+=(ARf& a, const ARf& b) { a = a + b; return a; }
__device__ __forceinline__ ARf& operator-=(ARf& a, const ARf& b) { a = a - b; return a; }
__device__ __forceinline__ ARf& operator*=(ARf& a, const ARf& b) { a = a * b; return a; }
__device__ __forceinline__ ARf& operator/=(ARf& a, const ARf& b) { a = a / b; return a; }
__device__ __forceinline__ ARf& operator+=(ARf& a, float b) { a = a + b; return a; }
__device__ __forceinline__ ARf& operator-=(ARf& a, float b) { a = a - b; return a; }
__device__ __forceinline__ ARf& operator*=(ARf& a, float b) { a = a * b; return a; }
__device__ __forceinline__ ARf& operator/=(ARf& a, float b) { a = a / b; return a; }

#define ARF_CMP(OP) \
__device__ __forceinline__ bool operator OP(const ARf& a, const ARf& b) { return a.v OP b.v; } \
__device__ __forceinline__ bool operator OP(const ARf& a, float b) { return a.v OP b; } \
__device__ __forceinline__ bool operator OP(float a, const ARf& b) { return a OP b.v; } \
__device__ __forceinline__ bool operator OP(const ARf& a, int b) { return a.v OP (float)b; } \
__device__ __forceinline__ bool operator OP(int a, const ARf& b) { return (float)a OP b.v; }
ARF_CMP(<) ARF_CMP(>) ARF_CMP(<=) ARF_CMP(>=) ARF_CMP(==) ARF_CMP(!=)
#undef ARF_CMP

__device__ __forceinline__ ARf tempo_exp(const ARf& x) {
  const float z = __expf(x.v);
  return ar_mk(z, x.i ? mt().push1(x.i, z) : 0);
}
__device__ __forceinline__ ARf tempo_log(const ARf& x) {
  const float z = __logf(x.v);
  return ar_mk(z, x.i ? mt().push1(x.i, __frcp_rn(x.v)) : 0);
}
__device__ __forceinline__ ARf tempo_log10(const ARf& x) {
  const float z = __log10f(x.v);
  return ar_mk(z, x.i ? mt().push1(x.i, 0.43429448190325182765f * __frcp_rn(x.v)) : 0);
}
__device__ __forceinline__ ARf tempo_pow(const ARf& x, const ARf& y) {
  const float z = ::tempo_pow(x.v, y.v);
  if (!x.i && !y.i) return ar_mk(z, 0);
  const float px = x.i ? ((y.v == 0.0f) ? 0.0f : (x.v != 0.0f ? (z != 0.0f ? y.v * (z / x.v) : y.v * ::tempo_pow(x.v, y.v - 1.0f)) : (y.v == 1.0f ? 1.0f : 0.0f))) : 0.0f;
  const float py = y.i ? ((x.v > 0.0f) ? z * __logf(x.v) : 0.0f) : 0.0f;
  return ar_mk(z, mt().push2(x.i, px, y.i, py));
}
__device__ __forceinline__ ARf tempo_pow(const ARf& x, float y) {
  const float z = ::tempo_pow(x.v, y);
  if (!x.i) return ar_mk(z, 0);
  const float px = (y == 0.0f) ? 0.0f : (x.v != 0.0f ? (z != 0.0f ? y * (z / x.v) : y * ::tempo_pow(x.v, y - 1.0f)) : (y == 1.0f ? 1.0f : 0.0f));
  return ar_mk(z, mt().push1(x.i, px));
}
__device__ __forceinline__ ARf tempo_pow(float x, const ARf& y) {
  const float z = ::tempo_pow(x, y.v);
  if (!y.i) return ar_mk(z, 0);
  const float py = (x > 0.0f) ? z * __logf(x) : 0.0f;
  return ar_mk(z, mt().push1(y.i, py));
}
__device__ __forceinline__ ARf sqrt(const ARf& x) {
  const float z = ::sqrtf(x.v);
  return ar_mk(z, x.i ? mt().push1(x.i, x.v > 0.0f ? (0.5f * __frcp_rn(z)) : 0.0f) : 0);
}
__device__ __forceinline__ ARf fabs(const ARf& x) {
  return ar_mk(::fabsf(x.v), x.i ? mt().push1(x.i, ::signbit(x.v) ? -1.0f : 1.0f) : 0);
}
__device__ __forceinline__ ARf trunc(const ARf& x) { return ar_mk(::truncf(x.v), 0); }
__device__ __forceinline__ ARf copysign(const ARf& a, const ARf& b) {
  const float s = (::signbit(a.v) != ::signbit(b.v)) ? -1.0f : 1.0f;
  return ar_mk(::copysignf(a.v, b.v), a.i ? mt().push1(a.i, s) : 0);
}
__device__ __forceinline__ ARf cos(const ARf& x) { return ar_mk(::cosf(x.v), x.i ? mt().push1(x.i, -::sinf(x.v)) : 0); }
__device__ __forceinline__ ARf sin(const ARf& x) { return ar_mk(::sinf(x.v), x.i ? mt().push1(x.i, ::cosf(x.v)) : 0); }
__device__ __forceinline__ ARf tgamma(const ARf& x) {
  const float z = ::tgammaf(x.v);
  if (!x.i) return ar_mk(z, 0);
  float xv = x.v, r = 0.0f;
  while (xv < 6.0f && xv > 0.0f) { r -= 1.0f / xv; xv += 1.0f; }
  const float f = 1.0f / (xv * xv);
  const float dg = r + __logf(xv) - 0.5f / xv - f * (1.0f / 12.0f - f * (1.0f / 120.0f - __fdiv_rn(f, 252.0f)));
  return ar_mk(z, mt().push1(x.i, z * dg));
}
__device__ __forceinline__ ARf hypot(const ARf& x, const ARf& y) {
  const float h = ::hypotf(x.v, y.v);
  const float inv = h > 0.0f ? __frcp_rn(h) : 0.0f;
  return ar_mk(h, mt().push2(x.i, x.v * inv, y.i, y.v * inv));
}
__device__ __forceinline__ ARf atan2(const ARf& y, const ARf& x) {
  const float den = x.v * x.v + y.v * y.v;
  const float inv = den > 0.0f ? __frcp_rn(den) : 0.0f;
  return ar_mk(::atan2f(y.v, x.v), mt().push2(y.i, x.v * inv, x.i, -y.v * inv));
}

} // namespace ads_rt
"""

# ---------------------------------------------------------------------------
# Non-cancelling stage drivers + Split Stage A AD + Inlined Zero-Tape Eulerian +
# Packed 1-word ARf + substeps==1 zero-sl_ck fast path!
# ---------------------------------------------------------------------------
_DRIVERS_CUH = r"""
enum : int {
  YA_TEMP = 0, YA_QV = 1, YA_RHO = 2, YA_RHOF = 3, YA_OCP = 4, YA_LVAP = 5,
  YA_QC_A = 6, YA_NCTEN = 7, YA_QR_A = 8, YA_NR_AQ = 9,
  YA_QI_A = 10, YA_NI_AQ = 11, YA_QS_A = 12, YA_QG_A = 13,
  YA_RC = 14, YA_ILAMC = 15,
  YA_RR = 16, YA_NR = 17, YA_ILAMR = 18,
  YA_RI = 19, YA_NI = 20, YA_ILAMI = 21,
  YA_RS = 22, YA_SMOB = 23, YA_SMOC = 24, YA_VTBOOST = 25,
  YA_RG = 26, YA_ILAMG = 27,
  YA_NVAR = 28
};

enum : int {
  YB_QC_B = 0, YB_NCTEN_B = 1,
  YB_QI_B = 2, YB_NI_B = 3,
  YB_QR_B = 4, YB_NR_B = 5,
  YB_QS_B = 6, YB_QG_B = 7,
  YB_RR_B = 8, YB_VTRR_B = 9,
  YB_NVAR = 10
};

enum : int {
  SFC_RAIN = 0, SFC_ICE = 1, SFC_SNOW = 2, SFC_GRAUPEL = 3, SFC_CLOUD = 4,
  SFC_NRAW = 5
};

enum : unsigned short {
  FL_LQC0 = 1u << 0, FL_LQR0 = 1u << 1, FL_LQI0 = 1u << 2, FL_LQS0 = 1u << 3, FL_LQG0 = 1u << 4,
  FL_LQCA = 1u << 5, FL_LQRA = 1u << 6, FL_LQIA = 1u << 7, FL_LQSA = 1u << 8, FL_LQGA = 1u << 9,
  FL_SMLPOS = 1u << 10
};

extern "C" __global__ void tempo_f32_check_micro(
    const float* __restrict__ blob, int nz, int ncol,
    const float* __restrict__ x_in,
    unsigned char* __restrict__ did_micro_out) {
  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  const long long stride = (long long)nz * ncol;
  const float* t_in  = x_in + 0 * stride;
  const float* p_in  = x_in + 1 * stride;
  const float* qv_in = x_in + 4 * stride;
  const float* qc_in = x_in + 5 * stride;
  const float* qr_in = x_in + 6 * stride;
  const float* qi_in = x_in + 7 * stride;
  const float* qs_in = x_in + 8 * stride;
  const float* qg_in = x_in + 9 * stride;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const float r1 = PS(r1), t0 = PS(t0), eps = PS(eps), min_qv = PS(min_qv);
  unsigned char active = 0;
  for (int k = 0; k < nz; ++k) {
    const long long idx = (long long)k * ncol + c;
    if (qc_in[idx] > r1 || qr_in[idx] > r1 || qi_in[idx] > r1 || qs_in[idx] > r1 || qg_in[idx] > r1) {
      active = 1; break;
    }
    const float temp = t_in[idx], pres = p_in[idx], qv = fmaxf(min_qv, qv_in[idx]);
    const float qvsi = (temp - t0 <= 0.0f) ? adp_f::calc_rsif(pres, temp) : adp_f::calc_rslf(pres, temp);
    float ssati = qv / qvsi - 1.0f;
    if (fabsf(ssati) < eps) ssati = 0.0f;
    if (ssati > 0.0f) { active = 1; break; }
  }
  did_micro_out[c] = active;
}

// =========================================================================
// STAGE A: Pointwise Microphysics (generated from tempo_column.cuh 1153..1426)
// =========================================================================
#define _TEMPO_Z1_ITEM(name) T.name[1] = _RT_Z(0.0f);
#define _TEMPO_ZERO_TEND_1(T) TEMPO_TEND_FIELDS(_TEMPO_Z1_ITEM)
#define _VAL_FLOAT(x) (x)
#define _VAL_DF(x) ((x).v)

template<class Dual>
__device__ __forceinline__ Dual next_sl_update(
    const TempoCtx& C, float value, bool remapped, Dual q, Dual xr_old, Dual rho) {
  if (!remapped) return q;
  const Dual xr_new(value);
  const auto orho = 1.0f / rho;
  const auto tendency = SL_TENDENCY_EXPR;
  return SL_UPDATE_EXPR;
}

template<int K>
__device__ __forceinline__ adp_rt::DF32<K> next_sl_update(
    const TempoCtx& C, int k, const SLRemapped* next,
    adp_rt::DF32<K> q, adp_rt::DF32<K> xr_old, adp_rt::DF32<K> rho) {
  if (!next || k > next->levels) return q;
  return next_sl_update(C, next->value[k], true, q, xr_old, rho);
}

// At the first remap the mixing ratio and the incoming concentration both
// come from the final pointwise species check. Pass their combined derivative
// to that remap before two large, opposing terms get rounded separately.
__device__ __forceinline__ float sl_carry_coordinate(const TempoCtx&, float q, float, float) { return q; }
template<class Dual>
__device__ __forceinline__ Dual sl_carry_coordinate(const TempoCtx& C, Dual q, Dual old_xr, Dual rho) {
  auto carry = next_sl_update(C, 0.0f, true, q, old_xr, rho);
  carry.v = q.v;
  return carry;
}


// Store only the concentration change at fixed density in the coupled
// differential. The remap reconstructs its full direction before transport.
__device__ __forceinline__ float rain_fixed_density(float value, float) { return value; }
template<class D>
__device__ __forceinline__ D rain_fixed_density(D concentration, D density) {
  D residual = concentration - density * (concentration.v / density.v);
  residual.v = concentration.v;
  return residual;
}
template<class D>
__device__ __forceinline__ D rain_concentration(D residual, D density) {
  return residual + (density - density.v) * (residual.v / density.v);
}

#define _VAL_FLOAT_CARRY_PARAM
#define _VAL_DF_CARRY_PARAM , bool carry_rain = false
#define _VAL_FLOAT_HAS_CARRY false
#define _VAL_DF_HAS_CARRY carry_rain

#define DEFINE_STAGE_A_CELL(FN_NAME, NS, RT, VAL_OF) \
__device__ __noinline__ void FN_NAME( \
    const TempoParams& P, const TempoCtx& C, \
    const RT& t_in, const RT& p_in, const RT& qv_in, const RT& qc_in, \
    const RT& qr_in, const RT& qi_in, const RT& qs_in, const RT& qg_in, \
    const RT& ni_in, const RT& nr_in, \
    RT* ya_out, unsigned short* flags_out VAL_OF##_CARRY_PARAM) { \
  const int nz = 1; \
  using _RT_Z = RT; \
  const RT t0 = RT(PS(t0)); \
  RT t1d[2], p1d[2], w1d[2], qv1d[2], qc1d[2], qi1d[2], qr1d[2], qs1d[2], qg1d[2], ni1d[2], nr1d[2]; \
  t1d[1] = t_in; p1d[1] = p_in; w1d[1] = RT(0.0f); \
  qv1d[1] = qv_in; qc1d[1] = qc_in; qi1d[1] = qi_in; qr1d[1] = qr_in; \
  qs1d[1] = qs_in; qg1d[1] = qg_in; ni1d[1] = ni_in; nr1d[1] = nr_in; \
  NS::TempoWork W; \
  NS::TempoTend& T = W.T; \
  _TEMPO_ZERO_TEND_1(T); \
  W.tten[1] = RT(0.0f); W.qvten[1] = RT(0.0f); W.qcten[1] = RT(0.0f); W.qiten[1] = RT(0.0f); W.qrten[1] = RT(0.0f); \
  W.qsten[1] = RT(0.0f); W.qgten[1] = RT(0.0f); W.qhten[1] = RT(0.0f); W.ngten[1] = RT(0.0f); W.qbten[1] = RT(0.0f); \
  W.niten[1] = RT(0.0f); W.nrten[1] = RT(0.0f); W.ncten[1] = RT(0.0f); W.nwfaten[1] = RT(0.0f); W.nifaten[1] = RT(0.0f); \
  W.smo0[1] = RT(0.0f); W.smo1[1] = RT(0.0f); W.smo2[1] = RT(0.0f); W.smob[1] = RT(0.0f); W.smoc[1] = RT(0.0f); \
  W.smoe[1] = RT(0.0f); W.smof[1] = RT(0.0f); W.smog[1] = RT(0.0f); W.smoz[1] = RT(0.0f); W.ns[1] = RT(0.0f); \
  W.vtboost[1] = RT(1.0f); \
  W.nwfa[1] = RT(PS(nwfa_default)); W.nifa[1] = RT(PS(nifa_default)); \
  W.temp[1] = t1d[1]; \
  W.qv[1] = NS::tmax(RT(PS(min_qv)), qv1d[1]); \
  W.pres[1] = p1d[1]; \
  W.rho[1] = RT(PS(roverrv)) * W.pres[1] / (RT(PS(rdry)) * W.temp[1] * (W.qv[1] + RT(PS(roverrv)))); \
  NS::rain_check_and_update(P, C, nz, W.rho, W.l_qr, qr1d, nr1d, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r); \
  NS::ice_check_and_update(P, C, nz, W.rho, W.l_qi, qi1d, ni1d, W.ri, W.ni, W.qiten, W.niten, W.ilami); \
  NS::snow_check_and_update(P, C, nz, W.rho, W.l_qs, qs1d, W.rs, W.qsten); \
  if (W.l_qs[1]) { \
    RT tc0 = NS::tmin(RT(-0.1f), W.temp[1] - t0); \
    NS::snow_moments(P, W.rs[1], tc0, &W.smob[1], &W.smoc[1], &W.ns[1], &W.smo0[1], &W.smo1[1], \
                     &W.smo2[1], &W.smoe[1], &W.smof[1], &W.smog[1], nullptr); \
  } \
  W.nc[1] = RT(PS(nt_c_l)); W.ncsave[1] = W.nc[1]; \
  const RT* ncsave = W.ncsave; \
  NS::cloud_check_and_update(P, C, nz, W.rho, W.l_qc, qc1d, nullptr, ncsave, W.rc, W.nc, W.qcten, \
                             W.ncten, W.ilamc, W.mvd_c); \
  NS::graupel_check_and_update(P, C, nz, W.rho, W.l_qg, qg1d, nullptr, nullptr, W.rg, W.ng, W.rb, W.idx_bg, \
                               W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g); \
  unsigned short fl = 0; \
  if (W.l_qc[1]) fl |= FL_LQC0; if (W.l_qr[1]) fl |= FL_LQR0; if (W.l_qi[1]) fl |= FL_LQI0; \
  if (W.l_qs[1]) fl |= FL_LQS0; if (W.l_qg[1]) fl |= FL_LQG0; \
  bool supersaturated = false; \
  NS::thermo_vars(P, C, nz, W.qv, W.temp, W.pres, W.rho, W.rhof, W.rhof2, W.qvs, W.delqvs, W.qvsi, \
                  W.satw, W.sati, W.ssatw, W.ssati, W.diffu, W.visco, W.vsc2, W.ocp, W.lvap, \
                  W.tcond, W.lvt2, &supersaturated); \
  W.qh1d[1] = RT(0.0f); W.hail_fraction[1] = RT(0.0f); W.l_qh[1] = false; \
  W.rh[1] = RT(PS(r1)); W.nh[1] = RT(PS(r2)); W.ilamh[1] = RT(0.0f); \
  W.qcten[1] = RT(0.0f); W.qiten[1] = RT(0.0f); W.qrten[1] = RT(0.0f); W.qsten[1] = RT(0.0f); W.qgten[1] = RT(0.0f); \
  W.qhten[1] = RT(0.0f); W.ngten[1] = RT(0.0f); W.qbten[1] = RT(0.0f); W.niten[1] = RT(0.0f); W.nrten[1] = RT(0.0f); \
  W.ncten[1] = RT(0.0f); \
  if (!C.turn_off_micro_flag) { \
    if (W.l_qc[1] || W.l_qr[1]) { \
      NS::warm_rain(P, C, nz, W.rhof, W.l_qc, W.rc, W.nc, W.ilamc, W.mvd_c, W.l_qr, W.rr, W.nr, W.mvd_r, T); \
    } \
    if (W.l_qr[1] && (W.l_qs[1] || W.l_qg[1])) { \
      NS::rain_snow_rain_graupel(P, C, nz, W.temp, W.l_qr, W.rr, W.nr, W.ilamr, W.l_qs, W.rs, W.l_qg, \
                                 W.rg, W.ng, W.ilamg, W.idx_bg, W.l_qh, W.rh, W.ilamh, T); \
    } \
    NS::ice_nucleation(P, C, nz, W.temp, W.rho, w1d, W.qv, W.qvsi, W.ssati, W.ssatw, nullptr, nullptr, \
                       W.nwfa, W.nifa, W.ni, W.ns, W.rc, W.nc, W.rr, W.nr, W.ilamr, T); \
    if (W.l_qi[1] || W.l_qs[1] || W.l_qg[1] || W.l_qr[1]) { \
      NS::ice_processes(P, C, nz, W.rhof, W.rhof2, W.rho, w1d, W.temp, W.qv, W.qvsi, W.tcond, W.diffu, \
                        W.vsc2, W.ssati, W.l_qi, W.ri, W.ni, W.ilami, W.l_qs, W.rs, W.smoe, W.smof, \
                        W.smo1, W.rr, W.nr, W.ilamr, W.mvd_r, W.l_qg, W.rg, W.ng, W.ilamg, W.idx_bg, \
                        W.l_qh, W.rh, W.nh, W.ilamh, T); \
    } \
    if (W.l_qc[1] && (W.l_qs[1] || W.l_qg[1])) { \
      NS::riming(P, C, nz, W.temp, W.rhof, W.visco, W.l_qc, W.rc, W.nc, W.ilamc, W.mvd_c, W.l_qs, W.rs, \
                 W.smo0, W.smob, W.smoc, W.smoe, W.vtboost, W.l_qg, W.rg, W.ng, W.ilamg, W.idx_bg, \
                 W.l_qh, W.rh, W.nh, W.ilamh, T); \
    } \
    if (W.l_qs[1] || W.l_qg[1]) { \
      NS::melting(P, C, nz, W.rhof2, W.rho, W.temp, W.qvsi, W.tcond, W.diffu, W.vsc2, W.ssati, W.delqvs, \
                  W.l_qs, W.rs, W.smof, W.smo0, W.smo1, W.l_qg, W.rg, W.ng, W.ilamg, W.idx_bg, \
                  W.l_qh, W.rh, W.nh, W.ilamh, W.hail_fraction, false, T); \
    } \
  } \
  NS::check_over_depletion(P, C, nz, W.rho, W.temp, W.qvsi, W.qv, W.l_qc, W.rc, W.l_qi, W.ri, W.l_qr, \
                           W.rr, W.l_qs, W.rs, W.l_qg, W.rg, W.l_qh, W.rh, T); \
  if (VAL_OF(T.prr_sml[1]) > 0.0f) fl |= FL_SMLPOS; \
  NS::sum_tendencies(P, C, nz, W.rho, W.temp, W.idx_bg, W.lvap, W.ocp, T, W.tten, W.qvten, W.qcten, \
                     W.ncten, W.qiten, W.niten, W.qsten, W.qrten, W.nrten, W.qgten, W.ngten, W.qbten, W.qhten); \
  if (C.rain_snow_closed_flag) NS::collected_cloud_fusion_heat(P, nz, W.rho, W.temp, W.lvap, W.ocp, T, W.tten); \
  W.temp[1] = t1d[1] + W.tten[1] * C.global_dt; \
  W.qv[1] = NS::tmax(RT(PS(min_qv)), qv1d[1] + W.qvten[1] * C.global_dt); \
  W.rho[1] = RT(PS(roverrv)) * W.pres[1] / (RT(PS(rdry)) * W.temp[1] * (W.qv[1] + RT(PS(roverrv)))); \
  RT qc_post, qr_post, nr_post, qi_post, ni_post, qs_post, qg_post; \
  W.xrx[1] = qc1d[1]; \
  NS::cloud_check_and_update(P, C, nz, W.rho, W.l_qc, W.xrx, nullptr, ncsave, W.rc, W.nc, W.qcten, \
                             W.ncten, W.ilamc, W.mvd_c); \
  qc_post = W.xrx[1]; \
  W.xrx[1] = qr1d[1]; W.xnx[1] = nr1d[1]; \
  NS::rain_check_and_update(P, C, nz, W.rho, W.l_qr, W.xrx, W.xnx, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r); \
  qr_post = W.xrx[1]; nr_post = W.xnx[1]; \
  W.xrx[1] = qi1d[1]; W.xnx[1] = ni1d[1]; \
  NS::ice_check_and_update(P, C, nz, W.rho, W.l_qi, W.xrx, W.xnx, W.ri, W.ni, W.qiten, W.niten, W.ilami); \
  qi_post = W.xrx[1]; ni_post = W.xnx[1]; \
  W.xrx[1] = qs1d[1]; \
  NS::snow_check_and_update(P, C, nz, W.rho, W.l_qs, W.xrx, W.rs, W.qsten); \
  qs_post = W.xrx[1]; \
  W.smob[1] = RT(0.0f); W.smoc[1] = RT(0.0f); W.smo2[1] = RT(0.0f); \
  if (W.l_qs[1]) { \
    RT tc0 = NS::tmin(RT(-0.1f), W.temp[1] - t0); \
    NS::snow_moments(P, W.rs[1], tc0, &W.smob[1], &W.smoc[1], nullptr, nullptr, nullptr, \
                     &W.smo2[1], nullptr, nullptr, nullptr, nullptr); \
  } \
  W.xrx[1] = qg1d[1]; \
  NS::graupel_check_and_update(P, C, nz, W.rho, W.l_qg, W.xrx, nullptr, nullptr, W.rg, W.ng, W.rb, W.idx_bg, \
                               W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g); \
  qg_post = W.xrx[1]; \
  NS::thermo_vars(P, C, nz, W.qv, W.temp, W.pres, W.rho, W.rhof, W.rhof2, W.qvs, W.delqvs, W.qvsi, \
                  W.satw, W.sati, W.ssatw, W.ssati, W.diffu, W.visco, W.vsc2, W.ocp, W.lvap, \
                  W.tcond, W.lvt2, &supersaturated); \
  if (!C.turn_off_micro_flag && C.cloud_condensation_flag) { \
    NS::cloud_condensation(P, C, nz, W.rho, W.temp, w1d, W.ssatw, W.lvap, W.tcond, W.diffu, W.lvt2, \
                           nullptr, W.nwfa, ncsave, W.qv, W.qvs, W.l_qc, W.rc, W.nc, T); \
    W.qvten[1] = W.qvten[1] - T.prw_vcd[1]; \
    W.qcten[1] = W.qcten[1] + T.prw_vcd[1]; \
    W.ncten[1] = W.ncten[1] + T.pnc_wcd[1]; \
    W.tten[1]  = W.tten[1]  + W.lvap[1] * W.ocp[1] * T.prw_vcd[1]; \
    W.xrx[1] = qc1d[1]; \
    NS::cloud_check_and_update(P, C, nz, W.rho, W.l_qc, W.xrx, nullptr, ncsave, W.rc, W.nc, W.qcten, \
                               W.ncten, W.ilamc, W.mvd_c); \
    qc_post = W.xrx[1]; \
    W.qv[1] = NS::tmax(RT(PS(min_qv)), qv1d[1] + W.qvten[1] * C.global_dt); \
    W.temp[1] = t1d[1] + W.tten[1] * C.global_dt; \
    W.rho[1] = RT(PS(roverrv)) * W.pres[1] / (RT(PS(rdry)) * W.temp[1] * (W.qv[1] + RT(PS(roverrv)))); \
    NS::thermo_vars(P, C, nz, W.qv, W.temp, W.pres, W.rho, W.rhof, W.rhof2, W.qvs, W.delqvs, W.qvsi, \
                    W.satw, W.sati, W.ssatw, W.ssati, W.diffu, W.visco, W.vsc2, W.ocp, W.lvap, \
                    W.tcond, W.lvt2, &supersaturated); \
  } \
  if (!C.turn_off_micro_flag && W.l_qr[1]) { \
    NS::rain_evaporation(P, C, nz, W.rho, W.temp, W.ssatw, W.lvap, W.tcond, W.diffu, W.vsc2, W.rhof2, \
                         W.qv, W.qvs, W.l_qr, W.rr, W.nr, W.ilamr, T); \
    W.qrten[1] = W.qrten[1] - T.prv_rev[1]; \
    W.qvten[1] = W.qvten[1] + T.prv_rev[1]; \
    W.nrten[1] = W.nrten[1] - T.pnr_rev[1]; \
    W.tten[1]  = W.tten[1]  - W.lvap[1] * W.ocp[1] * T.prv_rev[1]; \
    W.xrx[1] = qr1d[1]; W.xnx[1] = nr1d[1]; \
    NS::rain_check_and_update(P, C, nz, W.rho, W.l_qr, W.xrx, W.xnx, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r); \
    qr_post = W.xrx[1]; nr_post = W.xnx[1]; \
    W.qv[1] = NS::tmax(RT(PS(min_qv)), qv1d[1] + W.qvten[1] * C.global_dt); \
    W.temp[1] = t1d[1] + W.tten[1] * C.global_dt; \
    W.rho[1] = RT(PS(roverrv)) * W.pres[1] / (RT(PS(rdry)) * W.temp[1] * (W.qv[1] + RT(PS(roverrv)))); \
    NS::thermo_vars(P, C, nz, W.qv, W.temp, W.pres, W.rho, W.rhof, W.rhof2, W.qvs, W.delqvs, W.qvsi, \
                    W.satw, W.sati, W.ssatw, W.ssati, W.diffu, W.visco, W.vsc2, W.ocp, W.lvap, \
                    W.tcond, W.lvt2, &supersaturated); \
  } \
  NS::fall_on_host_mass(P, C, nz, W, t1d, qv1d, qc1d, qi1d, qs1d, qg1d); \
  if (W.l_qc[1]) fl |= FL_LQCA; if (W.l_qr[1]) fl |= FL_LQRA; if (W.l_qi[1]) fl |= FL_LQIA; \
  if (W.l_qs[1]) fl |= FL_LQSA; if (W.l_qg[1]) fl |= FL_LQGA; \
  ya_out[YA_TEMP]    = W.temp[1];  ya_out[YA_QV]    = W.qv[1]; \
  ya_out[YA_RHO]     = W.rho[1];   ya_out[YA_RHOF]  = W.rhof[1]; \
  ya_out[YA_OCP]     = W.ocp[1];   ya_out[YA_LVAP]  = W.lvap[1]; \
  ya_out[YA_QC_A]    = qc_post;    ya_out[YA_NCTEN] = W.ncten[1]; \
  if (VAL_OF##_HAS_CARRY && C.semi_sedi_flag && W.l_qr[1]) { \
    qr_post = sl_carry_coordinate(C, qr_post, W.rr[1], W.rho[1]); \
    nr_post = sl_carry_coordinate(C, nr_post, W.nr[1], W.rho[1]); \
    W.rr[1] = rain_fixed_density(W.rr[1], W.rho[1]); \
    W.nr[1] = rain_fixed_density(W.nr[1], W.rho[1]); \
  } \
  ya_out[YA_QR_A]    = qr_post;    ya_out[YA_NR_AQ] = nr_post; \
  ya_out[YA_QI_A]    = qi_post;    ya_out[YA_NI_AQ] = ni_post; \
  if (VAL_OF##_HAS_CARRY && C.semi_sedi_flag && W.l_qg[1]) \
    qg_post = sl_carry_coordinate(C, qg_post, W.rg[1], W.rho[1]); \
  ya_out[YA_QS_A]    = qs_post;    ya_out[YA_QG_A]  = qg_post; \
  ya_out[YA_RC]      = W.rc[1];    ya_out[YA_ILAMC] = W.ilamc[1]; \
  ya_out[YA_RR]      = W.rr[1];    ya_out[YA_NR]    = W.nr[1];   ya_out[YA_ILAMR] = W.ilamr[1]; \
  ya_out[YA_RI]      = W.ri[1];    ya_out[YA_NI]    = W.ni[1];   ya_out[YA_ILAMI] = W.ilami[1]; \
  ya_out[YA_RS]      = W.rs[1];    ya_out[YA_SMOB]  = W.smob[1]; ya_out[YA_SMOC]  = W.smoc[1]; ya_out[YA_VTBOOST] = W.vtboost[1]; \
  ya_out[YA_RG]      = W.rg[1];    ya_out[YA_ILAMG] = W.ilamg[1]; \
  if (flags_out) *flags_out = fl; \
}

DEFINE_STAGE_A_CELL(tempo_stage_a_f32, adp_f, float, _VAL_FLOAT)
// A common compiled primal is needed even for one directional seed. Separate
// instantiations can contract different FP32 multiply-adds at a depletion gate.
using CellDual = stage_a_rt::DF32<5>;
DEFINE_STAGE_A_CELL(tempo_stage_a_dual, stage_a_ops, CellDual, _VAL_DF)

// The Eulerian fall speed uses the two snow moments only through their ratio.
// Compose that derivative before narrowing the stage interface to float32.
__device__ __forceinline__ void compose_snow_inputs(
    const TempoParams& P, const TempoCtx& C, CellDual* ya) {
  if (C.semi_sedi_flag < 2 && ya[YA_RS].v > PS(r1)) {
    ya[YA_SMOC] = ya[YA_SMOC] / ya[YA_SMOB];
    // The incoming mixing ratio and sedimentation loss share the initial mass.
    // Transport their residual across the stage boundary as one differential.
    ya[YA_QS_A] = ya[YA_QS_A] - ya[YA_RS] / ya[YA_RHO];
  }
}

extern "C" __global__ void tempo_f32_stage_a_fwd(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const float* __restrict__ x_in, const unsigned char* __restrict__ did_micro,
    float* __restrict__ ya_buf, unsigned short* __restrict__ flags_buf) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long ntot = (long long)nz * ncol;
  if (idx >= ntot) return;
  const int c = (int)(idx % ncol);
  if (!did_micro[c]) { flags_buf[idx] = 0; return; }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  float ya[YA_NVAR];
  unsigned short fl = 0;
  tempo_stage_a_f32(P, C,
      x_in[0 * ntot + idx], x_in[1 * ntot + idx], x_in[4 * ntot + idx], x_in[5 * ntot + idx],
      x_in[6 * ntot + idx], x_in[7 * ntot + idx], x_in[8 * ntot + idx], x_in[9 * ntot + idx],
      x_in[10 * ntot + idx], x_in[11 * ntot + idx], ya, &fl);
  for (int m = 0; m < YA_NVAR; ++m) ya_buf[(long long)m * ntot + idx] = ya[m];
  flags_buf[idx] = fl;
}

extern "C" __global__ void tempo_f32_stage_a_tl(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const float* __restrict__ x_in, const float* __restrict__ xdot_in,
    const unsigned char* __restrict__ did_micro,
    float* __restrict__ yadot_buf) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long ntot = (long long)nz * ncol;
  if (idx >= ntot) return;
  const int c = (int)(idx % ncol);
  if (!did_micro[c]) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  CellDual ya[YA_NVAR];
  tempo_stage_a_dual(P, C,
      stage_a_rt::df_tan<5>(x_in[0 * ntot + idx],  xdot_in[0 * ntot + idx]),
      stage_a_rt::df_tan<5>(x_in[1 * ntot + idx],  xdot_in[1 * ntot + idx]),
      stage_a_rt::df_tan<5>(x_in[4 * ntot + idx],  xdot_in[4 * ntot + idx]),
      stage_a_rt::df_tan<5>(x_in[5 * ntot + idx],  xdot_in[5 * ntot + idx]),
      stage_a_rt::df_tan<5>(x_in[6 * ntot + idx],  xdot_in[6 * ntot + idx]),
      stage_a_rt::df_tan<5>(x_in[7 * ntot + idx],  xdot_in[7 * ntot + idx]),
      stage_a_rt::df_tan<5>(x_in[8 * ntot + idx],  xdot_in[8 * ntot + idx]),
      stage_a_rt::df_tan<5>(x_in[9 * ntot + idx],  xdot_in[9 * ntot + idx]),
      stage_a_rt::df_tan<5>(x_in[10 * ntot + idx], xdot_in[10 * ntot + idx]),
      stage_a_rt::df_tan<5>(x_in[11 * ntot + idx], xdot_in[11 * ntot + idx]),
      ya, nullptr);
  if (carry_rain) compose_snow_inputs(P, C, ya);
  for (int m = 0; m < YA_NVAR; ++m) yadot_buf[(long long)m * ntot + idx] = ya[m].d[0];
  const bool rain = ya[YA_QR_A].v > PS(r1), graupel = ya[YA_QG_A].v > PS(r1);
  const bool cloud = ya[YA_QC_A].v > 0.0f || x_in[5 * ntot + idx] > 0.0f;
  const bool snow = C.semi_sedi_flag < 2 && ya[YA_RS].v > PS(r1);
  if (carry_rain && (snow || cloud || (C.semi_sedi_flag && (rain || graupel)))) {
    CellDual seeded[YA_NVAR];
    double snow_residual = 0.0, snow_concentration = 0.0, snow_ratio = 0.0;
    double cloud_mixing_ratio = 0.0;
    double mass = 0.0, number = 0.0;
    double rain_mass = 0.0, rain_number = 0.0;
    double graupel_mass = 0.0, graupel_concentration = 0.0, graupel_slope = 0.0;
    SL_PROJECT_CELL_ROWS
    if (snow) {
      yadot_buf[YA_QS_A * ntot + idx] = snow_residual;
      yadot_buf[YA_RS * ntot + idx] = snow_concentration;
      yadot_buf[YA_SMOC * ntot + idx] = snow_ratio;
    }
    if (cloud) yadot_buf[YA_QC_A * ntot + idx] = cloud_mixing_ratio;
    if (C.semi_sedi_flag && rain) {
      yadot_buf[YA_QR_A * ntot + idx] = mass;
      yadot_buf[YA_NR_AQ * ntot + idx] = number;
      yadot_buf[YA_RR * ntot + idx] = rain_mass;
      yadot_buf[YA_NR * ntot + idx] = rain_number;
    }
    if (C.semi_sedi_flag && graupel) {
      yadot_buf[YA_QG_A * ntot + idx] = graupel_mass;
      yadot_buf[YA_RG * ntot + idx] = graupel_concentration;
      yadot_buf[YA_ILAMG * ntot + idx] = graupel_slope;
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 2) tempo_f32_stage_a_ad_p0_df3(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ active_cells, int n_act,
    const float* __restrict__ x_in,
    const float* __restrict__ yabar_buf,
    float* __restrict__ xbar_out) {
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_act) return;
  const long long idx = (long long)active_cells[tid];
  const long long ntot = (long long)nz * ncol;
  float yb[YA_NVAR];
  bool any_yb = false;
  for (int m = 0; m < YA_NVAR; ++m) {
    float g = yabar_buf[(long long)m * ntot + idx];
    yb[m] = g;
    if (g != 0.0f) any_yb = true;
  }
  if (!any_yb) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  CellDual ya[YA_NVAR];
  tempo_stage_a_dual(P, C,
      stage_a_rt::df_seed<5>(x_in[0 * ntot + idx], 0),
      stage_a_rt::df_seed<5>(x_in[1 * ntot + idx], 1),
      stage_a_rt::df_seed<5>(x_in[4 * ntot + idx], 2),
      CellDual(x_in[5 * ntot + idx]), CellDual(x_in[6 * ntot + idx]), CellDual(x_in[7 * ntot + idx]),
      CellDual(x_in[8 * ntot + idx]), CellDual(x_in[9 * ntot + idx]), CellDual(x_in[10 * ntot + idx]),
      CellDual(x_in[11 * ntot + idx]), ya, nullptr, carry_rain);
  if (carry_rain) compose_snow_inputs(P, C, ya);
  // Opposing contributions from the pointwise outputs can exceed their sum.
  double g0 = 0.0, g1 = 0.0, g2 = 0.0;
  for (int m = 0; m < YA_NVAR; ++m) {
    const float w = yb[m];
    g0 += w * ya[m].d[0]; g1 += w * ya[m].d[1]; g2 += w * ya[m].d[2];
  }
  xbar_out[0 * ntot + idx] += g0;
  xbar_out[1 * ntot + idx] += g1;
  xbar_out[4 * ntot + idx] += g2;
}

extern "C" __global__ void __launch_bounds__(128, 2) tempo_f32_stage_a_ad_p0_df5(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ active_cells, int n_act,
    const float* __restrict__ x_in,
    const float* __restrict__ yabar_buf,
    float* __restrict__ xbar_out) {
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_act) return;
  const long long idx = (long long)active_cells[tid];
  const long long ntot = (long long)nz * ncol;
  float yb[YA_NVAR];
  bool any_yb = false;
  for (int m = 0; m < YA_NVAR; ++m) {
    float g = yabar_buf[(long long)m * ntot + idx];
    yb[m] = g;
    if (g != 0.0f) any_yb = true;
  }
  if (!any_yb) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  CellDual ya[YA_NVAR];
  tempo_stage_a_dual(P, C,
      stage_a_rt::df_seed<5>(x_in[0 * ntot + idx], 0),
      stage_a_rt::df_seed<5>(x_in[1 * ntot + idx], 1),
      stage_a_rt::df_seed<5>(x_in[4 * ntot + idx], 2),
      CellDual(x_in[5 * ntot + idx]),
      stage_a_rt::df_seed<5>(x_in[6 * ntot + idx], 3),
      CellDual(x_in[7 * ntot + idx]), CellDual(x_in[8 * ntot + idx]),
      CellDual(x_in[9 * ntot + idx]), CellDual(x_in[10 * ntot + idx]),
      stage_a_rt::df_seed<5>(x_in[11 * ntot + idx], 4), ya, nullptr, carry_rain);
  if (carry_rain) compose_snow_inputs(P, C, ya);
  double g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0, g4 = 0.0;
  for (int m = 0; m < YA_NVAR; ++m) {
    const float w = yb[m];
    g0 += w * ya[m].d[0]; g1 += w * ya[m].d[1]; g2 += w * ya[m].d[2];
    g3 += w * ya[m].d[3]; g4 += w * ya[m].d[4];
  }
  xbar_out[0 * ntot + idx]  += g0;
  xbar_out[1 * ntot + idx]  += g1;
  xbar_out[4 * ntot + idx]  += g2;
  xbar_out[6 * ntot + idx]  += g3;
  xbar_out[11 * ntot + idx] += g4;
}

extern "C" __global__ void __launch_bounds__(128, 2) tempo_f32_stage_a_ad_p1_df5(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ active_cells, int n_act,
    const float* __restrict__ x_in,
    const float* __restrict__ yabar_buf,
    float* __restrict__ xbar_out) {
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_act) return;
  const long long idx = (long long)active_cells[tid];
  const long long ntot = (long long)nz * ncol;
  float yb[YA_NVAR];
  bool any_yb = false;
  for (int m = 0; m < YA_NVAR; ++m) {
    float g = yabar_buf[(long long)m * ntot + idx];
    yb[m] = g;
    if (g != 0.0f) any_yb = true;
  }
  if (!any_yb) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  CellDual ya[YA_NVAR];
  tempo_stage_a_dual(P, C,
      CellDual(x_in[0 * ntot + idx]), CellDual(x_in[1 * ntot + idx]), CellDual(x_in[4 * ntot + idx]),
      stage_a_rt::df_seed<5>(x_in[5 * ntot + idx], 0),
      CellDual(x_in[6 * ntot + idx]),
      stage_a_rt::df_seed<5>(x_in[7 * ntot + idx], 1),
      stage_a_rt::df_seed<5>(x_in[8 * ntot + idx], 2),
      stage_a_rt::df_seed<5>(x_in[9 * ntot + idx], 3),
      stage_a_rt::df_seed<5>(x_in[10 * ntot + idx], 4),
      CellDual(x_in[11 * ntot + idx]), ya, nullptr, carry_rain);
  if (carry_rain) compose_snow_inputs(P, C, ya);
  double h0 = 0.0, h1 = 0.0, h2 = 0.0, h3 = 0.0, h4 = 0.0;
  for (int m = 0; m < YA_NVAR; ++m) {
    const float w = yb[m];
    h0 += w * ya[m].d[0]; h1 += w * ya[m].d[1]; h2 += w * ya[m].d[2];
    h3 += w * ya[m].d[3]; h4 += w * ya[m].d[4];
  }
  xbar_out[5 * ntot + idx]  += h0;
  xbar_out[7 * ntot + idx]  += h1;
  xbar_out[8 * ntot + idx]  += h2;
  xbar_out[9 * ntot + idx]  += h3;
  xbar_out[10 * ntot + idx] += h4;
}

// =========================================================================
// STAGE B: Forward & TL
// =========================================================================
using SLCellDual = adp_rt::DF32<3>;
using SLTangent = adp_rt::DF32<1>;

struct RainCellJacobian {
  SLCellDual q, number, rr, nr, ilam;
  bool wet;
};

// Seed the three independent inputs of the cell physics. The two supplied
// tendencies carry their primal values. Their directions join q and number
// at the corresponding mixing-ratio update in the caller.
__device__ __forceinline__ RainCellJacobian rain_cell_jacobian(
    const TempoParams& P, const TempoCtx& C, float rho, float q, float number,
    float dq, float dn) {
  SLCellDual density[2], mass[2], count[2], rr[2], nr[2], dm[2], dnum[2], ilam[2], mvd[2];
  bool wet[2];
  density[1] = adp_rt::df_seed<3>(rho, 0);
  mass[1] = adp_rt::df_seed<3>(q, 1);
  count[1] = adp_rt::df_seed<3>(number, 2);
  dm[1] = SLCellDual(dq); dnum[1] = SLCellDual(dn);
  adp3::rain_check_and_update(P, C, 1, density, wet, mass, count, rr, nr, dm, dnum, ilam, mvd);
  return {mass[1], count[1], rr[1], nr[1], ilam[1], wet[1]};
}

__device__ __forceinline__ float final_graupel_partial(
    const TempoParams&, const TempoCtx&, float density, float mixing_ratio);

struct GraupelCellJacobian {
  SLCellDual q, rg, slope;
  bool wet;
};

__device__ __noinline__ GraupelCellJacobian graupel_cell_jacobian(const TempoParams& P,
    const TempoCtx& C, float rho, float q, float dq) {
  SLCellDual density[2], mass[2], rate[2], rg[2], ng[2], rb[2], dn[2], dv[2], slope[2], size[2];
  bool wet[2]; int idx[2];
  density[1] = adp_rt::df_seed<3>(rho, 0);
  mass[1] = adp_rt::df_seed<3>(q, 1);
  rate[1] = SLCellDual(dq);
  adp3::graupel_check_and_update(P, C, 1, density, wet, mass, nullptr, nullptr,
      rg, ng, rb, idx, rate, dn, dv, slope, size);
  return {mass[1], rg[1], slope[1], wet[1]};
}

// At each wet check, the mixing ratio and concentration depend on the same
// updated mass. Carry their combined contribution into the next remap. The
// remapped concentration is an independent input to that update.
template<class Tangent, class Accumulator>
struct GraupelSLTangentState {
  GraupelCellJacobian prior[TEMPO_NZP];
  Accumulator prior_mass_dot[TEMPO_NZP];

  __device__ __forceinline__ void update(int substep, int levels, bool coupled,
      const TempoParams& P, const TempoCtx& C, int nz, const Tangent* rho, bool* wet,
      Tangent* q, Tangent* rg, Tangent* dq, Tangent* slope) {
    for (int k = 1; k <= nz; ++k) {
      const auto density = adp_rt::df_seed<3>(rho[k].v, 0);
      Accumulator mass_dot;
      if (substep == 1 && !(coupled && wet[k])) {
        mass_dot = (q[k] + dq[k] * C.global_dt).d[0];
      } else {
        const bool moved = k <= levels;
        const Tangent xr_new = rg[k], xr_old(0);
        // For the initial coupled coordinate the old-concentration term
        // (including density) was already differentiated in Stage A.
        const auto orho = 1.0f / (substep == 1 ? rho[k] : Tangent(rho[k].v));
        const auto tendency = SL_TENDENCY_EXPR;
        const auto increment = [&]() { const Tangent q(0); return SL_UPDATE_EXPR; }();
        if (substep == 1) {
          mass_dot = q[k].d[0] + increment.d[0];
        } else {
          auto& prev = prior[k];
          const auto carry = next_sl_update(C, rg[k].v, moved, prev.q, prev.rg, density);
          mass_dot = carry.d[0] * rho[k].d[0] + carry.d[1] * prior_mass_dot[k]
                     + (moved ? increment.d[0] : 0.0f);
        }
      }
      auto& jac = prior[k];
      jac = graupel_cell_jacobian(P, C, rho[k].v, q[k].v, dq[k].v);
      auto project = [&](const SLCellDual& row) {
        Tangent projected(row.v);
        projected.d[0] = row.d[0] * rho[k].d[0] + row.d[1] * mass_dot;
        return projected;
      };
      prior_mass_dot[k] = mass_dot;
      q[k] = project(jac.q); rg[k] = project(jac.rg); slope[k] = project(jac.slope); wet[k] = jac.wet;
    }
  }
};

template<class Dual = SLCellDual, class Acc>
__device__ __forceinline__ void restore_sl_input(const TempoCtx& C, int k, bool wet,
    float rho, Acc& rho_bar, const SLRemapped& remap, Acc weight, float incoming, Acc& incoming_bar) {
  const bool moved = k <= remap.levels;
  if (!wet && !moved) return;
  Dual density(rho); density.d[0] = 1;
  Dual old(incoming); old.d[1] = 1;
  const Dual zero(0.0f);
  // The tape already returned the new-concentration contribution.
  // Reconnect the density and, above the remap, the old concentration.
  const auto xr_new = moved ? Dual(remap.value[k]) : old;
  const auto xr_old = wet ? zero : old;
  const auto orho = 1.0f / density;
  const auto tendency = SL_TENDENCY_EXPR;
  const auto q = zero;
  const auto restored = SL_UPDATE_EXPR;
  rho_bar += weight * restored.d[0];
  incoming_bar += weight * restored.d[1];
}

template<class Tangent, class Accumulator>
struct RainSLTangentState {
  bool carry_rain;
  int mass_levels;
  struct Prior {
    RainCellJacobian jac;
    Accumulator dq, dn;
  } prior[TEMPO_NZP];

  __device__ __forceinline__ void update(int substep, int number_levels,
      const TempoParams& P, const TempoCtx& C, int nz, const Tangent* rho, bool* wet,
      Tangent* q, Tangent* number, Tangent* rr, Tangent* nr,
      Tangent* dq, Tangent* dn, Tangent* ilam, Tangent* mvd) {
    for (int k = 1; k <= nz; ++k) {
      Prior& prev = prior[k];
      auto push = [&](const SLCellDual& d) {
        return d.d[0] * rho[k].d[0] + d.d[1] * prev.dq + d.d[2] * prev.dn;
      };
      Accumulator mass_dot, number_dot;
      if (substep == 1) {
        if (carry_rain && wet[k]) {
          auto restore = [&](Tangent xr_new) {
            const Tangent xr_old(0.0f), q(0.0f);
            const auto orho = 1.0f / rho[k];
            const auto tendency = SL_TENDENCY_EXPR;
            return (SL_UPDATE_EXPR).d[0];
          };
          mass_dot = q[k].d[0] + restore(rr[k]);
          number_dot = number[k].d[0] + restore(nr[k]);
        } else {
          mass_dot = (q[k] + dq[k] * C.global_dt).d[0];
          number_dot = (number[k] + dn[k] * C.global_dt).d[0];
        }
      } else {
        const auto density = adp_rt::df_seed<3>(rho[k].v, 0);
        auto advance = [&](SLCellDual old_q, SLCellDual old_xr, Tangent new_xr, int levels) {
          const bool remapped = k <= levels;
          const auto carry = next_sl_update(C, new_xr.v, remapped, old_q, old_xr, density);
          Tangent increment(0.0f);
          if (remapped) {
            const auto xr_new = new_xr;
            const auto xr_old = Tangent(old_xr.v);
            const auto orho = 1.0f / rho[k].v;
            const auto tendency = SL_TENDENCY_EXPR;
            const Tangent q(0);
            increment = SL_UPDATE_EXPR;
          }
          return push(carry) + increment.d[0];
        };
        mass_dot = advance(prev.jac.q, prev.jac.rr, rr[k], mass_levels);
        number_dot = advance(prev.jac.number, prev.jac.nr, nr[k], number_levels);
      }
      prev.dq = mass_dot; prev.dn = number_dot;
      prev.jac = rain_cell_jacobian(P, C, rho[k].v, q[k].v, number[k].v, dq[k].v, dn[k].v);
      auto project = [&](const SLCellDual& d) {
        Tangent value(d.v);
        value.d[0] = push(d);
        return value;
      };
      q[k] = project(prev.jac.q); number[k] = project(prev.jac.number);
      rr[k] = project(prev.jac.rr); nr[k] = project(prev.jac.nr);
      ilam[k] = project(prev.jac.ilam); wet[k] = prev.jac.wet;
    }
  }
};

#define sedi_f32_CARRY_PARAM
#define sedi_tl_CARRY_PARAM , bool carry_rain = false
#define sedi_f32_GRAUPEL_REMAP ads_f::semilagrangian_sedimentation
#define sedi_tl_GRAUPEL_REMAP ads_tl::rain_graupel_remap
#define sedi_f32_GRAUPEL_STATE
#define sedi_tl_GRAUPEL_STATE GraupelSLTangentState<SLTangent, float> graupel;
#define sedi_f32_GRAUPEL_CHECK ads_f::graupel_check_and_update(P, C, nz, rho, l_qg, qg_cur, nullptr, nullptr, rg, ng, rb, idx_bg, dqgten, ngten, qbten, ilamg, mvd_g)
#define sedi_tl_GRAUPEL_CHECK graupel.update(n, W.sl_levels, carry_rain, P, C, nz, rho, l_qg, qg_cur, rg, dqgten, ilamg)
#define sedi_f32_RAIN_STATE
#define sedi_tl_RAIN_STATE RainSLTangentState<SLTangent, float> carry; carry.carry_rain = carry_rain;
#define sedi_f32_SAVE_MASS
#define sedi_tl_SAVE_MASS carry.mass_levels = W.sl_levels;
#define sedi_f32_RAIN_CHECK(...) ads_f::rain_check_and_update(__VA_ARGS__)
#define sedi_tl_RAIN_CHECK(...) carry.update(n, W.sl_levels, __VA_ARGS__)

// Preserve the scalar forecast's fall-speed call before the scheme selection.
// The dual uses different generated projections for the two schemes.
#define sedi_f32_INITIAL_SPEED(...) ads_f::rain_fallspeed(__VA_ARGS__)
#define sedi_tl_INITIAL_SPEED(...)
#define sedi_f32_SCHEME_SPEED(name, ...)
#define sedi_tl_SCHEME_SPEED(name, ...) ads_tl::name(__VA_ARGS__)

#define TEMPO_RAIN_SL(PFX, NS, RT, SL_REMAP, SL_RAIN_SPEED) \
      PFX##_SCHEME_SPEED(SL_RAIN_SPEED, P, C, nz, rhof, l_qr, rr, ilamr, dz1d, vtrr, vtnr, &substeps_sedi, &ktop_sedi); \
      substeps_sedi = NS::imax((int)(substeps_sedi / semi_sedi_factor) + 1, 1); \
      PFX##_RAIN_STATE \
      RT mvd_r[TEMPO_NZP], dqrten[TEMPO_NZP], dnrten[TEMPO_NZP]; \
      for (int n = 1; n <= substeps_sedi; ++n) { \
        for (int k = 1; k <= nz; ++k) { dqrten[k] = RT(0.0f); dnrten[k] = RT(0.0f); } \
        NS::SL_REMAP(P, C, nz, W, dz1d, rho, rr, dqrten, vtrr, substeps_sedi, RT(PS(r1)), rain_precip); \
        PFX##_SAVE_MASS \
        NS::SL_REMAP(P, C, nz, W, dz1d, rho, nr, dnrten, vtnr, substeps_sedi, RT(PS(r2)), nullptr); \
        for (int k = 1; k <= nz1; ++k) { vtrr[k] = RT(0.0f); vtnr[k] = RT(0.0f); } \
        PFX##_RAIN_CHECK(P, C, nz, rho, l_qr, qr_cur, nr_cur, rr, nr, dqrten, dnrten, ilamr, mvd_r); \
        NS::SL_RAIN_SPEED(P, C, nz, rhof, l_qr, rr, ilamr, dz1d, vtrr, vtnr, nullptr, nullptr); \
      }

#define sedi_f32_GRAUPEL_SPEED(steps, top) ads_f::graupel_fallspeed(P, C, nz, rhof, rho, nullptr, l_qg, rg, rb, false, idx_bg, ilamg, dz1d, vtrg, vtng, steps, top)
#define sedi_tl_GRAUPEL_SPEED(steps, top) ads_tl::graupel_fallspeed(P, C, nz, rhof, rho, nullptr, l_qg, rg, rb, false, idx_bg, ilamg, dz1d, vtrg, vtng, steps, top)
#define TEMPO_GRAUPEL_SL(PFX, NS, RT) \
      substeps_sedi = NS::imax((int)(substeps_sedi / semi_sedi_factor) + 1, 1); \
      PFX##_GRAUPEL_STATE \
      for (int n = 1; n <= substeps_sedi; ++n) { \
        for (int k = 1; k <= nz; ++k) dqgten[k] = RT(0.0f); \
        PFX##_GRAUPEL_REMAP(P, C, nz, W, dz1d, rho, rg, dqgten, vtrg, substeps_sedi, RT(PS(r1)), graupel_precip); \
        PFX##_GRAUPEL_CHECK; \
        if (n < substeps_sedi) { \
          for (int k = 1; k <= nz1; ++k) { vtrg[k] = RT(0.0f); vtng[k] = RT(0.0f); } \
          PFX##_GRAUPEL_SPEED(nullptr, nullptr); \
        } \
      }

#define DEFINE_SEDI_BLOCKS_FWD(PFX, NS, RT, SL_REMAP, SL_RAIN_SPEED) \
__device__ __noinline__ void PFX##_rain( \
    const TempoParams& P, const TempoCtx& C, int nz, NS::TempoWork& W, \
    RT* qr_cur, RT* nr_cur, const RT* dz1d, const RT* rho, const RT* rhof, \
    bool* l_qr, RT* rr, RT* nr, RT* ilamr, RT* vtrr, RT* rain_precip, unsigned char* sub_out = nullptr PFX##_CARRY_PARAM) { \
  const int nz1 = nz + 1; \
  RT vtnr[TEMPO_NZP]; \
  for (int k = 1; k <= nz1; ++k) { vtrr[k] = RT(0.0f); vtnr[k] = RT(0.0f); } \
  *rain_precip = RT(0.0f); \
  int ktop_sedi = 1, substeps_sedi = 0; \
  float semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f; \
  if (NS::tempo_any(l_qr, nz)) { \
    substeps_sedi = 1; \
    PFX##_INITIAL_SPEED(P, C, nz, rhof, l_qr, rr, ilamr, dz1d, vtrr, vtnr, &substeps_sedi, &ktop_sedi); \
    if (C.semi_sedi_flag) { \
      TEMPO_RAIN_SL(PFX, NS, RT, SL_REMAP, SL_RAIN_SPEED) \
    } else { \
      PFX##_SCHEME_SPEED(rain_fallspeed, P, C, nz, rhof, l_qr, rr, ilamr, dz1d, vtrr, vtnr, &substeps_sedi, &ktop_sedi); \
      RT sed_r[TEMPO_NZP], dqrten[TEMPO_NZP], dnrten[TEMPO_NZP]; \
      for (int k = 1; k <= nz; ++k) { dqrten[k] = RT(0.0f); dnrten[k] = RT(0.0f); } \
      for (int n = 1; n <= substeps_sedi; ++n) { \
        NS::sedimentation(P, C, nz, rr, vtrr, dz1d, rho, dqrten, RT(PS(r1)), substeps_sedi, ktop_sedi, rain_precip, sed_r); \
        NS::sedimentation(P, C, nz, nr, vtnr, dz1d, rho, dnrten, RT(PS(r2)), substeps_sedi, ktop_sedi, nullptr, sed_r); \
      } \
      for (int k = 1; k <= nz; ++k) { qr_cur[k] = qr_cur[k] + dqrten[k] * C.global_dt; nr_cur[k] = nr_cur[k] + dnrten[k] * C.global_dt; } \
    } \
  } \
  if (sub_out) *sub_out = (unsigned char)(substeps_sedi > 255 ? 255 : substeps_sedi); \
} \
__device__ __noinline__ void PFX##_graupel( \
    const TempoParams& P, const TempoCtx& C, int nz, NS::TempoWork& W, \
    RT* qg_cur, const RT* dz1d, const RT* rho, const RT* rhof, \
    bool* l_qg, RT* rg, RT* ilamg, RT* graupel_precip, unsigned char* sub_out = nullptr PFX##_CARRY_PARAM) { \
  const int nz1 = nz + 1; \
  RT vtrg[TEMPO_NZP], vtng[TEMPO_NZP]; \
  int idx_bg[TEMPO_NZP]; \
  for (int k = 1; k <= nz1; ++k) { vtrg[k] = RT(0.0f); vtng[k] = RT(0.0f); idx_bg[k] = PI(idx_bg1); } \
  *graupel_precip = RT(0.0f); \
  int ktop_sedi = 1, substeps_sedi = 0; \
  float semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f; \
  if (NS::tempo_any(l_qg, nz)) { \
    substeps_sedi = 1; \
    RT ng[TEMPO_NZP], rb[TEMPO_NZP], ngten[TEMPO_NZP], qbten[TEMPO_NZP], mvd_g[TEMPO_NZP], dqgten[TEMPO_NZP]; \
    NS::graupel_fallspeed(P, C, nz, rhof, rho, nullptr, l_qg, rg, rb, false, idx_bg, ilamg, dz1d, vtrg, vtng, &substeps_sedi, &ktop_sedi); \
    if (C.semi_sedi_flag) { \
      TEMPO_GRAUPEL_SL(PFX, NS, RT) \
    } else { \
      RT sed_r[TEMPO_NZP]; \
      for (int k = 1; k <= nz; ++k) dqgten[k] = RT(0.0f); \
      for (int n = 1; n <= substeps_sedi; ++n) { \
        NS::sedimentation(P, C, nz, rg, vtrg, dz1d, rho, dqgten, RT(PS(r1)), substeps_sedi, ktop_sedi, graupel_precip, sed_r); \
      } \
      for (int k = 1; k <= nz; ++k) qg_cur[k] = qg_cur[k] + dqgten[k] * C.global_dt; \
    } \
  } \
  if (sub_out) *sub_out = (unsigned char)(substeps_sedi > 255 ? 255 : substeps_sedi); \
} \
__device__ __noinline__ void PFX##_snow( \
    const TempoParams& P, const TempoCtx& C, int nz, NS::TempoWork& W, \
    RT* qs_cur, const RT* dz1d, const RT* rho, const RT* rhof, const RT* temp, \
    bool* l_qs, RT* rs, RT* smob, RT* smoc, const RT* vtboost, const RT* prr_sml_flag, \
    const RT* rr_b, const RT* vtrr_b, RT* snow_precip, unsigned char* sub_out = nullptr) { \
  const int nz1 = nz + 1; \
  RT vtrs[TEMPO_NZP]; \
  for (int k = 1; k <= nz1; ++k) vtrs[k] = RT(0.0f); \
  *snow_precip = RT(0.0f); \
  int ktop_sedi = 1, substeps_sedi = 0; \
  if (NS::tempo_any(l_qs, nz)) { \
    substeps_sedi = 1; \
    NS::snow_fallspeed(P, C, nz, rhof, l_qs, rs, prr_sml_flag, smob, smoc, rr_b, vtrr_b, dz1d, vtrs, vtboost, &substeps_sedi, &ktop_sedi); \
    RT dqsten[TEMPO_NZP]; \
    if (C.semi_sedi_flag >= 2) { \
      float semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f; \
      substeps_sedi = NS::imax((int)(substeps_sedi / semi_sedi_factor) + 1, 1); \
      RT smo2[TEMPO_NZP]; const RT t0 = RT(PS(t0)); \
      for (int n = 1; n <= substeps_sedi; ++n) { \
        for (int k = 1; k <= nz; ++k) dqsten[k] = RT(0.0f); \
        NS::semilagrangian_sedimentation(P, C, nz, W, dz1d, rho, rs, dqsten, vtrs, substeps_sedi, RT(PS(r1)), snow_precip); \
        NS::snow_check_and_update(P, C, nz, rho, l_qs, qs_cur, rs, dqsten); \
        if (n < substeps_sedi) { \
          for (int k = 1; k <= nz1; ++k) vtrs[k] = RT(0.0f); \
          for (int k = 1; k <= nz; ++k) { \
            smob[k] = RT(0.0f); smoc[k] = RT(0.0f); smo2[k] = RT(0.0f); \
            if (l_qs[k]) { \
              RT tc0 = NS::tmin(RT(-0.1f), temp[k] - t0); \
              NS::snow_moments(P, rs[k], tc0, &smob[k], &smoc[k], nullptr, nullptr, nullptr, &smo2[k], nullptr, nullptr, nullptr, nullptr); \
            } \
          } \
          NS::snow_fallspeed(P, C, nz, rhof, l_qs, rs, prr_sml_flag, smob, smoc, rr_b, vtrr_b, dz1d, vtrs, vtboost, nullptr, nullptr); \
        } \
      } \
    } else { \
      RT sed_r[TEMPO_NZP]; \
      for (int k = 1; k <= nz; ++k) dqsten[k] = RT(0.0f); \
      for (int n = 1; n <= substeps_sedi; ++n) { \
        NS::sedimentation(P, C, nz, rs, vtrs, dz1d, rho, dqsten, RT(PS(r1)), substeps_sedi, ktop_sedi, snow_precip, sed_r); \
      } \
      for (int k = 1; k <= nz; ++k) qs_cur[k] = qs_cur[k] + dqsten[k] * C.global_dt; \
    } \
  } \
  if (sub_out) *sub_out = (unsigned char)(substeps_sedi > 255 ? 255 : substeps_sedi); \
} \
__device__ __noinline__ void PFX##_ice( \
    const TempoParams& P, const TempoCtx& C, int nz, NS::TempoWork& W, \
    RT* qi_cur, RT* ni_cur, const RT* dz1d, const RT* rho, const RT* rhof, \
    bool* l_qi, RT* ri, RT* ni, RT* ilami, RT* ice_precip, unsigned char* sub_out = nullptr) { \
  const int nz1 = nz + 1; \
  RT vtri[TEMPO_NZP], vtni[TEMPO_NZP]; \
  for (int k = 1; k <= nz1; ++k) { vtri[k] = RT(0.0f); vtni[k] = RT(0.0f); } \
  *ice_precip = RT(0.0f); \
  int ktop_sedi = 1, substeps_sedi = 0; \
  if (NS::tempo_any(l_qi, nz)) { \
    substeps_sedi = 1; \
    NS::ice_fallspeed(P, C, nz, rhof, l_qi, ri, ilami, dz1d, vtri, vtni, &substeps_sedi, &ktop_sedi); \
    RT dqiten[TEMPO_NZP], dniten[TEMPO_NZP]; \
    if (C.semi_sedi_flag >= 2) { \
      float semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f; \
      substeps_sedi = NS::imax((int)(substeps_sedi / semi_sedi_factor) + 1, 1); \
      int su = 1, ku = 1; \
      for (int n = 1; n <= substeps_sedi; ++n) { \
        for (int k = 1; k <= nz; ++k) { dqiten[k] = RT(0.0f); dniten[k] = RT(0.0f); } \
        NS::semilagrangian_sedimentation(P, C, nz, W, dz1d, rho, ri, dqiten, vtri, substeps_sedi, RT(PS(r1)), ice_precip); \
        NS::semilagrangian_sedimentation(P, C, nz, W, dz1d, rho, ni, dniten, vtni, substeps_sedi, RT(PS(r2)), nullptr); \
        NS::ice_check_and_update(P, C, nz, rho, l_qi, qi_cur, ni_cur, ri, ni, dqiten, dniten, ilami); \
        if (n < substeps_sedi) { \
          for (int k = 1; k <= nz1; ++k) { vtri[k] = RT(0.0f); vtni[k] = RT(0.0f); } \
          NS::ice_fallspeed(P, C, nz, rhof, l_qi, ri, ilami, dz1d, vtri, vtni, &su, &ku); \
        } \
      } \
    } else { \
      RT sed_r[TEMPO_NZP]; \
      for (int k = 1; k <= nz; ++k) { dqiten[k] = RT(0.0f); dniten[k] = RT(0.0f); } \
      for (int n = 1; n <= substeps_sedi; ++n) { \
        NS::sedimentation(P, C, nz, ri, vtri, dz1d, rho, dqiten, RT(PS(r1)), substeps_sedi, ktop_sedi, ice_precip, sed_r); \
        NS::sedimentation(P, C, nz, ni, vtni, dz1d, rho, dniten, RT(PS(r2)), substeps_sedi, ktop_sedi, nullptr, sed_r); \
      } \
      for (int k = 1; k <= nz; ++k) { qi_cur[k] = qi_cur[k] + dqiten[k] * C.global_dt; ni_cur[k] = ni_cur[k] + dniten[k] * C.global_dt; } \
    } \
  } \
  if (sub_out) *sub_out = (unsigned char)(substeps_sedi > 255 ? 255 : substeps_sedi); \
} \
__device__ __noinline__ void PFX##_cloud( \
    const TempoParams& P, const TempoCtx& C, int nz, \
    RT* qc_cur, RT* ncten, const RT* dz1d, const RT* rho, const RT* rhof, const RT* w1d, \
    bool* l_qc, RT* rc, RT* nc, RT* ilamc, RT* cloud_precip) { \
  const int nz1 = nz + 1; \
  RT vtrc[TEMPO_NZP], vtnc[TEMPO_NZP]; \
  for (int k = 1; k <= nz1; ++k) { vtrc[k] = RT(0.0f); vtnc[k] = RT(0.0f); } \
  *cloud_precip = RT(0.0f); \
  int ktop_sedi = 1, substeps_sedi = 1; \
  if (NS::tempo_any(l_qc, nz)) { \
    RT sed_r[TEMPO_NZP], dqcten[TEMPO_NZP]; \
    for (int k = 1; k <= nz; ++k) dqcten[k] = RT(0.0f); \
    NS::cloud_fallspeed(P, C, nz, rhof, w1d, l_qc, rc, nc, ilamc, dz1d, vtrc, vtnc, &ktop_sedi); \
    NS::sedimentation(P, C, nz, rc, vtrc, dz1d, rho, dqcten, RT(PS(r1)), substeps_sedi, ktop_sedi, cloud_precip, sed_r); \
    NS::sedimentation(P, C, nz, nc, vtnc, dz1d, rho, ncten, RT(PS(r2)), substeps_sedi, ktop_sedi, nullptr, sed_r); \
    for (int k = 1; k <= nz; ++k) qc_cur[k] = qc_cur[k] + dqcten[k] * C.global_dt; \
  } \
}

DEFINE_SEDI_BLOCKS_FWD(sedi_f32, ads_f, float, semilagrangian_sedimentation, rain_fallspeed)
DEFINE_SEDI_BLOCKS_FWD(sedi_tl, ads_tl, adp_rt::DF32<1>, rain_graupel_remap, rain_sl_fallspeed)

// The surface accumulation can cancel the transport in several preceding
// substeps. Keep the one-direction differential local to this call in double.
// The generated cell Jacobians, trajectories, and kernel boundaries are float.
#define rain_wide_SCHEME_SPEED(name, ...) rain_tl::name(__VA_ARGS__)
#define rain_wide_RAIN_STATE RainSLTangentState<rain_rt::DF32<1>, double>& carry = slab.take<RainSLTangentState<rain_rt::DF32<1>, double>>(); carry.carry_rain = carry_rain;
#define rain_wide_SAVE_MASS sedi_tl_SAVE_MASS
#define rain_wide_RAIN_CHECK sedi_tl_RAIN_CHECK

// Sparse Stage A Jacobians at layers flagged for sedimentation.
struct TransportInputs {
  const float* rows;
  const int* offset;
  int count;
  __device__ double partial(int row, int field, long long idx) const {
    return rows[((long long)row * 10 + field) * count + offset[idx]];
  }
};
enum { RAIN_MIX, RAIN_NUMBER, RAIN_RR, RAIN_NR, RAIN_SLOPE, RAIN_RHO, RAIN_RHOF };
// The wide (double-differential) column state of rain_tangent and graupel_tangent lives in one per-column slab
// of global memory that the fast twin allocates, not on the thread stack: the driver reserves the largest stack
// frame for every thread the card can hold, so 26 KB of wide arrays per call cost several GB of card memory.
// The two calls run one after the other in a thread, so one slab serves both. Storage only: no arithmetic changes.
__host__ __device__ constexpr unsigned long long tempo_a16(unsigned long long x) { return (x + 15ull) & ~15ull; }
constexpr unsigned long long TEMPO_WIDE_COL = tempo_a16(sizeof(rain_rt::DF32<1>) * TEMPO_NZP);
constexpr unsigned long long TEMPO_RAIN_SLAB = tempo_a16(sizeof(rain_tl::TempoWork)) + 10ull * TEMPO_WIDE_COL
    + tempo_a16(sizeof(RainSLTangentState<rain_rt::DF32<1>, double>));
constexpr unsigned long long TEMPO_GRAUPEL_SLAB = tempo_a16(sizeof(rain_tl::TempoWork)) + 9ull * TEMPO_WIDE_COL
    + tempo_a16(sizeof(int) * TEMPO_NZP) + tempo_a16(sizeof(GraupelSLTangentState<rain_rt::DF32<1>, double>));
constexpr unsigned long long TEMPO_WIDE_SLAB = TEMPO_RAIN_SLAB > TEMPO_GRAUPEL_SLAB ? TEMPO_RAIN_SLAB : TEMPO_GRAUPEL_SLAB;
extern "C" __device__ unsigned long long tempo_wide_slab_bytes = TEMPO_WIDE_SLAB;  // read by the twin
extern "C" __device__ unsigned char* tempo_wide_slab = nullptr;
struct WideSlab {
  unsigned char* p;
  template<class T> __device__ __forceinline__ T* array() {
    T* r = reinterpret_cast<T*>(p); p += tempo_a16(sizeof(T) * TEMPO_NZP); return r;
  }
  template<class T> __device__ __forceinline__ T& take() {
    T* r = reinterpret_cast<T*>(p); p += tempo_a16(sizeof(T)); return *r;
  }
};
// One slab per column of the launch (the kernel's own column index).
__device__ __forceinline__ WideSlab wide_slab() {
  const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  return WideSlab{tempo_wide_slab + c * (long long)TEMPO_WIDE_SLAB};
}

template<class Direction = float>
__device__ __noinline__ void rain_tangent(const TempoParams& P, const TempoCtx& C, int nz,
    ads_tl::TempoWork& narrow_work, SLTangent* q, SLTangent* number,
    const SLTangent* dz, const SLTangent* den, const SLTangent* rf, bool* l_qr,
    SLTangent* mass, SLTangent* count, SLTangent* slope, SLTangent* speed,
    SLTangent* precip, bool carry_rain, double* result = nullptr, int stride = 0,
    const Direction* direction = nullptr, int c = 0, TransportInputs inputs = {}) {
  const long long field = (long long)nz * stride;
  auto store = [&](int k, double dq, double dn) {
    if (result) {
      const long long offset = (long long)(k - 1) * stride;
      result[3 * field + offset] = dq;
      result[8 * field + offset] = dn;
    }
  };
  if (!C.semi_sedi_flag) {
    sedi_tl_rain(P, C, nz, narrow_work, q, number, dz, den, rf, l_qr,
                 mass, count, slope, speed, precip, nullptr, carry_rain);
    return;
  }
  const int nz1 = nz + 1;
  for (int k = 1; k <= nz1; ++k) speed[k] = SLTangent(0.0f);
  *precip = SLTangent(0.0f);
  if (!ads_tl::tempo_any(l_qr, nz)) {
    for (int k = 1; k <= nz; ++k) store(k, q[k].d[0], number[k].d[0]);
    return;
  }
  using Wide = rain_rt::DF32<1>;
  WideSlab slab = wide_slab();
  rain_tl::TempoWork& W = slab.take<rain_tl::TempoWork>();
  Wide* qr_cur = slab.array<Wide>(); Wide* nr_cur = slab.array<Wide>(); Wide* dz1d = slab.array<Wide>();
  Wide* rho = slab.array<Wide>(); Wide* rhof = slab.array<Wide>();
  Wide* rr = slab.array<Wide>(); Wide* nr = slab.array<Wide>(); Wide* ilamr = slab.array<Wide>();
  Wide* vtrr = slab.array<Wide>(); Wide* vtnr = slab.array<Wide>();
  auto widen = [](SLTangent x) { return rain_rt::df_tan<1>(x.v, x.d[0]); };
  auto narrow = [](Wide x) { return adp_rt::df_tan<1>(x.v, x.d[0]); };
  auto initial = [&](int k, int row, SLTangent prior) {
    if (!inputs.rows || !l_qr[k]) return widen(prior);
    const long long idx = (long long)(k-1) * stride + c;
    double value = 0;
    for (int j = 0; j < 10; ++j) {
      const int input = j < 2 ? j : j + 2;
      value += inputs.partial(row, j, idx) * direction[(long long)input * field + idx];
    }
    return rain_rt::df_tan<1>(prior.v, value);
  };
  for (int k = 1; k <= nz; ++k) {
    qr_cur[k] = initial(k, RAIN_MIX, q[k]); nr_cur[k] = initial(k, RAIN_NUMBER, number[k]);
    dz1d[k] = direction
        ? rain_rt::df_tan<1>(dz[k].v, direction[3 * field + (long long)(k - 1) * stride + c])
        : widen(dz[k]);
    rho[k] = initial(k, RAIN_RHO, den[k]); rhof[k] = initial(k, RAIN_RHOF, rf[k]);
    rr[k] = initial(k, RAIN_RR, mass[k]); nr[k] = initial(k, RAIN_NR, count[k]);
    ilamr[k] = initial(k, RAIN_SLOPE, slope[k]);
    if (carry_rain && l_qr[k]) {
      rr[k] = rain_concentration(rr[k], rho[k]);
      nr[k] = rain_concentration(nr[k], rho[k]);
    }
  }
  vtrr[nz1] = Wide(0); vtnr[nz1] = Wide(0);
  int ktop_sedi = 1, substeps_sedi = 1;
  const float semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f;
  Wide surface(0.0f);
  Wide* rain_precip = &surface;
  TEMPO_RAIN_SL(rain_wide, rain_tl, Wide, rain_graupel_remap, rain_sl_fallspeed)
  for (int k = 1; k <= nz; ++k) {
    store(k, qr_cur[k].d[0], nr_cur[k].d[0]);
    q[k] = narrow(qr_cur[k]); number[k] = narrow(nr_cur[k]);
    mass[k] = narrow(rr[k]); count[k] = narrow(nr[k]); slope[k] = narrow(ilamr[k]);
    speed[k] = narrow(vtrr[k]);
  }
  *precip = narrow(surface);
}

// Keep the graupel displacement, mass and cell-check differentials through
// the entire column call. The remap is shared with rain, including its
// binary32 tape partials for division.
#define graupel_wide_GRAUPEL_STATE GraupelSLTangentState<rain_rt::DF32<1>, double>& graupel = slab.take<GraupelSLTangentState<rain_rt::DF32<1>, double>>();
#define graupel_wide_GRAUPEL_REMAP rain_tl::rain_graupel_remap
#define graupel_wide_GRAUPEL_SPEED(steps, top) graupel_sl_speed(P, C, nz, rhof, rg, idx_bg, ilamg, dz1d, vtrg, steps, top)
#define graupel_wide_GRAUPEL_CHECK sedi_tl_GRAUPEL_CHECK

template<class Direction> __device__ __noinline__ void graupel_tangent(const TempoParams& P, const TempoCtx& C, int nz,
    ads_tl::TempoWork& narrow_work, SLTangent* q, const SLTangent* dz, const SLTangent* den,
    const SLTangent* rf, bool* l_qg, SLTangent* mass, SLTangent* slope, SLTangent* precip, bool carry_rain,
    double* result, int stride, const float* row, const Direction* direction) {
  auto return_narrow = [&]() {
    if (result)
      for (int k = 1; k <= nz; ++k) result[(long long)(k - 1) * stride] = q[k].d[0];
  };
  if (!C.semi_sedi_flag) {
    sedi_tl_graupel(P, C, nz, narrow_work, q, dz, den, rf, l_qg, mass, slope, precip);
    return_narrow();
    return;
  }
  *precip = SLTangent(0);
  if (!ads_tl::tempo_any(l_qg, nz)) {
    return_narrow();
    return;
  }
  using Wide = rain_rt::DF32<1>;
  WideSlab slab = wide_slab();
  rain_tl::TempoWork& W = slab.take<rain_tl::TempoWork>();
  Wide* qg_cur = slab.array<Wide>(); Wide* dz1d = slab.array<Wide>(); Wide* rho = slab.array<Wide>();
  Wide* rhof = slab.array<Wide>();
  Wide* rg = slab.array<Wide>(); Wide* ilamg = slab.array<Wide>(); Wide* dqgten = slab.array<Wide>();
  Wide* vtrg = slab.array<Wide>(); Wide* vtng = slab.array<Wide>();
  int* idx_bg = slab.array<int>();
  auto widen = [](SLTangent x) { return rain_rt::df_tan<1>(x.v, x.d[0]); };
  auto narrow = [](Wide x) { return adp_rt::df_tan<1>(x.v, x.d[0]); };
  for (int k = 1; k <= nz; ++k) {
    qg_cur[k] = widen(q[k]); dz1d[k] = widen(dz[k]); rho[k] = widen(den[k]);
    if (result) dz1d[k].d[0] = direction[((long long)3 * nz + k - 1) * stride];
    rhof[k] = widen(rf[k]); rg[k] = widen(mass[k]); ilamg[k] = widen(slope[k]);
    if (row && l_qg[k]) {
      const long long cell = (long long)(k - 1) * stride;
      const long long ntot = (long long)nz * stride;
      double concentration = 0;
      for (int j = 0; j < 10; ++j) {
        const int field = j < 2 ? j : j + 2;
        concentration += (double)row[j * ntot + cell] * direction[field * ntot + cell];
      }
      rg[k].d[0] = concentration;
    }
    if (carry_rain && l_qg[k] && rg[k].v > PS(r1))
      ilamg[k].d[0] = initial_graupel_slope_partial(P, rg[k].v) * rg[k].d[0];
    idx_bg[k] = PI(idx_bg1);
  }
  const int nz1 = nz + 1;
  vtrg[nz1] = Wide(0);
  int ktop_sedi = 1, substeps_sedi = 1;
  const float semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f;
  Wide surface(0);
  Wide* graupel_precip = &surface;
  graupel_wide_GRAUPEL_SPEED(&substeps_sedi, &ktop_sedi);
  TEMPO_GRAUPEL_SL(graupel_wide, rain_tl, Wide)
  for (int k = 1; k <= nz; ++k) {
    if (result) result[(long long)(k - 1) * stride] = qg_cur[k].d[0];
    q[k] = narrow(qg_cur[k]); mass[k] = narrow(rg[k]); slope[k] = narrow(ilamg[k]);
  }
  *precip = narrow(surface);
}

extern "C" __global__ void tempo_f32_stage_b_fwd(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const float* __restrict__ x_in, const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const unsigned short* __restrict__ flags_buf,
    float* __restrict__ yb_buf, float* __restrict__ sfc_raw_buf,
    unsigned char* __restrict__ col_any_qr, unsigned char* __restrict__ col_any_qc,
    unsigned char* __restrict__ col_sub_r, unsigned char* __restrict__ col_sub_g,
    unsigned char* __restrict__ col_sub_s, unsigned char* __restrict__ col_sub_i) {
  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  const long long ntot = (long long)nz * ncol;
  if (!did_micro[c]) {
    for (int m = 0; m < SFC_NRAW; ++m) sfc_raw_buf[(long long)m * ncol + c] = 0.0f;
    col_any_qr[c] = 0; col_any_qc[c] = 0;
    col_sub_r[c] = 0; col_sub_g[c] = 0; col_sub_s[c] = 0; col_sub_i[c] = 0;
    return;
  }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  ads_f::TempoWork W;
  float dz[TEMPO_NZP], w1d[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP], temp[TEMPO_NZP];
  float qr_c[TEMPO_NZP], nr_c[TEMPO_NZP], rr[TEMPO_NZP], nr[TEMPO_NZP], ilamr[TEMPO_NZP], vtrr[TEMPO_NZP];
  float qg_c[TEMPO_NZP], rg[TEMPO_NZP], ilamg[TEMPO_NZP];
  float qs_c[TEMPO_NZP], rs[TEMPO_NZP], smob[TEMPO_NZP], smoc[TEMPO_NZP], vtboost[TEMPO_NZP], prr_sml_f[TEMPO_NZP];
  float qi_c[TEMPO_NZP], ni_c[TEMPO_NZP], ri[TEMPO_NZP], ni[TEMPO_NZP], ilami[TEMPO_NZP];
  float qc_c[TEMPO_NZP], ncten[TEMPO_NZP], rc[TEMPO_NZP], nc[TEMPO_NZP], ilamc[TEMPO_NZP];
  bool l_qr[TEMPO_NZP], l_qg[TEMPO_NZP], l_qs[TEMPO_NZP], l_qi[TEMPO_NZP], l_qc[TEMPO_NZP];
  const float nt_c_l = PS(nt_c_l), nt_c_min = PS(nt_c_min);
  unsigned char any_r = 0, any_c = 0;

  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    const unsigned short fl = flags_buf[idx];
    dz[k]    = x_in[3 * ntot + idx];
    w1d[k]   = x_in[2 * ntot + idx];
    rho[k]   = ya_buf[(long long)YA_RHO     * ntot + idx];
    rhof[k]  = ya_buf[(long long)YA_RHOF    * ntot + idx];
    temp[k]  = ya_buf[(long long)YA_TEMP    * ntot + idx];
    qr_c[k]  = ya_buf[(long long)YA_QR_A    * ntot + idx];
    nr_c[k]  = ya_buf[(long long)YA_NR_AQ   * ntot + idx];
    rr[k]    = ya_buf[(long long)YA_RR      * ntot + idx];
    nr[k]    = ya_buf[(long long)YA_NR      * ntot + idx];
    ilamr[k] = ya_buf[(long long)YA_ILAMR   * ntot + idx];
    qg_c[k]  = ya_buf[(long long)YA_QG_A    * ntot + idx];
    rg[k]    = ya_buf[(long long)YA_RG      * ntot + idx];
    ilamg[k] = ya_buf[(long long)YA_ILAMG   * ntot + idx];
    qs_c[k]  = ya_buf[(long long)YA_QS_A    * ntot + idx];
    rs[k]    = ya_buf[(long long)YA_RS      * ntot + idx];
    smob[k]  = ya_buf[(long long)YA_SMOB    * ntot + idx];
    smoc[k]  = ya_buf[(long long)YA_SMOC    * ntot + idx];
    vtboost[k] = ya_buf[(long long)YA_VTBOOST * ntot + idx];
    prr_sml_f[k] = (fl & FL_SMLPOS) ? 1.0f : 0.0f;
    qi_c[k]  = ya_buf[(long long)YA_QI_A    * ntot + idx];
    ni_c[k]  = ya_buf[(long long)YA_NI_AQ   * ntot + idx];
    ri[k]    = ya_buf[(long long)YA_RI      * ntot + idx];
    ni[k]    = ya_buf[(long long)YA_NI      * ntot + idx];
    ilami[k] = ya_buf[(long long)YA_ILAMI   * ntot + idx];
    qc_c[k]  = ya_buf[(long long)YA_QC_A    * ntot + idx];
    ncten[k] = ya_buf[(long long)YA_NCTEN   * ntot + idx];
    rc[k]    = ya_buf[(long long)YA_RC      * ntot + idx];
    nc[k]    = (fl & FL_LQCA) ? nt_c_l : nt_c_min;
    ilamc[k] = ya_buf[(long long)YA_ILAMC   * ntot + idx];
    l_qr[k] = (fl & FL_LQRA) != 0; l_qg[k] = (fl & FL_LQGA) != 0;
    l_qs[k] = (fl & FL_LQSA) != 0; l_qi[k] = (fl & FL_LQIA) != 0; l_qc[k] = (fl & FL_LQCA) != 0;
    if (l_qr[k]) any_r = 1;
    if (l_qc[k]) any_c = 1;
  }
  col_any_qr[c] = any_r;
  col_any_qc[c] = any_c;

  float rain_p = 0.0f, graupel_p = 0.0f, snow_p = 0.0f, ice_p = 0.0f, cloud_p = 0.0f;
  unsigned char sub_r = 0, sub_g = 0, sub_s = 0, sub_i = 0;
  sedi_f32_rain(P, C, nz, W, qr_c, nr_c, dz, rho, rhof, l_qr, rr, nr, ilamr, vtrr, &rain_p, &sub_r);
  sedi_f32_graupel(P, C, nz, W, qg_c, dz, rho, rhof, l_qg, rg, ilamg, &graupel_p, &sub_g);
  sedi_f32_snow(P, C, nz, W, qs_c, dz, rho, rhof, temp, l_qs, rs, smob, smoc, vtboost, prr_sml_f, rr, vtrr, &snow_p, &sub_s);
  sedi_f32_ice(P, C, nz, W, qi_c, ni_c, dz, rho, rhof, l_qi, ri, ni, ilami, &ice_p, &sub_i);
  sedi_f32_cloud(P, C, nz, qc_c, ncten, dz, rho, rhof, w1d, l_qc, rc, nc, ilamc, &cloud_p);
  col_sub_r[c] = sub_r; col_sub_g[c] = sub_g; col_sub_s[c] = sub_s; col_sub_i[c] = sub_i;

  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    yb_buf[(long long)YB_QC_B    * ntot + idx] = qc_c[k];
    yb_buf[(long long)YB_NCTEN_B * ntot + idx] = ncten[k];
    yb_buf[(long long)YB_QI_B    * ntot + idx] = qi_c[k];
    yb_buf[(long long)YB_NI_B    * ntot + idx] = ni_c[k];
    yb_buf[(long long)YB_QR_B    * ntot + idx] = qr_c[k];
    yb_buf[(long long)YB_NR_B    * ntot + idx] = nr_c[k];
    yb_buf[(long long)YB_QS_B    * ntot + idx] = qs_c[k];
    yb_buf[(long long)YB_QG_B    * ntot + idx] = qg_c[k];
    yb_buf[(long long)YB_RR_B    * ntot + idx] = rr[k];
    yb_buf[(long long)YB_VTRR_B  * ntot + idx] = vtrr[k];
  }
  sfc_raw_buf[(long long)SFC_RAIN    * ncol + c] = rain_p;
  sfc_raw_buf[(long long)SFC_ICE     * ncol + c] = ice_p;
  sfc_raw_buf[(long long)SFC_SNOW    * ncol + c] = snow_p;
  sfc_raw_buf[(long long)SFC_GRAUPEL * ncol + c] = graupel_p;
  sfc_raw_buf[(long long)SFC_CLOUD   * ncol + c] = cloud_p;
}

// Accumulate the Eulerian fluxes and the final mixing-ratio update together.
// The incoming ice and the flux out of a nearly depleted layer can cancel.
__device__ __noinline__ void finish_ice_transport(
    const TempoParams& P, const TempoCtx& C, const float* ya, const float* yb,
    long long ntot, long long idx, double mass, double number, double* result);

enum { ICE_QI, ICE_NI_AQ, ICE_RI, ICE_NI, ICE_RHO, ICE_RHOF };

template<class Direction, class Finish>
__device__ __noinline__ void sedi_tl_ice_euler(
    const TempoParams& P, const TempoCtx& C, int nz, adp_rt::DF32<1>* qi, adp_rt::DF32<1>* nq,
    const adp_rt::DF32<1>* dz, const adp_rt::DF32<1>* rho, const adp_rt::DF32<1>* rhof,
    const bool* wet, const adp_rt::DF32<1>* ri, const adp_rt::DF32<1>* ni,
    const adp_rt::DF32<1>* ilami, adp_rt::DF32<1>* precip,
    const Direction* direction, long long ntot, int c, int stride, TransportInputs inputs, Finish finish, const float* slope_row, double* surface_result) {
  using D = stage_a_rt::DF32<1>;
  *precip = adp_rt::DF32<1>(0);
  if (surface_result) *surface_result = 0;
  if (!ads_tl::tempo_any(wet, nz)) {
    for (int k = 1; k <= nz; ++k) finish(k, qi[k].d[0], nq[k].d[0]);
    return;
  }
  auto widen = [](adp_rt::DF32<1> x) { return stage_a_rt::df_tan<1>(x.v, x.d[0]); };
  auto initial = [&](int k, int row, adp_rt::DF32<1> previous) {
    if (!inputs.rows || !wet[k]) return widen(previous);
    const long long idx = (long long)(k - 1) * stride + c;
    double value = 0;
    for (int j = 0; j < 10; ++j) {
      const int field = j < 2 ? j : j + 2;
      value += inputs.partial(row, j, idx) * direction[(long long)field * ntot + idx];
    }
    return stage_a_rt::df_tan<1>(previous.v, value);
  };
  D depth[TEMPO_NZP], density[TEMPO_NZP], factor[TEMPO_NZP], slope[TEMPO_NZP];
  D mass[TEMPO_NZP], number[TEMPO_NZP], speed[TEMPO_NZP], nspeed[TEMPO_NZP];
  D mtend[TEMPO_NZP], ntend[TEMPO_NZP], flux[TEMPO_NZP], surface(0);
  for (int k = 1; k <= nz; ++k) {
    // The phase-two interface supplies the difference of two interface heights.
    // Keep that direction through the flux divergence, which subtracts adjacent levels.
    depth[k] = stage_a_rt::df_tan<1>(dz[k].v, direction[3 * ntot + (long long)(k - 1) * stride + c]);
    density[k] = initial(k, ICE_RHO, rho[k]); factor[k] = initial(k, ICE_RHOF, rhof[k]);
    slope[k] = widen(ilami[k]); mass[k] = initial(k, ICE_RI, ri[k]); number[k] = initial(k, ICE_NI, ni[k]);
    if (slope_row && ri[k].v > PS(r1)) {
      double tangent = 0;
      for (int j = 0; j < 10; ++j) {
        const int field = j < 2 ? j : j + 2;
        tangent += slope_row[((long long)j * nz + k - 1) * stride]
                 * double(direction[((long long)field * nz + k - 1) * stride + c]);
      }
      slope[k].d[0] = tangent;
    }
    mtend[k] = ntend[k] = D(0);
  }
  speed[nz + 1] = nspeed[nz + 1] = D(0);
  int steps = 1, top = 1;
  frozen_euler::ice_fallspeed(P, C, nz, factor, wet, mass, slope, depth, speed, nspeed, &steps, &top);
  for (int i = 0; i < steps; ++i) {
    frozen_euler::sedimentation<D>(P, C, nz, mass, speed, depth, density, mtend, D(PS(r1)), steps, top, &surface, flux);
    frozen_euler::sedimentation<D>(P, C, nz, number, nspeed, depth, density, ntend, D(PS(r2)), steps, top, nullptr, flux);
  }
  for (int k = 1; k <= nz; ++k) {
    const double mass = (initial(k, ICE_QI, qi[k]) + mtend[k] * C.global_dt).d[0];
    const double number = (initial(k, ICE_NI_AQ, nq[k]) + ntend[k] * C.global_dt).d[0];
    finish(k, mass, number);
    qi[k].d[0] = mass;
    nq[k].d[0] = number;
  }
  *precip = adp_rt::df_tan<1>(surface.v, surface.d[0]);
  if (surface_result) *surface_result = surface.d[0];
}

// Snowfall integrates many cancelling flux increments at a long model step.
// Keep their differentials wide up to the final mixing-ratio update.
template<class Direction>
__device__ __noinline__ void sedi_tl_snow_euler(
    const TempoParams& P, const TempoCtx& C, int nz, adp_rt::DF32<1>* qs,
    const adp_rt::DF32<1>* dz, const adp_rt::DF32<1>* rho, const adp_rt::DF32<1>* rhof,
    const bool* wet, const adp_rt::DF32<1>* rs, const adp_rt::DF32<1>* smob,
    const adp_rt::DF32<1>* smoc, const adp_rt::DF32<1>* boost, const adp_rt::DF32<1>* melting,
    const adp_rt::DF32<1>* rr, const adp_rt::DF32<1>* vtrr, adp_rt::DF32<1>* precip, const Direction* depth_direction, int stride, bool coupled) {
  using D = stage_a_rt::DF32<1>;
  if (!ads_tl::tempo_any(wet, nz)) { *precip = adp_rt::DF32<1>(0); return; }
  auto widen = [](adp_rt::DF32<1> x) { return stage_a_rt::df_tan<1>(x.v, x.d[0]); };
  D depth[TEMPO_NZP], density[TEMPO_NZP], factor[TEMPO_NZP], mass[TEMPO_NZP];
  D moment_b[TEMPO_NZP], moment_c[TEMPO_NZP], speed_boost[TEMPO_NZP], melt[TEMPO_NZP];
  D rain_mass[TEMPO_NZP], rain_speed[TEMPO_NZP], speed[TEMPO_NZP];
  D tendency[TEMPO_NZP], flux[TEMPO_NZP], surface(0);
  for (int k = 1; k <= nz; ++k) {
    depth[k] = stage_a_rt::df_tan<1>(dz[k].v, depth_direction[(long long)(k - 1) * stride]);
    density[k] = widen(rho[k]); factor[k] = widen(rhof[k]);
    mass[k] = widen(rs[k]); moment_b[k] = widen(smob[k]); moment_c[k] = widen(smoc[k]);
    speed_boost[k] = widen(boost[k]); melt[k] = widen(melting[k]);
    rain_mass[k] = widen(rr[k]); rain_speed[k] = widen(vtrr[k]); tendency[k] = D(0);
  }
  speed[nz + 1] = D(0);
  int steps, top;
  frozen_euler::snow_fallspeed(P, C, nz, factor, wet, mass, melt, moment_b, moment_c,
                               rain_mass, rain_speed, depth, speed, speed_boost, &steps, &top);
  for (int i = 0; i < steps; ++i)
    frozen_euler::sedimentation(P, C, nz, mass, speed, depth, density, tendency,
                                D(PS(r1)), steps, top, &surface, flux);
  for (int k = 1; k <= nz; ++k) {
    auto incoming = widen(qs[k]);
    if (coupled && rs[k].v > PS(r1))
      incoming = incoming + widen(rs[k]) / density[k];
    qs[k].d[0] = (incoming + tendency[k] * C.global_dt).d[0];
  }
  *precip = adp_rt::df_tan<1>(surface.v, surface.d[0]);
}

// Accumulate both single-step cloud fluxes before adding the incoming tendencies.
__device__ __noinline__ void sedi_tl_cloud_euler(
    const TempoParams& P, const TempoCtx& C, int nz, SLTangent* qc, SLTangent* ncten,
    const SLTangent* dz, const SLTangent* rho, const SLTangent* rhof, const SLTangent* w,
    const bool* wet, const SLTangent* rc, const SLTangent* nc, const SLTangent* ilamc,
    SLTangent* precip) {
  *precip = SLTangent(0);
  if (!ads_tl::tempo_any(wet, nz)) return;
  using D = stage_a_rt::DF32<1>;
  auto widen = [](SLTangent x) { return stage_a_rt::df_tan<1>(x.v, x.d[0]); };
  D depth[TEMPO_NZP], density[TEMPO_NZP], factor[TEMPO_NZP], wind[TEMPO_NZP], slope[TEMPO_NZP];
  D mass[TEMPO_NZP], number[TEMPO_NZP], speed[TEMPO_NZP]{}, nspeed[TEMPO_NZP]{};
  D mtend[TEMPO_NZP], ntend[TEMPO_NZP], flux[TEMPO_NZP], surface(0);
  for (int k = 1; k <= nz; ++k) {
    depth[k] = widen(dz[k]); density[k] = widen(rho[k]); factor[k] = widen(rhof[k]);
    wind[k] = widen(w[k]); slope[k] = widen(ilamc[k]); mass[k] = widen(rc[k]); number[k] = widen(nc[k]);
    mtend[k] = D(0); ntend[k] = widen(ncten[k]);
  }
  int top = 1;
  frozen_euler::cloud_fallspeed(P, C, nz, factor, wind, wet, mass, number, slope, depth, speed, nspeed, &top);
  frozen_euler::sedimentation<D>(P, C, nz, mass, speed, depth, density, mtend, D(PS(r1)), 1, top, &surface, flux);
  frozen_euler::sedimentation<D>(P, C, nz, number, nspeed, depth, density, ntend, D(PS(r2)), 1, top, nullptr, flux);
  for (int k = 1; k <= nz; ++k) {
    qc[k].d[0] = (widen(qc[k]) + mtend[k] * C.global_dt).d[0];
    ncten[k].d[0] = ntend[k].d[0];
  }
  *precip = adp_rt::df_tan<1>(surface.v, surface.d[0]);
}

extern "C" __global__ void tempo_f32_stage_b_tl(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const float* __restrict__ x_in, const float* __restrict__ xdot_in,
    const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const float* __restrict__ yadot_buf,
    const unsigned short* __restrict__ flags_buf,
    float* __restrict__ ybdot_buf, float* __restrict__ sfcdot_raw_buf) {
  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  const long long ntot = (long long)nz * ncol;
  if (!did_micro[c]) {
    for (int m = 0; m < SFC_NRAW; ++m) sfcdot_raw_buf[(long long)m * ncol + c] = 0.0f;
    return;
  }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  using D1 = adp_rt::DF32<1>;
  ads_tl::TempoWork W;
  D1 dz[TEMPO_NZP], w1d[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP], temp[TEMPO_NZP];
  D1 qr_c[TEMPO_NZP], nr_c[TEMPO_NZP], rr[TEMPO_NZP], nr[TEMPO_NZP], ilamr[TEMPO_NZP], vtrr[TEMPO_NZP];
  D1 qg_c[TEMPO_NZP], rg[TEMPO_NZP], ilamg[TEMPO_NZP];
  D1 qs_c[TEMPO_NZP], rs[TEMPO_NZP], smob[TEMPO_NZP], smoc[TEMPO_NZP], vtboost[TEMPO_NZP], prr_sml_f[TEMPO_NZP];
  D1 qi_c[TEMPO_NZP], ni_c[TEMPO_NZP], ri[TEMPO_NZP], ni[TEMPO_NZP], ilami[TEMPO_NZP];
  D1 qc_c[TEMPO_NZP], ncten[TEMPO_NZP], rc[TEMPO_NZP], nc[TEMPO_NZP], ilamc[TEMPO_NZP];
  bool l_qr[TEMPO_NZP], l_qg[TEMPO_NZP], l_qs[TEMPO_NZP], l_qi[TEMPO_NZP], l_qc[TEMPO_NZP];
  const float nt_c_l = PS(nt_c_l), nt_c_min = PS(nt_c_min);

  #define LD_YA(slot) adp_rt::df_tan<1>(ya_buf[(long long)(slot) * ntot + idx], yadot_buf[(long long)(slot) * ntot + idx])
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    const unsigned short fl = flags_buf[idx];
    dz[k]    = adp_rt::df_tan<1>(x_in[3 * ntot + idx], xdot_in[3 * ntot + idx]);
    w1d[k]   = D1(x_in[2 * ntot + idx]);
    rho[k]   = LD_YA(YA_RHO);   rhof[k]  = LD_YA(YA_RHOF); temp[k]  = LD_YA(YA_TEMP);
    qr_c[k]  = LD_YA(YA_QR_A);  nr_c[k]  = LD_YA(YA_NR_AQ);
    rr[k]    = LD_YA(YA_RR);    nr[k]    = LD_YA(YA_NR);   ilamr[k] = LD_YA(YA_ILAMR);
    qg_c[k]  = LD_YA(YA_QG_A);  rg[k]    = LD_YA(YA_RG);   ilamg[k] = LD_YA(YA_ILAMG);
    qs_c[k]  = LD_YA(YA_QS_A);  rs[k]    = LD_YA(YA_RS);
    smob[k]  = LD_YA(YA_SMOB);  smoc[k]  = LD_YA(YA_SMOC); vtboost[k] = LD_YA(YA_VTBOOST);
    if (carry_rain && C.semi_sedi_flag < 2 && rs[k].v > PS(r1)) {
      smoc[k].v = smoc[k].v / smob[k].v;
      smob[k] = D1(1.0f);
    }
    prr_sml_f[k] = D1((fl & FL_SMLPOS) ? 1.0f : 0.0f);
    qi_c[k]  = LD_YA(YA_QI_A);  ni_c[k]  = LD_YA(YA_NI_AQ);
    ri[k]    = LD_YA(YA_RI);    ni[k]    = LD_YA(YA_NI);   ilami[k] = LD_YA(YA_ILAMI);
    qc_c[k]  = LD_YA(YA_QC_A);  ncten[k] = LD_YA(YA_NCTEN);
    rc[k]    = LD_YA(YA_RC);    nc[k]    = D1((fl & FL_LQCA) ? nt_c_l : nt_c_min); ilamc[k] = LD_YA(YA_ILAMC);
    l_qr[k] = (fl & FL_LQRA) != 0; l_qg[k] = (fl & FL_LQGA) != 0;
    l_qs[k] = (fl & FL_LQSA) != 0; l_qi[k] = (fl & FL_LQIA) != 0; l_qc[k] = (fl & FL_LQCA) != 0;
  }
  #undef LD_YA

  auto finish = [&](int k, double mass, double number) {
    if (ice_result) finish_ice_transport(P, C, ya_buf, yb_buf, ntot,
        (long long)(k - 1) * ncol + c, mass, number, ice_result);
  };
  D1 rain_p(0.0f), graupel_p(0.0f), snow_p(0.0f), ice_p(0.0f), cloud_p(0.0f);
  rain_tangent(P, C, nz, W, qr_c, nr_c, dz, rho, rhof, l_qr, rr, nr, ilamr, vtrr, &rain_p, carry_rain, ice_result ? ice_result + c : nullptr, ncol, xdot_in, c, rain_inputs);
  graupel_tangent(P, C, nz, W, qg_c, dz, rho, rhof, l_qg, rg, ilamg, &graupel_p, carry_rain,
                  graupel_result ? graupel_result + c : nullptr, ncol, graupel_row ? graupel_row + c : nullptr, xdot_in + c);
  if (C.semi_sedi_flag >= 2) {
    sedi_tl_snow(P, C, nz, W, qs_c, dz, rho, rhof, temp, l_qs, rs, smob, smoc, vtboost, prr_sml_f, rr, vtrr, &snow_p);
    sedi_tl_ice(P, C, nz, W, qi_c, ni_c, dz, rho, rhof, l_qi, ri, ni, ilami, &ice_p);
    for (int k = 1; k <= nz; ++k) finish(k, qi_c[k].d[0], ni_c[k].d[0]);
    if (surface_result) surface_result[c] = ice_p.d[0];
  } else {
    sedi_tl_snow_euler(P, C, nz, qs_c, dz, rho, rhof, l_qs, rs, smob, smoc, vtboost, prr_sml_f, rr, vtrr, &snow_p,
                       xdot_in + 3 * ntot + c, ncol, carry_rain);
    sedi_tl_ice_euler(P, C, nz, qi_c, ni_c, dz, rho, rhof, l_qi, ri, ni, ilami, &ice_p,
                      xdot_in, ntot, c, ncol, ice_inputs, finish, ice_slope ? ice_slope + c : nullptr, surface_result ? surface_result + c : nullptr);
  }
  sedi_tl_cloud_euler(P, C, nz, qc_c, ncten, dz, rho, rhof, w1d, l_qc, rc, nc, ilamc, &cloud_p);

  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    ybdot_buf[(long long)YB_QC_B    * ntot + idx] = qc_c[k].d[0];
    ybdot_buf[(long long)YB_NCTEN_B * ntot + idx] = ncten[k].d[0];
    ybdot_buf[(long long)YB_QI_B    * ntot + idx] = ice_result ? 0.0f : qi_c[k].d[0];
    ybdot_buf[(long long)YB_NI_B    * ntot + idx] = ice_result ? 0.0f : ni_c[k].d[0];
    ybdot_buf[(long long)YB_QR_B    * ntot + idx] = qr_c[k].d[0];
    ybdot_buf[(long long)YB_NR_B    * ntot + idx] = nr_c[k].d[0];
    ybdot_buf[(long long)YB_QS_B    * ntot + idx] = qs_c[k].d[0];
    ybdot_buf[(long long)YB_QG_B    * ntot + idx] = qg_c[k].d[0];
    ybdot_buf[(long long)YB_RR_B    * ntot + idx] = rr[k].d[0];
    ybdot_buf[(long long)YB_VTRR_B  * ntot + idx] = vtrr[k].d[0];
  }
  sfcdot_raw_buf[(long long)SFC_RAIN    * ncol + c] = rain_p.d[0];
  sfcdot_raw_buf[(long long)SFC_ICE     * ncol + c] = ice_p.d[0];
  sfcdot_raw_buf[(long long)SFC_SNOW    * ncol + c] = snow_p.d[0];
  sfcdot_raw_buf[(long long)SFC_GRAUPEL * ncol + c] = graupel_p.d[0];
  sfcdot_raw_buf[(long long)SFC_CLOUD   * ncol + c] = cloud_p.d[0];
}

// =========================================================================
// STAGE B AD HELPERS (100% GENERATED — __forceinline__ for zero call overhead!)
// =========================================================================
#define MK_LEAF(val, id) ads_rt::ar_mk((val), (id))

template<class Bar> struct EulerJacobian;
template<> struct EulerJacobian<float> {
  using Dual = adp_rt::DF32<7>;
  __device__ static Dual seed(float x, int i) { return adp_rt::df_seed<7>(x, i); }
};
template<> struct EulerJacobian<double> {
  using Dual = stage_a_rt::DF32<7>;
  __device__ static Dual seed(float x, int i) { return stage_a_rt::df_seed<7>(x, i); }
};
template<class Bar, class Seed, class PrecipSeed> __device__ __forceinline__ void rev_euler_sedi_df7(
    const TempoParams& P, const TempoCtx& C, int nz,
    const float* xr_in, const float* vt_in, const float* dz_in, const float* rho_in,
    float limit, int steps, int ktop_sedi, bool has_precip, float xten_scale,
    Bar* xr_bar, const Seed* dq_bar, PrecipSeed precip_bar,
    Bar* vt_bar, Bar* dz_bar, Bar* rho_bar) {
  using D7 = typename EulerJacobian<Bar>::Dual;
  D7 xr[TEMPO_NZP], vt[TEMPO_NZP], dz[TEMPO_NZP], rho[TEMPO_NZP], xten[TEMPO_NZP], sed_r[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) {
    const int p = k & 1;
    xr[k]   = EulerJacobian<Bar>::seed(xr_in[k], p);
    vt[k]   = EulerJacobian<Bar>::seed(vt_in[k], 2 + p);
    dz[k]   = EulerJacobian<Bar>::seed(dz_in[k], 4 + p);
    rho[k]  = EulerJacobian<Bar>::seed(rho_in[k], 6);
    xten[k] = D7(0.0f);
  }
  D7 p_inc(0.0f);
  if constexpr (sizeof(Bar) == sizeof(float))
    ads_df7::sedimentation(P, C, nz, xr, vt, dz, rho, xten, D7(limit), steps, ktop_sedi, has_precip ? &p_inc : nullptr, sed_r);
  else
    frozen_euler::sedimentation(P, C, nz, xr, vt, dz, rho, xten, D7(limit), steps, ktop_sedi, has_precip ? &p_inc : nullptr, sed_r);
  Bar new_xr_bar[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) new_xr_bar[k] = 0.0f;
  for (int k = 1; k <= nz; ++k) {
    const int p = k & 1, q = p ^ 1;
    const Bar gx = xr_bar[k];
    const Bar gt = (Bar)dq_bar[k] * xten_scale;
    new_xr_bar[k] += gx * xr[k].d[p]     + gt * xten[k].d[p];
    vt_bar[k]     += gx * xr[k].d[2 + p] + gt * xten[k].d[2 + p];
    dz_bar[k]     += gx * xr[k].d[4 + p] + gt * xten[k].d[4 + p];
    rho_bar[k]    += gx * xr[k].d[6]     + gt * xten[k].d[6];
    if (k < nz) {
      new_xr_bar[k + 1] += gx * xr[k].d[q]     + gt * xten[k].d[q];
      vt_bar[k + 1]     += gx * xr[k].d[2 + q] + gt * xten[k].d[2 + q];
      dz_bar[k + 1]     += gx * xr[k].d[4 + q] + gt * xten[k].d[4 + q];
    }
  }
  if (has_precip && precip_bar != 0.0f) {
    new_xr_bar[1] += precip_bar * p_inc.d[1];
    vt_bar[1]     += precip_bar * p_inc.d[3];
    dz_bar[1]     += precip_bar * p_inc.d[5];
  }
  for (int k = 1; k <= nz; ++k) xr_bar[k] = new_xr_bar[k];
}

__device__ __forceinline__ void rev_ice_fallspeed_df3(
    const TempoParams& P, const TempoCtx& C, int nz,
    const float* rhof, const float* ri, const float* ilami, const float* dz,
    double* vtri_bar, double* vtni_bar, double* rhof_bar, double* ilami_bar) {
  const float r1 = PS(r1);
  for (int k = 1; k <= nz; ++k) {
    if (!(ri[k] > r1)) {
      vtri_bar[k + 1] += vtri_bar[k]; vtri_bar[k] = 0.0f;
      vtni_bar[k + 1] += vtni_bar[k]; vtni_bar[k] = 0.0f;
    }
  }
  using D3 = stage_a_rt::DF32<3>;
  for (int k = 1; k <= nz; ++k) {
    if (ri[k] > r1 && (vtri_bar[k] != 0.0f || vtni_bar[k] != 0.0f)) {
      D3 rhof_d[2], ri_d[2], ilami_d[2], dz_d[2], vtri_d[2], vtni_d[2];
      bool lq[2]; lq[1] = true;
      rhof_d[1] = stage_a_rt::df_seed<3>(rhof[k], 0);
      ilami_d[1] = stage_a_rt::df_seed<3>(ilami[k], 1);
      ri_d[1] = D3(ri[k]); dz_d[1] = D3(dz[k]);
      vtri_d[1] = D3(0.0f); vtni_d[1] = D3(0.0f);
      int su = 1, ku = 1;
      frozen_euler::ice_fallspeed(P, C, 1, rhof_d, lq, ri_d, ilami_d, dz_d, vtri_d, vtni_d, &su, &ku);
      rhof_bar[k]  += vtri_bar[k] * vtri_d[1].d[0] + vtni_bar[k] * vtni_d[1].d[0];
      ilami_bar[k] += vtri_bar[k] * vtri_d[1].d[1] + vtni_bar[k] * vtni_d[1].d[1];
    }
  }
}

template<class Acc>
__device__ __forceinline__ void rev_graupel_fallspeed_df3(
    const TempoParams& P, const TempoCtx& C, int nz,
    const float* rhof, const float* rho, const float* rg, const int* idx_bg, const float* ilamg, const float* dz,
    Acc* vtrg_bar, Acc* rhof_bar, Acc* ilamg_bar) {
  const float r1 = PS(r1);
  for (int k = 1; k <= nz; ++k) {
    if (!(rg[k] > r1)) {
      vtrg_bar[k + 1] += vtrg_bar[k]; vtrg_bar[k] = 0.0f;
    }
  }
  for (int k = 1; k <= nz; ++k) {
    if (rg[k] > r1 && vtrg_bar[k] != 0.0f) {
      const auto row = graupel_speed_row(P, C, rhof[k], rg[k], idx_bg[k], ilamg[k], dz[k]);
      rhof_bar[k] += vtrg_bar[k] * row.d[0];
      ilamg_bar[k] += vtrg_bar[k] * row.d[1];
    }
  }
}

template<typename BAR>
__device__ __forceinline__ void rev_rain_fallspeed_df3(
    const TempoParams& P, const TempoCtx& C, int nz,
    const float* rhof, const float* rr, const float* ilamr, const float* dz,
    BAR* vtrr_bar, BAR* vtnr_bar, BAR* rhof_bar, BAR* ilamr_bar) {
  const float r1 = PS(r1);
  for (int k = 1; k <= nz; ++k) {
    if (!(rr[k] > r1)) {
      vtrr_bar[k + 1] += vtrr_bar[k]; vtrr_bar[k] = 0.0f;
      vtnr_bar[k + 1] += vtnr_bar[k]; vtnr_bar[k] = 0.0f;
    }
  }
  for (int k = 1; k <= nz; ++k) {
    if (rr[k] > r1 && (vtrr_bar[k] != 0.0f || vtnr_bar[k] != 0.0f)) {
      const auto jac = rain_fall_jacobian(P, C, rhof[k], rr[k], ilamr[k], dz[k]);
      rhof_bar[k]  += vtrr_bar[k] * jac.mass.d[0] + vtnr_bar[k] * jac.number.d[0];
      ilamr_bar[k] += vtrr_bar[k] * jac.mass.d[1] + vtnr_bar[k] * jac.number.d[1];
    }
  }
}

template<class Acc>
__device__ __forceinline__ void rev_graupel_check_df3(
    const TempoParams& P, const TempoCtx& C, int nz,
    const float* rho, const float* qg_in, const float* dqg_in,
    Acc* rho_bar, Acc* qg_bar, Acc* rg_bar, Acc* ilamg_bar, Acc* dqg_bar, const SLRemapped* next = nullptr) {
  for (int k = 1; k <= nz; ++k) {
    const Acc gq = qg_bar[k], gr = rg_bar[k], gi = ilamg_bar[k];
    rg_bar[k] = 0.0f; ilamg_bar[k] = 0.0f;
    if (gq == 0.0f && gr == 0.0f && gi == 0.0f) {
      qg_bar[k] = 0.0f; dqg_bar[k] = 0.0f;
      continue;
    }
    auto jac = graupel_cell_jacobian(P, C, rho[k], qg_in[k], dqg_in[k]);
    const auto density = adp_rt::df_seed<3>(rho[k], 0);
    jac.q = next_sl_update(C, k, next, jac.q, jac.rg, density);
    rho_bar[k] += gq * jac.q.d[0] + gr * jac.rg.d[0] + gi * jac.slope.d[0];
    qg_bar[k]   = gq * jac.q.d[1] + gr * jac.rg.d[1] + gi * jac.slope.d[1];
    dqg_bar[k] = C.global_dt * qg_bar[k];
  }
}

template<typename BAR>
__device__ __forceinline__ void rev_rain_check(
    const TempoParams& P, const TempoCtx& C, int nz,
    const float* rho, const float* qr_in, const float* nrq_in, const float* dqr_in, const float* dnr_in,
    BAR* rho_bar, BAR* qr_bar, BAR* nrq_bar, BAR* rr_bar, BAR* nr_bar, BAR* ilamr_bar,
    BAR* dqr_bar, BAR* dnr_bar, const SLRemapped* next_mass = nullptr, const SLRemapped* next_number = nullptr) {
  for (int k = 1; k <= nz; ++k) {
    const BAR gq = qr_bar[k], gnq = nrq_bar[k], gr = rr_bar[k], gn = nr_bar[k], gi = ilamr_bar[k];
    rr_bar[k] = 0.0f; nr_bar[k] = 0.0f; ilamr_bar[k] = 0.0f;
    if (gq == 0.0f && gnq == 0.0f && gr == 0.0f && gn == 0.0f && gi == 0.0f) {
      qr_bar[k] = 0.0f; nrq_bar[k] = 0.0f; dqr_bar[k] = 0.0f; dnr_bar[k] = 0.0f;
      continue;
    }
    auto jac = rain_cell_jacobian(P, C, rho[k], qr_in[k], nrq_in[k], dqr_in[k], dnr_in[k]);
    const auto density = adp_rt::df_seed<3>(rho[k], 0);
    jac.q = next_sl_update(C, k, next_mass, jac.q, jac.rr, density);
    jac.number = next_sl_update(C, k, next_number, jac.number, jac.nr, density);
    rho_bar[k] += gq * jac.q.d[0] + gnq * jac.number.d[0] + gr * jac.rr.d[0] + gn * jac.nr.d[0] + gi * jac.ilam.d[0];
    qr_bar[k]   = gq * jac.q.d[1] + gnq * jac.number.d[1] + gr * jac.rr.d[1] + gn * jac.nr.d[1] + gi * jac.ilam.d[1];
    nrq_bar[k]  = gq * jac.q.d[2] + gnq * jac.number.d[2] + gr * jac.rr.d[2] + gn * jac.nr.d[2] + gi * jac.ilam.d[2];
    // Mass and number enter the check through q + tendency * dt. Pull
    // back each updated value once: seeding the two paths independently
    // through the size laws can round their proportional derivatives apart.
    dqr_bar[k]  = C.global_dt * qr_bar[k];
    dnr_bar[k]  = C.global_dt * nrq_bar[k];
  }
}

template<class Acc>
__device__ __forceinline__ void rev_sl_sedi_step(
    const TempoParams& P, const TempoCtx& C, int nz, ads_ad::TempoWork& W,
    const float* xr_in, const float* vt_in, const float* dz_in, const float* rho_in,
    float limit, int steps, bool has_precip,
    Acc* xr_bar, const Acc* dq_bar, float precip_bar,
    Acc* vt_bar, Acc* dz_bar, Acc* rho_bar, SLRemapped* next = nullptr) {
  W.next = next;
  if (next) next->levels = 0;
  MiniTapeCtx& M = g_mt[threadIdx.x];
  M.reset(4 * nz);
  using ARf = ads_rt::ARf;
  ARf xr[TEMPO_NZP], vt[TEMPO_NZP], dz[TEMPO_NZP], rho[TEMPO_NZP], xten[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) {
    xr[k]   = MK_LEAF(xr_in[k],  0 * nz + k);
    dz[k]   = MK_LEAF(dz_in[k],  1 * nz + k);
    rho[k]  = MK_LEAF(rho_in[k], 2 * nz + k);
    vt[k]   = MK_LEAF(vt_in[k],  3 * nz + k);
    xten[k] = ARf(0.0f);
  }
  vt[nz + 1] = ARf(0.0f);
  ARf p_inc(0.0f);
  ads_ad::semilagrangian_sedimentation(P, C, nz, W, dz, rho, xr, xten, vt, steps, ARf(limit), has_precip ? &p_inc : nullptr);
  if (M.ovf) return;
  M.zero_av();
  for (int k = 1; k <= nz; ++k) {
    if (xr[k].i)   M.av_at((unsigned)xr[k].i)   += xr_bar[k];
    if (xten[k].i) M.av_at((unsigned)xten[k].i) += dq_bar[k];
  }
  if (has_precip && p_inc.i) M.av_at((unsigned)p_inc.i) += precip_bar;
  M.sweep_reverse();
  for (int k = 1; k <= nz; ++k) {
    xr_bar[k]   = M.av_at((unsigned)(0 * nz + k));
    dz_bar[k]  += M.av_at((unsigned)(1 * nz + k));
    rho_bar[k] += M.av_at((unsigned)(2 * nz + k));
    vt_bar[k]  += M.av_at((unsigned)(3 * nz + k));
  }
}

#define EUL_CKPT_STRIDE 8
#define EUL_MAX_CKPT 8

// 1a) Cloud passthrough
extern "C" __global__ void tempo_f32_sedi_cloud_pass_ad(
    int nz, int ncol,
    const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ybbar_buf, float* __restrict__ yabar_buf) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long ntot = (long long)nz * ncol;
  if (idx >= ntot) return;
  const int c = (int)(idx % ncol);
  if (!did_micro[c]) return;
  yabar_buf[(long long)YA_QC_A  * ntot + idx] += ybbar_buf[(long long)YB_QC_B    * ntot + idx];
  yabar_buf[(long long)YA_NCTEN * ntot + idx] += ybbar_buf[(long long)YB_NCTEN_B * ntot + idx];
}

// 1b) Compact Active-Cloud sedimentation AD: ZERO-TAPE!
extern "C" __global__ void __launch_bounds__(128) tempo_f32_sedi_cloud_ad(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ active_cols, int n_act,
    const float* __restrict__ x_in,
    const float* __restrict__ ya_buf, const unsigned short* __restrict__ flags_buf,
    const float* __restrict__ ybbar_buf, const float* __restrict__ sfcbar_raw_buf,
    float* __restrict__ yabar_buf, float* __restrict__ xbar_out) {
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_act) return;
  const int c = active_cols[tid];
  const long long ntot = (long long)nz * ncol;

  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const float nt_c_l = PS(nt_c_l), nt_c_min = PS(nt_c_min), r1 = PS(r1);
  bool l_qc[TEMPO_NZP];
  float dz[TEMPO_NZP], w1d[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP], rc[TEMPO_NZP], nc[TEMPO_NZP], ilamc[TEMPO_NZP];
  float vtrc[TEMPO_NZP], vtnc[TEMPO_NZP], qc_bar[TEMPO_NZP], ncten_bar[TEMPO_NZP];
  double dz_bar[TEMPO_NZP], rho_bar[TEMPO_NZP], rc_bar[TEMPO_NZP], nc_bar[TEMPO_NZP], vtrc_bar[TEMPO_NZP], vtnc_bar[TEMPO_NZP];
  for (int k = 1; k <= nz + 1; ++k) { vtrc[k] = vtnc[k] = vtrc_bar[k] = vtnc_bar[k] = 0.0f; }
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    l_qc[k] = (flags_buf[idx] & FL_LQCA) != 0;
    dz[k] = x_in[3 * ntot + idx]; w1d[k] = x_in[2 * ntot + idx];
    rho[k] = ya_buf[(long long)YA_RHO * ntot + idx]; rhof[k] = ya_buf[(long long)YA_RHOF * ntot + idx];
    rc[k] = ya_buf[(long long)YA_RC * ntot + idx]; nc[k] = l_qc[k] ? nt_c_l : nt_c_min;
    ilamc[k] = ya_buf[(long long)YA_ILAMC * ntot + idx];
    qc_bar[k] = ybbar_buf[(long long)YB_QC_B * ntot + idx];
    ncten_bar[k] = ybbar_buf[(long long)YB_NCTEN_B * ntot + idx];
    dz_bar[k] = rho_bar[k] = rc_bar[k] = nc_bar[k] = 0.0f;
  }
  int ktop_sedi = 1;
  ads_f::cloud_fallspeed(P, C, nz, rhof, w1d, l_qc, rc, nc, ilamc, dz, vtrc, vtnc, &ktop_sedi);
  rev_euler_sedi_df7(P, C, nz, nc, vtnc, dz, rho, PS(r2), 1, ktop_sedi, false, 1.0f, nc_bar, ncten_bar, 0.0f, vtnc_bar, dz_bar, rho_bar);
  rev_euler_sedi_df7(P, C, nz, rc, vtrc, dz, rho, r1, 1, ktop_sedi, true, C.global_dt, rc_bar, qc_bar, sfcbar_raw_buf[(long long)SFC_CLOUD * ncol + c], vtrc_bar, dz_bar, rho_bar);

  using D3 = stage_a_rt::DF32<3>;
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    xbar_out[3 * ntot + idx]                    += dz_bar[k];
    yabar_buf[(long long)YA_RHO * ntot + idx]   += rho_bar[k];
    yabar_buf[(long long)YA_RC  * ntot + idx]   += rc_bar[k];
    if (k <= ktop_sedi && rc[k] > r1 && w1d[k] < 0.1f && (vtrc_bar[k] != 0.0f || vtnc_bar[k] != 0.0f)) {
      D3 rhof_d[2], w_d[2], rc_d[2], nc_d[2], ilamc_d[2], dz_d[2], vtrc_d[2], vtnc_d[2];
      bool lq[2]; lq[1] = true;
      rhof_d[1] = stage_a_rt::df_seed<3>(rhof[k], 0);
      ilamc_d[1] = stage_a_rt::df_seed<3>(ilamc[k], 1);
      w_d[1] = D3(w1d[k]); rc_d[1] = D3(rc[k]); nc_d[1] = D3(nc[k]); dz_d[1] = D3(dz[k]);
      vtrc_d[1] = D3(0.0f); vtnc_d[1] = D3(0.0f);
      int ku = 1;
      frozen_euler::cloud_fallspeed(P, C, 1, rhof_d, w_d, lq, rc_d, nc_d, ilamc_d, dz_d, vtrc_d, vtnc_d, &ku);
      yabar_buf[(long long)YA_RHOF  * ntot + idx] += vtrc_bar[k] * vtrc_d[1].d[0] + vtnc_bar[k] * vtnc_d[1].d[0];
      yabar_buf[(long long)YA_ILAMC * ntot + idx] += vtrc_bar[k] * vtrc_d[1].d[1] + vtnc_bar[k] * vtnc_d[1].d[1];
    }
  }
}

// 2) Ice sedimentation AD: 100% ZERO-TAPE inlined 2-color DF32<7> (sorted by substeps)!
extern "C" __global__ void __launch_bounds__(128) tempo_f32_sedi_ice_ad(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ active_cols, int n_act,
    const float* __restrict__ x_in, const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const unsigned short* __restrict__ flags_buf,
    const float* __restrict__ ybbar_buf, const float* __restrict__ sfcbar_raw_buf,
    float* __restrict__ yabar_buf, float* __restrict__ xbar_out) {
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_act) return;
  const int c = active_cols[tid];
  if (!did_micro[c]) return;
  const long long ntot = (long long)nz * ncol;
  bool any_qi = false;
  bool l_qi[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    l_qi[k] = (flags_buf[idx] & FL_LQIA) != 0;
    if (l_qi[k]) any_qi = true;
    if (C.semi_sedi_flag >= 2 || !ice_inputs.rows || !l_qi[k]) {
      yabar_buf[(long long)YA_QI_A  * ntot + idx] += ybbar_buf[(long long)YB_QI_B * ntot + idx];
      yabar_buf[(long long)YA_NI_AQ * ntot + idx] += ybbar_buf[(long long)YB_NI_B * ntot + idx];
    }
  }
  if (!any_qi) return;

  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  float dz[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP], ri[TEMPO_NZP], ni[TEMPO_NZP], ilami[TEMPO_NZP];
  float vtri[TEMPO_NZP], vtni[TEMPO_NZP];
  double qi_bar[TEMPO_NZP], ni_bar_q[TEMPO_NZP];
  double dz_bar[TEMPO_NZP], rho_bar[TEMPO_NZP], rhof_bar[TEMPO_NZP], ilami_bar[TEMPO_NZP];
  double ri_bar[TEMPO_NZP], ni_bar[TEMPO_NZP], vtri_bar[TEMPO_NZP], vtni_bar[TEMPO_NZP];
  for (int k = 1; k <= nz + 1; ++k) { vtri[k] = vtni[k] = vtri_bar[k] = vtni_bar[k] = 0.0f; }
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    dz[k] = x_in[3 * ntot + idx]; rho[k] = ya_buf[(long long)YA_RHO * ntot + idx];
    rhof[k] = ya_buf[(long long)YA_RHOF * ntot + idx];
    ri[k] = ya_buf[(long long)YA_RI * ntot + idx]; ni[k] = ya_buf[(long long)YA_NI * ntot + idx];
    ilami[k] = ya_buf[(long long)YA_ILAMI * ntot + idx];
    qi_bar[k] = ybbar_buf[(long long)YB_QI_B * ntot + idx];
    ni_bar_q[k] = ybbar_buf[(long long)YB_NI_B * ntot + idx];
    dz_bar[k] = rho_bar[k] = rhof_bar[k] = ilami_bar[k] = ri_bar[k] = ni_bar[k] = 0.0f;
  }
  int ktop_sedi = 1, substeps_sedi = 1;
  ads_f::ice_fallspeed(P, C, nz, rhof, l_qi, ri, ilami, dz, vtri, vtni, &substeps_sedi, &ktop_sedi);

  float ri_ck[EUL_MAX_CKPT][TEMPO_NZP], ni_ck[EUL_MAX_CKPT][TEMPO_NZP];
  float ri_w[TEMPO_NZP], ni_w[TEMPO_NZP], sed_r[TEMPO_NZP], d_unused[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) { ri_w[k] = ri[k]; ni_w[k] = ni[k]; d_unused[k] = 0.0f; }
  float p_un = 0.0f;
  for (int n = 0; n < substeps_sedi; ++n) {
    if ((n % EUL_CKPT_STRIDE) == 0 && (n / EUL_CKPT_STRIDE) < EUL_MAX_CKPT) {
      int bi = n / EUL_CKPT_STRIDE;
      for (int k = 1; k <= nz; ++k) { ri_ck[bi][k] = ri_w[k]; ni_ck[bi][k] = ni_w[k]; }
    }
    ads_f::sedimentation(P, C, nz, ri_w, vtri, dz, rho, d_unused, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
    ads_f::sedimentation(P, C, nz, ni_w, vtni, dz, rho, d_unused, PS(r2), substeps_sedi, ktop_sedi, nullptr, sed_r);
  }
  const double ice_pbar = sfcbar_raw_buf[(long long)SFC_ICE * ncol + c] + (surface_seed ? surface_seed[c] : 0.0);
  float ri_seg[EUL_CKPT_STRIDE][TEMPO_NZP], ni_seg[EUL_CKPT_STRIDE][TEMPO_NZP];
  for (int b_end = substeps_sedi; b_end > 0; ) {
    int bi = (b_end - 1) / EUL_CKPT_STRIDE;
    int use_bi = (bi < EUL_MAX_CKPT) ? bi : (EUL_MAX_CKPT - 1);
    int b_start = use_bi * EUL_CKPT_STRIDE;
    for (int k = 1; k <= nz; ++k) { ri_w[k] = ri_ck[use_bi][k]; ni_w[k] = ni_ck[use_bi][k]; }
    int seg_start = (b_end - b_start > EUL_CKPT_STRIDE) ? (b_end - EUL_CKPT_STRIDE) : b_start;
    for (int n = b_start; n < seg_start; ++n) {
      ads_f::sedimentation(P, C, nz, ri_w, vtri, dz, rho, d_unused, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
      ads_f::sedimentation(P, C, nz, ni_w, vtni, dz, rho, d_unused, PS(r2), substeps_sedi, ktop_sedi, nullptr, sed_r);
    }
    int seg_len = b_end - seg_start;
    for (int s = 0; s < seg_len; ++s) {
      for (int k = 1; k <= nz; ++k) { ri_seg[s][k] = ri_w[k]; ni_seg[s][k] = ni_w[k]; }
      ads_f::sedimentation(P, C, nz, ri_w, vtri, dz, rho, d_unused, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
      ads_f::sedimentation(P, C, nz, ni_w, vtni, dz, rho, d_unused, PS(r2), substeps_sedi, ktop_sedi, nullptr, sed_r);
    }
    for (int s = seg_len - 1; s >= 0; --s) {
      rev_euler_sedi_df7(P, C, nz, ni_seg[s], vtni, dz, rho, PS(r2), substeps_sedi, ktop_sedi, false, C.global_dt, ni_bar, ni_bar_q, 0.0f, vtni_bar, dz_bar, rho_bar);
      rev_euler_sedi_df7(P, C, nz, ri_seg[s], vtri, dz, rho, PS(r1), substeps_sedi, ktop_sedi, true,  C.global_dt, ri_bar, qi_bar, ice_pbar, vtri_bar, dz_bar, rho_bar);
    }
    b_end = seg_start;
  }
  rev_ice_fallspeed_df3(P, C, nz, rhof, ri, ilami, dz, vtri_bar, vtni_bar, rhof_bar, ilami_bar);
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    xbar_out[3 * ntot + idx]                    += dz_bar[k];
    if (C.semi_sedi_flag < 2 && ice_inputs.rows && l_qi[k]) {
      for (int j = 0; j < 10; ++j) {
        const int field = j < 2 ? j : j + 2;
        const double bar = ice_inputs.partial(ICE_QI, j, idx) * qi_bar[k]
                         + ice_inputs.partial(ICE_NI_AQ, j, idx) * ni_bar_q[k]
                         + ice_inputs.partial(ICE_RI, j, idx) * ri_bar[k]
                         + ice_inputs.partial(ICE_NI, j, idx) * ni_bar[k]
                         + ice_inputs.partial(ICE_RHO, j, idx) * rho_bar[k]
                         + ice_inputs.partial(ICE_RHOF, j, idx) * rhof_bar[k];
        xbar_out[(long long)field * ntot + idx] += bar;
      }
    } else {
      yabar_buf[(long long)YA_RHO   * ntot + idx] += rho_bar[k];
      yabar_buf[(long long)YA_RHOF  * ntot + idx] += rhof_bar[k];
      yabar_buf[(long long)YA_RI    * ntot + idx] += ri_bar[k];
      yabar_buf[(long long)YA_NI    * ntot + idx] += ni_bar[k];
    }
    yabar_buf[(long long)YA_ILAMI * ntot + idx] += ilami_bar[k];
  }
}

// The snow tangent consumes the mass and speed from the dual rain calculation.
// Near a depleted layer the scalar replay may cross a different rain limit.
// Reuse the same compiled rain routine to checkpoint the snow inputs.
extern "C" __global__ void tempo_f32_snow_rain_state(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const unsigned char* __restrict__ any_rain, const unsigned char* __restrict__ snow_steps,
    const float* __restrict__ x_in, const float* __restrict__ ya_buf,
    const unsigned short* __restrict__ flags, float* __restrict__ snow_rain) {
  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol || !any_rain[c] || !snow_steps[c]) return;
  const long long ntot = (long long)nz * ncol;
  bool uses_rain = false;
  for (int k = 0; k < nz; ++k) {
    if (flags[(long long)k * ncol + c] & FL_SMLPOS) { uses_rain = true; break; }
  }
  if (!uses_rain) return;
  using D = adp_rt::DF32<1>;
  D q[TEMPO_NZP], number[TEMPO_NZP], dz[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP];
  D rr[TEMPO_NZP], nr[TEMPO_NZP], ilam[TEMPO_NZP], vtrr[TEMPO_NZP], precip;
  bool wet[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    q[k] = D(ya_buf[YA_QR_A * ntot + idx]); number[k] = D(ya_buf[YA_NR_AQ * ntot + idx]);
    rr[k] = D(ya_buf[YA_RR * ntot + idx]); nr[k] = D(ya_buf[YA_NR * ntot + idx]);
    ilam[k] = D(ya_buf[YA_ILAMR * ntot + idx]);
    rho[k] = D(ya_buf[YA_RHO * ntot + idx]); rhof[k] = D(ya_buf[YA_RHOF * ntot + idx]);
    dz[k] = D(x_in[3 * ntot + idx]); wet[k] = (flags[idx] & FL_LQRA) != 0;
  }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  ads_tl::TempoWork W;
  rain_tangent(P, C, nz, W, q, number, dz, rho, rhof, wet, rr, nr, ilam, vtrr, &precip, true);
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    snow_rain[idx] = rr[k].v; snow_rain[ntot + idx] = vtrr[k].v;
  }
}

// 3) Snow sedimentation AD: 100% ZERO-TAPE inlined 2-color DF32<7> + pointwise snow_fallspeed (sorted by substeps)!
extern "C" __global__ void __launch_bounds__(128) tempo_f32_sedi_snow_ad(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ active_cols, int n_act,
    const float* __restrict__ x_in, const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const float* __restrict__ snow_rain,
    const unsigned short* __restrict__ flags_buf,
    float* __restrict__ ybbar_buf, const float* __restrict__ sfcbar_raw_buf,
    float* __restrict__ yabar_buf, float* __restrict__ xbar_out) {
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_act) return;
  const int c = active_cols[tid];
  if (!did_micro[c]) return;
  const long long ntot = (long long)nz * ncol;
  bool any_qs = false;
  bool l_qs[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    l_qs[k] = (flags_buf[idx] & FL_LQSA) != 0;
    if (l_qs[k]) any_qs = true;
    yabar_buf[(long long)YA_QS_A * ntot + idx] += ybbar_buf[(long long)YB_QS_B * ntot + idx];
    ybbar_buf[(long long)YB_RR_B   * ntot + idx] = 0.0f;
    ybbar_buf[(long long)YB_VTRR_B * ntot + idx] = 0.0f;
  }
  if (!any_qs) return;

  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  float dz[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP], rs[TEMPO_NZP];
  float smob[TEMPO_NZP], smoc[TEMPO_NZP], vtboost[TEMPO_NZP], prr_sml_f[TEMPO_NZP], rr_b[TEMPO_NZP], vtrr_b[TEMPO_NZP];
  float vtrs[TEMPO_NZP], qs_bar[TEMPO_NZP];
  double dz_bar[TEMPO_NZP], rho_bar[TEMPO_NZP], rs_bar[TEMPO_NZP], vtrs_bar[TEMPO_NZP];
  for (int k = 1; k <= nz + 1; ++k) { vtrs[k] = vtrs_bar[k] = 0.0f; }
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    const unsigned short fl = flags_buf[idx];
    dz[k] = x_in[3 * ntot + idx]; rho[k] = ya_buf[(long long)YA_RHO * ntot + idx];
    rhof[k] = ya_buf[(long long)YA_RHOF * ntot + idx]; rs[k] = ya_buf[(long long)YA_RS * ntot + idx];
    smob[k] = ya_buf[(long long)YA_SMOB * ntot + idx]; smoc[k] = ya_buf[(long long)YA_SMOC * ntot + idx];
    vtboost[k] = ya_buf[(long long)YA_VTBOOST * ntot + idx];
    prr_sml_f[k] = (fl & FL_SMLPOS) ? 1.0f : 0.0f;
    rr_b[k] = snow_rain[idx];
    vtrr_b[k] = snow_rain[ntot + idx];
    qs_bar[k] = ybbar_buf[(long long)YB_QS_B * ntot + idx];
    dz_bar[k] = rho_bar[k] = rs_bar[k] = 0.0f;
  }
  int ktop_sedi = 1, substeps_sedi = 1;
  ads_f::snow_fallspeed(P, C, nz, rhof, l_qs, rs, prr_sml_f, smob, smoc, rr_b, vtrr_b, dz, vtrs, vtboost, &substeps_sedi, &ktop_sedi);

  float rs_ck[EUL_MAX_CKPT][TEMPO_NZP], rs_w[TEMPO_NZP], sed_r[TEMPO_NZP], d_unused[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) { rs_w[k] = rs[k]; d_unused[k] = 0.0f; }
  float p_un = 0.0f;
  for (int n = 0; n < substeps_sedi; ++n) {
    if ((n % EUL_CKPT_STRIDE) == 0 && (n / EUL_CKPT_STRIDE) < EUL_MAX_CKPT) {
      int bi = n / EUL_CKPT_STRIDE;
      for (int k = 1; k <= nz; ++k) rs_ck[bi][k] = rs_w[k];
    }
    ads_f::sedimentation(P, C, nz, rs_w, vtrs, dz, rho, d_unused, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
  }
  const float snow_pbar = sfcbar_raw_buf[(long long)SFC_SNOW * ncol + c];
  float rs_seg[EUL_CKPT_STRIDE][TEMPO_NZP];
  for (int b_end = substeps_sedi; b_end > 0; ) {
    int bi = (b_end - 1) / EUL_CKPT_STRIDE;
    int use_bi = (bi < EUL_MAX_CKPT) ? bi : (EUL_MAX_CKPT - 1);
    int b_start = use_bi * EUL_CKPT_STRIDE;
    for (int k = 1; k <= nz; ++k) rs_w[k] = rs_ck[use_bi][k];
    int seg_start = (b_end - b_start > EUL_CKPT_STRIDE) ? (b_end - EUL_CKPT_STRIDE) : b_start;
    for (int n = b_start; n < seg_start; ++n) {
      ads_f::sedimentation(P, C, nz, rs_w, vtrs, dz, rho, d_unused, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
    }
    int seg_len = b_end - seg_start;
    for (int s = 0; s < seg_len; ++s) {
      for (int k = 1; k <= nz; ++k) rs_seg[s][k] = rs_w[k];
      ads_f::sedimentation(P, C, nz, rs_w, vtrs, dz, rho, d_unused, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
    }
    for (int s = seg_len - 1; s >= 0; --s) {
      rev_euler_sedi_df7(P, C, nz, rs_seg[s], vtrs, dz, rho, PS(r1), substeps_sedi, ktop_sedi, true, C.global_dt, rs_bar, qs_bar, snow_pbar, vtrs_bar, dz_bar, rho_bar);
    }
    b_end = seg_start;
  }

  const float r1 = PS(r1);
  for (int k = 1; k <= nz; ++k) {
    if (!(rs[k] > r1)) {
      vtrs_bar[k + 1] += vtrs_bar[k];
      vtrs_bar[k] = 0.0f;
    }
  }
  using D7 = stage_a_rt::DF32<7>;
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    xbar_out[3 * ntot + idx]                    += dz_bar[k];
    if (carry_rain && C.semi_sedi_flag < 2 && rs[k] > r1) {
      const auto incoming = stage_a_rt::df_seed<2>(rs[k], 0) / stage_a_rt::df_seed<2>(rho[k], 1);
      rs_bar[k] += qs_bar[k] * incoming.d[0];
      rho_bar[k] += qs_bar[k] * incoming.d[1];
    }
    yabar_buf[(long long)YA_RHO * ntot + idx]   += rho_bar[k];
    const double gv = vtrs_bar[k];
    if (rs[k] > r1 && gv != 0.0f) {
      D7 rhof_d[2], rs_d[2], smob_d[2], smoc_d[2], vtb_d[2], rrb_d[2], vtrrb_d[2], psml_d[2], dz_d[2], vtrs_d[2];
      bool lq[2]; lq[1] = true;
      rhof_d[1]  = stage_a_rt::df_seed<7>(rhof[k],    0);
      rs_d[1]    = stage_a_rt::df_seed<7>(rs[k],      1);
      smob_d[1]  = stage_a_rt::df_seed<7>(smob[k],    2);
      smoc_d[1]  = stage_a_rt::df_seed<7>(smoc[k],    3);
      if (carry_rain && C.semi_sedi_flag < 2) {
        smoc_d[1] = stage_a_rt::df_seed<7>(smoc[k] / smob[k], 3);
        smob_d[1] = D7(1.0f);
      }
      vtb_d[1]   = stage_a_rt::df_seed<7>(vtboost[k], 4);
      rrb_d[1]   = stage_a_rt::df_seed<7>(rr_b[k],    5);
      vtrrb_d[1] = stage_a_rt::df_seed<7>(vtrr_b[k],  6);
      psml_d[1]  = D7(prr_sml_f[k]); dz_d[1] = D7(dz[k]); vtrs_d[1] = D7(0.0f);
      frozen_euler::snow_fallspeed(P, C, 1, rhof_d, lq, rs_d, psml_d, smob_d, smoc_d, rrb_d, vtrrb_d, dz_d, vtrs_d, vtb_d, nullptr, nullptr);
      yabar_buf[(long long)YA_RHOF    * ntot + idx] += gv * vtrs_d[1].d[0];
      rs_bar[k] += gv * vtrs_d[1].d[1];
      yabar_buf[(long long)YA_SMOB    * ntot + idx] += gv * vtrs_d[1].d[2];
      yabar_buf[(long long)YA_SMOC    * ntot + idx] += gv * vtrs_d[1].d[3];
      yabar_buf[(long long)YA_VTBOOST * ntot + idx] += gv * vtrs_d[1].d[4];
      ybbar_buf[(long long)YB_RR_B    * ntot + idx]  = gv * vtrs_d[1].d[5];
      ybbar_buf[(long long)YB_VTRR_B  * ntot + idx]  = gv * vtrs_d[1].d[6];
    }
    yabar_buf[(long long)YA_RS * ntot + idx] += rs_bar[k];
  }
}

// The sub-step depth of the scratch (max_sub) is sized by the launcher from the deepest column
// the forward run recorded (col_sub_g / col_sub_r). A column whose tape or depth still does not
// fit returns before any global write and is marked in col_retry; the launcher reruns only those
// columns with a larger tape, so every column is completed.
__device__ __forceinline__ long long sl_ck_idx(int max_sub, int tid, int nslots, int nz1, int slot, int s, int k) {
  const long long warp = (long long)(tid >> 5);
  const int lane = tid & 31;
  return (((warp * (long long)nslots + slot) * max_sub + s) * nz1 + (k - 1)) * 32LL + lane;
}

// Rebuild the substep checkpoints with the primal evaluated by the
// tangent's remap. Near depletion a different last bit changes later fall
// speeds and the next substep's donor cells.
template<class D, class Work>
__device__ __noinline__ void replay_sl_remap(
    const TempoParams& P, const TempoCtx& C, int nz, Work& W,
    const float* dz, const float* rho, float* xr, float* xten, const float* vt,
    int steps, float limit, float* precip) {
  D depth[TEMPO_NZP], density[TEMPO_NZP], mass[TEMPO_NZP];
  D tendency[TEMPO_NZP], speed[TEMPO_NZP], surface(precip ? *precip : 0.0f);
  for (int k = 1; k <= nz; ++k) {
    depth[k] = D(dz[k]);
    density[k] = D(rho[k]);
    mass[k] = D(xr[k]);
    tendency[k] = D(xten[k]);
    speed[k] = D(vt[k]);
  }
  speed[nz + 1] = D(vt[nz + 1]);
  rain_graupel_remap(P, C, nz, W, depth, density, mass, tendency, speed, steps, D(limit), precip ? &surface : nullptr);
  for (int k = 1; k <= nz; ++k) {
    xr[k] = mass[k].v;
    xten[k] = tendency[k].v;
  }
  if (precip) *precip = surface.v;
}

// Reconstruct the check on the same generated cell Jacobian as the tangent.
__device__ __noinline__ void replay_graupel_check(const TempoParams& P, const TempoCtx& C,
    int nz, const float* rho, bool* wet, float* qg, float* rg,
    const float* dqg, float* ilamg) {
  for (int k = 1; k <= nz; ++k) {
    const auto jac = graupel_cell_jacobian(P, C, rho[k], qg[k], dqg[k]);
    qg[k] = jac.q.v; rg[k] = jac.rg.v; ilamg[k] = jac.slope.v; wet[k] = jac.wet;
  }
}

// 4a) Dedicated Graupel SL AD kernel: substeps==1 ZERO-sl_ck fast path + packed 1-word ARf (sorted by substeps)!
extern "C" __global__ void __launch_bounds__(SEDI_BLOCK) tempo_f32_sedi_graupel_sl_ad(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ active_cols, int i0, int nchunk,
    const float* __restrict__ x_in, const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const unsigned short* __restrict__ flags_buf,
    const float* __restrict__ ybbar_buf, const float* __restrict__ sfcbar_raw_buf,
    float* __restrict__ yabar_buf, float* __restrict__ xbar_out,
    float* __restrict__ sl_ck,
    unsigned* __restrict__ tag_buf, float* __restrict__ p_buf, double* __restrict__ av_buf,
    int slab_ops, int slab_p, int slab_av, int sl_max_sub,
    int* __restrict__ col_retry, int* __restrict__ ovf_flag) {
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= nchunk) return;
  const int c = active_cols[i0 + tid];
  if (!did_micro[c]) return;
  const long long ntot = (long long)nz * ncol;
  bool any_qg = false;
  bool l_qg[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    l_qg[k] = (flags_buf[idx] & FL_LQGA) != 0;
    if (l_qg[k]) any_qg = true;
  }
  if (!any_qg) {
    for (int k = 1; k <= nz; ++k) {
      const long long idx = (long long)(k - 1) * ncol + c;
      yabar_buf[(long long)YA_QG_A * ntot + idx] += ybbar_buf[(long long)YB_QG_B * ntot + idx];
    }
    return;
  }

  g_mt[threadIdx.x].bind(tag_buf, p_buf, av_buf, slab_ops, slab_p, slab_av, tid);
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const int nz1 = nz + 1;
  float dz[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP];
  float qg_c[TEMPO_NZP], rg[TEMPO_NZP], ilamg[TEMPO_NZP], vtrg[TEMPO_NZP], vtng[TEMPO_NZP];
  int idx_bg[TEMPO_NZP];
  double dz_bar[TEMPO_NZP], rho_bar[TEMPO_NZP], rhof_bar[TEMPO_NZP];
  double qg_bar[TEMPO_NZP], rg_bar[TEMPO_NZP], ilamg_bar[TEMPO_NZP], vtrg_bar[TEMPO_NZP];
  for (int k = 1; k <= nz1; ++k) { vtrg[k] = vtng[k] = vtrg_bar[k] = 0.0f; idx_bg[k] = PI(idx_bg1); }
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    dz[k] = x_in[3 * ntot + idx]; rho[k] = ya_buf[(long long)YA_RHO * ntot + idx];
    rhof[k] = ya_buf[(long long)YA_RHOF * ntot + idx];
    qg_c[k] = ya_buf[(long long)YA_QG_A * ntot + idx];
    rg[k] = ya_buf[(long long)YA_RG * ntot + idx]; ilamg[k] = ya_buf[(long long)YA_ILAMG * ntot + idx];
    qg_bar[k] = graupel_seed ? graupel_seed[idx] * final_graupel_partial(P, C, rho[k], qg_final[idx])
                             : ybbar_buf[(long long)YB_QG_B * ntot + idx];
    dz_bar[k] = rho_bar[k] = rhof_bar[k] = rg_bar[k] = ilamg_bar[k] = 0.0f;
  }

  float rb[TEMPO_NZP];
  int ktop_sedi = 1, substeps_sedi = 1;
  float semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f;
  graupel_sl_speed(P, C, nz, rhof, rg, idx_bg, ilamg, dz, vtrg, &substeps_sedi, &ktop_sedi);
  substeps_sedi = ads_f::imax((int)(substeps_sedi / semi_sedi_factor) + 1, 1);
  if (substeps_sedi > sl_max_sub) { atomicMax(ovf_flag, 1000000 + substeps_sedi); col_retry[c] = 1; return; }

  const float gp_bar = sfcbar_raw_buf[(long long)SFC_GRAUPEL * ncol + c];
  ads_ad::TempoWork Wa;

  SLRemapped next_mass;
  next_mass.levels = 0;
  if (substeps_sedi == 1) {
    // ZERO-sl_ck fast path!
    float rg_w[TEMPO_NZP], dqg_s[TEMPO_NZP];
    double dqg_bar[TEMPO_NZP];
    {
      rain_tl::TempoWork Wf;
      for (int k = 1; k <= nz; ++k) { rg_w[k] = rg[k]; dqg_s[k] = 0.0f; }
      float p_un = 0.0f;
      replay_sl_remap<rain_rt::DF32<1>>(P, C, nz, Wf, dz, rho, rg_w, dqg_s, vtrg, 1, PS(r1), &p_un);
    }
    rev_graupel_check_df3(P, C, nz, rho, qg_c, dqg_s, rho_bar, qg_bar, rg_bar, ilamg_bar, dqg_bar);
    rev_sl_sedi_step(P, C, nz, Wa, rg, vtrg, dz, rho, PS(r1), 1, true, rg_bar, dqg_bar, gp_bar, vtrg_bar, dz_bar, rho_bar, carry_rain ? &next_mass : nullptr);
    if (g_mt[threadIdx.x].ovf) { atomicMax(ovf_flag, g_mt[threadIdx.x].n); col_retry[c] = 1; return; }
    rev_graupel_fallspeed_df3(P, C, nz, rhof, rho, rg, idx_bg, ilamg, dz, vtrg_bar, rhof_bar, ilamg_bar);
  } else {
    float rg_init[TEMPO_NZP], ilamg_init[TEMPO_NZP];
    for (int k = 1; k <= nz; ++k) { rg_init[k] = rg[k]; ilamg_init[k] = ilamg[k]; }
    {
      rain_tl::TempoWork Wf;
      float dqg_s[TEMPO_NZP];
      float p_un = 0.0f;
      for (int s = 0; s < substeps_sedi; ++s) {
        for (int k = 1; k <= nz; ++k) {
          sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 0, s, k)] = qg_c[k];
          sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 1, s, k)] = rg[k];
          dqg_s[k] = 0.0f;
        }
        for (int k = 1; k <= nz1; ++k) sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 3, s, k)] = vtrg[k];
        replay_sl_remap<rain_rt::DF32<1>>(P, C, nz, Wf, dz, rho, rg, dqg_s, vtrg, substeps_sedi, PS(r1), &p_un);
        for (int k = 1; k <= nz; ++k) {
          sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 2, s, k)] = dqg_s[k];
        }
        replay_graupel_check(P, C, nz, rho, l_qg, qg_c, rg, dqg_s, ilamg);
        for (int k = 1; k <= nz; ++k) {
          sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 4, s, k)] = rg[k];
          sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 5, s, k)] = ilamg[k];
        }
        if (s + 1 < substeps_sedi) {
          for (int k = 1; k <= nz1; ++k) { vtrg[k] = 0.0f; vtng[k] = 0.0f; }
          graupel_sl_speed(P, C, nz, rhof, rg, idx_bg, ilamg, dz, vtrg, nullptr, nullptr);
        }
      }
    }
    float qg_s[TEMPO_NZP], rg_s[TEMPO_NZP], dqg_s[TEMPO_NZP], vtrg_s[TEMPO_NZP];
    double dqg_bar[TEMPO_NZP];
    for (int s = substeps_sedi - 1; s >= 0; --s) {
      if (s + 1 < substeps_sedi) {
        for (int k = 1; k <= nz; ++k) {
          rg_s[k]  = sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 4, s, k)];
          ilamg[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 5, s, k)];
        }
        rev_graupel_fallspeed_df3(P, C, nz, rhof, rho, rg_s, idx_bg, ilamg, dz, vtrg_bar, rhof_bar, ilamg_bar);
        for (int k = 1; k <= nz1; ++k) vtrg_bar[k] = 0.0f;
      }
      for (int k = 1; k <= nz; ++k) {
        qg_s[k]  = sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 0, s, k)];
        rg_s[k]  = sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 1, s, k)];
        dqg_s[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 2, s, k)];
      }
      for (int k = 1; k <= nz1; ++k) vtrg_s[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 3, s, k)];
      rev_graupel_check_df3(P, C, nz, rho, qg_s, dqg_s, rho_bar, qg_bar, rg_bar, ilamg_bar, dqg_bar, &next_mass);
      rev_sl_sedi_step(P, C, nz, Wa, rg_s, vtrg_s, dz, rho, PS(r1), substeps_sedi, true, rg_bar, dqg_bar, gp_bar, vtrg_bar, dz_bar, rho_bar, (s || carry_rain) ? &next_mass : nullptr);
      if (g_mt[threadIdx.x].ovf) { atomicMax(ovf_flag, g_mt[threadIdx.x].n); col_retry[c] = 1; return; }
    }
    rev_graupel_fallspeed_df3(P, C, nz, rhof, rho, rg_init, idx_bg, ilamg_init, dz, vtrg_bar, rhof_bar, ilamg_bar);
  }

  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    if (carry_rain) {
      const float mass = ya_buf[YA_RG * ntot + idx];
      if ((flags_buf[idx] & FL_LQGA) && mass > PS(r1)) {
        rg_bar[k] += ilamg_bar[k] * initial_graupel_slope_partial(P, mass);
        ilamg_bar[k] = 0;
      }
      restore_sl_input<rain_rt::DF32<3>>(C, k, (flags_buf[idx] & FL_LQGA) != 0, rho[k], rho_bar[k], next_mass,
                       qg_bar[k], ya_buf[YA_RG * ntot + idx], rg_bar[k]);
    }
    xbar_out[3 * ntot + idx]                    += dz_bar[k];
    yabar_buf[(long long)YA_RHO   * ntot + idx] += rho_bar[k];
    yabar_buf[(long long)YA_RHOF  * ntot + idx] += rhof_bar[k];
    yabar_buf[(long long)YA_QG_A  * ntot + idx] += qg_bar[k];
    if (graupel_row && (flags_buf[idx] & FL_LQGA)) {
      for (int j = 0; j < 10; ++j) {
        const int field = j < 2 ? j : j + 2;
        xbar_out[field * ntot + idx] += graupel_row[j * ntot + idx] * rg_bar[k];
      }
    } else {
      yabar_buf[(long long)YA_RG * ntot + idx] += rg_bar[k];
    }
    yabar_buf[(long long)YA_ILAMG * ntot + idx] += ilamg_bar[k];
  }
}

// 4b) Graupel Eulerian fallback AD (zero-tape!)
extern "C" __global__ void __launch_bounds__(128) tempo_f32_sedi_graupel_eul_ad(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const float* __restrict__ x_in, const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const unsigned short* __restrict__ flags_buf,
    const float* __restrict__ ybbar_buf, const float* __restrict__ sfcbar_raw_buf,
    float* __restrict__ yabar_buf, float* __restrict__ xbar_out) {
  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol || !did_micro[c]) return;
  const long long ntot = (long long)nz * ncol;
  bool any_qg = false; bool l_qg[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    l_qg[k] = (flags_buf[idx] & FL_LQGA) != 0;
    if (l_qg[k]) any_qg = true;
    yabar_buf[(long long)YA_QG_A * ntot + idx] += ybbar_buf[(long long)YB_QG_B * ntot + idx];
  }
  if (!any_qg) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const int nz1 = nz + 1;
  float dz[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP], rg[TEMPO_NZP], ilamg[TEMPO_NZP], vtrg[TEMPO_NZP], vtng[TEMPO_NZP], rb[TEMPO_NZP];
  int idx_bg[TEMPO_NZP];
  float dz_bar[TEMPO_NZP], rho_bar[TEMPO_NZP], rhof_bar[TEMPO_NZP], qg_bar[TEMPO_NZP], rg_bar[TEMPO_NZP], ilamg_bar[TEMPO_NZP], vtrg_bar[TEMPO_NZP];
  for (int k = 1; k <= nz1; ++k) { vtrg[k] = vtng[k] = vtrg_bar[k] = 0.0f; idx_bg[k] = PI(idx_bg1); }
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    dz[k] = x_in[3 * ntot + idx]; rho[k] = ya_buf[(long long)YA_RHO * ntot + idx]; rhof[k] = ya_buf[(long long)YA_RHOF * ntot + idx];
    rg[k] = ya_buf[(long long)YA_RG * ntot + idx]; ilamg[k] = ya_buf[(long long)YA_ILAMG * ntot + idx];
    qg_bar[k] = ybbar_buf[(long long)YB_QG_B * ntot + idx];
    dz_bar[k] = rho_bar[k] = rhof_bar[k] = rg_bar[k] = ilamg_bar[k] = 0.0f;
  }
  int ktop_sedi = 1, substeps_sedi = 1;
  ads_f::graupel_fallspeed(P, C, nz, rhof, rho, nullptr, l_qg, rg, rb, false, idx_bg, ilamg, dz, vtrg, vtng, &substeps_sedi, &ktop_sedi);
  float rg_ck[EUL_MAX_CKPT][TEMPO_NZP], rg_w[TEMPO_NZP], sed_r[TEMPO_NZP], d_un[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) { rg_w[k] = rg[k]; d_un[k] = 0.0f; }
  float p_un = 0.0f;
  for (int n = 0; n < substeps_sedi; ++n) {
    if ((n % EUL_CKPT_STRIDE) == 0 && (n / EUL_CKPT_STRIDE) < EUL_MAX_CKPT)
      for (int k = 1; k <= nz; ++k) rg_ck[n / EUL_CKPT_STRIDE][k] = rg_w[k];
    ads_f::sedimentation(P, C, nz, rg_w, vtrg, dz, rho, d_un, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
  }
  const float gp_bar = sfcbar_raw_buf[(long long)SFC_GRAUPEL * ncol + c];
  float rg_seg[EUL_CKPT_STRIDE][TEMPO_NZP];
  for (int b_end = substeps_sedi; b_end > 0; ) {
    int bi = (b_end - 1) / EUL_CKPT_STRIDE;
    int use_bi = (bi < EUL_MAX_CKPT) ? bi : (EUL_MAX_CKPT - 1);
    int b_start = use_bi * EUL_CKPT_STRIDE;
    for (int k = 1; k <= nz; ++k) rg_w[k] = rg_ck[use_bi][k];
    int seg_start = (b_end - b_start > EUL_CKPT_STRIDE) ? (b_end - EUL_CKPT_STRIDE) : b_start;
    for (int n = b_start; n < seg_start; ++n) ads_f::sedimentation(P, C, nz, rg_w, vtrg, dz, rho, d_un, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
    int seg_len = b_end - seg_start;
    for (int s = 0; s < seg_len; ++s) {
      for (int k = 1; k <= nz; ++k) rg_seg[s][k] = rg_w[k];
      ads_f::sedimentation(P, C, nz, rg_w, vtrg, dz, rho, d_un, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
    }
    for (int s = seg_len - 1; s >= 0; --s) {
      rev_euler_sedi_df7(P, C, nz, rg_seg[s], vtrg, dz, rho, PS(r1), substeps_sedi, ktop_sedi, true, C.global_dt, rg_bar, qg_bar, gp_bar, vtrg_bar, dz_bar, rho_bar);
    }
    b_end = seg_start;
  }
  rev_graupel_fallspeed_df3(P, C, nz, rhof, rho, rg, idx_bg, ilamg, dz, vtrg_bar, rhof_bar, ilamg_bar);
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    xbar_out[3 * ntot + idx]                    += dz_bar[k];
    yabar_buf[(long long)YA_RHO   * ntot + idx] += rho_bar[k];
    yabar_buf[(long long)YA_RHOF  * ntot + idx] += rhof_bar[k];
    yabar_buf[(long long)YA_RG    * ntot + idx] += rg_bar[k];
    yabar_buf[(long long)YA_ILAMG * ntot + idx] += ilamg_bar[k];
  }
}

// 5a) Dry-rain passthrough
extern "C" __global__ void tempo_f32_sedi_rain_dry_ad(
    int nz, int ncol,
    const unsigned char* __restrict__ did_micro, const unsigned char* __restrict__ col_any_qr,
    const float* __restrict__ ybbar_buf, float* __restrict__ yabar_buf) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long ntot = (long long)nz * ncol;
  if (idx >= ntot) return;
  const int c = (int)(idx % ncol);
  if (!did_micro[c] || col_any_qr[c]) return;
  yabar_buf[(long long)YA_QR_A  * ntot + idx] += ybbar_buf[(long long)YB_QR_B * ntot + idx];
  yabar_buf[(long long)YA_NR_AQ * ntot + idx] += ybbar_buf[(long long)YB_NR_B * ntot + idx];
  yabar_buf[(long long)YA_RR    * ntot + idx] += ybbar_buf[(long long)YB_RR_B * ntot + idx];
}

// Reuse the cell projections that supply the tangent's float32 primal state.
// Their slope and speed determine the donor cells in the following substep.
__device__ __noinline__ void replay_rain_check(const TempoParams& P, const TempoCtx& C,
    int nz, const float* rho, bool* wet, float* q, float* number, float* rr,
    float* nr, const float* dq, const float* dn, float* ilam) {
  for (int k = 1; k <= nz; ++k) {
    const auto cell = rain_cell_jacobian(P, C, rho[k], q[k], number[k], dq[k], dn[k]);
    q[k] = cell.q.v; number[k] = cell.number.v;
    rr[k] = cell.rr.v; nr[k] = cell.nr.v; ilam[k] = cell.ilam.v; wet[k] = cell.wet;
  }
}

__device__ __noinline__ void replay_rain_speed(const TempoParams& P, const TempoCtx& C,
    int nz, const float* rhof, const bool* wet, const float* rr, const float* ilam,
    const float* dz, float* vt, float* vtn, int* steps, int* top) {
  using D = rain_rt::DF32<1>;
  D rf[TEMPO_NZP], mass[TEMPO_NZP], slope[TEMPO_NZP], depth[TEMPO_NZP];
  D speed[TEMPO_NZP], number_speed[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) {
    rf[k] = D(rhof[k]); mass[k] = D(rr[k]); slope[k] = D(ilam[k]); depth[k] = D(dz[k]);
  }
  speed[nz + 1] = D(0.0f); number_speed[nz + 1] = D(0.0f);
  rain_tl::rain_sl_fallspeed(P, C, nz, rf, wet, mass, slope, depth, speed, number_speed, steps, top);
  for (int k = 1; k <= nz; ++k) {
    vt[k] = speed[k].v; vtn[k] = number_speed[k].v;
  }
}

// 5b) Dedicated Compact Active-Rain SL AD kernel: substeps==1 ZERO-sl_ck + packed 1-word ARf!
struct FinalRainJacobian {
  adp_rt::DF32<3> mass, number;
};
__device__ __noinline__ FinalRainJacobian final_rain_jacobian(
    const TempoParams& P, const TempoCtx& C, float density, float mass, float number);
extern "C" __global__ void __launch_bounds__(SEDI_BLOCK) tempo_f32_sedi_rain_sl_ad(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ active_cols, int i0, int nchunk,
    const float* __restrict__ x_in,
    const float* __restrict__ ya_buf, const unsigned short* __restrict__ flags_buf,
    const float* __restrict__ ybbar_buf, const float* __restrict__ sfcbar_raw_buf,
    float* __restrict__ yabar_buf, float* __restrict__ xbar_out,
    float* __restrict__ sl_ck,
    unsigned* __restrict__ tag_buf, float* __restrict__ p_buf, double* __restrict__ av_buf,
    int slab_ops, int slab_p, int slab_av, int sl_max_sub,
    int* __restrict__ col_retry, int* __restrict__ ovf_flag) {
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= nchunk) return;
  const int c = active_cols[i0 + tid];
  const long long ntot = (long long)nz * ncol;

  g_mt[threadIdx.x].bind(tag_buf, p_buf, av_buf, slab_ops, slab_p, slab_av, tid);
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const int nz1 = nz + 1;
  bool l_qr[TEMPO_NZP];
  float dz[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP];
  float qr_c[TEMPO_NZP], nr_c[TEMPO_NZP], rr[TEMPO_NZP], nr[TEMPO_NZP], ilamr[TEMPO_NZP];
  float vtrr[TEMPO_NZP], vtnr[TEMPO_NZP];
  double dz_bar[TEMPO_NZP], rho_bar[TEMPO_NZP], rhof_bar[TEMPO_NZP];
  double qr_bar[TEMPO_NZP], nr_q_bar[TEMPO_NZP], rr_bar[TEMPO_NZP], nr_bar[TEMPO_NZP], ilamr_bar[TEMPO_NZP];
  double vtrr_bar[TEMPO_NZP], vtnr_bar[TEMPO_NZP];
  for (int k = 1; k <= nz1; ++k) { vtrr[k] = vtnr[k] = vtrr_bar[k] = vtnr_bar[k] = 0.0f; }
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    l_qr[k] = (flags_buf[idx] & FL_LQRA) != 0;
    dz[k] = x_in[3 * ntot + idx]; rho[k] = ya_buf[(long long)YA_RHO * ntot + idx];
    rhof[k] = ya_buf[(long long)YA_RHOF * ntot + idx];
    qr_c[k] = ya_buf[(long long)YA_QR_A * ntot + idx]; nr_c[k] = ya_buf[(long long)YA_NR_AQ * ntot + idx];
    rr[k] = ya_buf[(long long)YA_RR * ntot + idx]; nr[k] = ya_buf[(long long)YA_NR * ntot + idx];
    ilamr[k] = ya_buf[(long long)YA_ILAMR * ntot + idx];
    qr_bar[k]   = ybbar_buf[(long long)YB_QR_B   * ntot + idx];
    nr_q_bar[k] = ybbar_buf[(long long)YB_NR_B   * ntot + idx];
    if (rain_seed) {
      const double gq = rain_seed[3 * ntot + idx], gn = rain_seed[8 * ntot + idx];
      if (gq != 0.0 || gn != 0.0) {
        const auto jac = final_rain_jacobian(P, C, rho[k], final_fields[YB_QR_B * ntot + idx],
                                             final_fields[YB_NR_B * ntot + idx]);
        qr_bar[k] = gq * jac.mass.d[1] + gn * jac.number.d[1];
        nr_q_bar[k] = gq * jac.mass.d[2] + gn * jac.number.d[2];
      }
    }
    rr_bar[k]   = ybbar_buf[(long long)YB_RR_B   * ntot + idx];
    vtrr_bar[k] = ybbar_buf[(long long)YB_VTRR_B * ntot + idx];
    dz_bar[k] = rho_bar[k] = rhof_bar[k] = nr_bar[k] = ilamr_bar[k] = 0.0f;
  }

  int ktop_sedi = 1, substeps_sedi = 1;
  float semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f;
  replay_rain_speed(P, C, nz, rhof, l_qr, rr, ilamr, dz, vtrr, vtnr, &substeps_sedi, &ktop_sedi);
  substeps_sedi = ads_f::imax((int)(substeps_sedi / semi_sedi_factor) + 1, 1);
  if (substeps_sedi > sl_max_sub) { atomicMax(ovf_flag, 1000000 + substeps_sedi); col_retry[c] = 1; return; }

  const float rp_bar = sfcbar_raw_buf[(long long)SFC_RAIN * ncol + c];
  ads_ad::TempoWork Wa;
  SLRemapped next_mass, next_number;

  if (substeps_sedi == 1) {
    // ZERO-sl_ck fast path!
    float rr_w[TEMPO_NZP], nr_w[TEMPO_NZP], dqr_s[TEMPO_NZP], dnr_s[TEMPO_NZP];
    float rr_post[TEMPO_NZP], ilamr_post[TEMPO_NZP];
    double dqr_bar[TEMPO_NZP], dnr_bar[TEMPO_NZP];
    {
      rain_tl::TempoWork Wf;
      float qr_t[TEMPO_NZP], nrq_t[TEMPO_NZP], nr_p[TEMPO_NZP];
      for (int k = 1; k <= nz; ++k) {
        rr_w[k] = rr[k]; nr_w[k] = nr[k]; dqr_s[k] = 0.0f; dnr_s[k] = 0.0f;
        qr_t[k] = qr_c[k]; nrq_t[k] = nr_c[k];
      }
      float p_un = 0.0f;
      replay_sl_remap<rain_rt::DF32<1>>(P, C, nz, Wf, dz, rho, rr_w, dqr_s, vtrr, 1, PS(r1), &p_un);
      replay_sl_remap<rain_rt::DF32<1>>(P, C, nz, Wf, dz, rho, nr_w, dnr_s, vtnr, 1, PS(r2), nullptr);
      replay_rain_check(P, C, nz, rho, l_qr, qr_t, nrq_t, rr_post, nr_p, dqr_s, dnr_s, ilamr_post);
    }
    rev_rain_fallspeed_df3(P, C, nz, rhof, rr_post, ilamr_post, dz, vtrr_bar, vtnr_bar, rhof_bar, ilamr_bar);
    for (int k = 1; k <= nz1; ++k) { vtrr_bar[k] = 0.0f; vtnr_bar[k] = 0.0f; }
    rev_rain_check(P, C, nz, rho, qr_c, nr_c, dqr_s, dnr_s, rho_bar, qr_bar, nr_q_bar, rr_bar, nr_bar, ilamr_bar, dqr_bar, dnr_bar);
    rev_sl_sedi_step(P, C, nz, Wa, nr, vtnr, dz, rho, PS(r2), 1, false, nr_bar, dnr_bar, 0.0f, vtnr_bar, dz_bar, rho_bar, carry_rain ? &next_number : nullptr);
    if (g_mt[threadIdx.x].ovf) { atomicMax(ovf_flag, g_mt[threadIdx.x].n); col_retry[c] = 1; return; }
    rev_sl_sedi_step(P, C, nz, Wa, rr, vtrr, dz, rho, PS(r1), 1, true,  rr_bar, dqr_bar, rp_bar, vtrr_bar, dz_bar, rho_bar, carry_rain ? &next_mass : nullptr);
    if (g_mt[threadIdx.x].ovf) { atomicMax(ovf_flag, g_mt[threadIdx.x].n); col_retry[c] = 1; return; }
    rev_rain_fallspeed_df3(P, C, nz, rhof, rr, ilamr, dz, vtrr_bar, vtnr_bar, rhof_bar, ilamr_bar);
  } else {
    float rr_init[TEMPO_NZP], ilamr_init[TEMPO_NZP];
    for (int k = 1; k <= nz; ++k) { rr_init[k] = rr[k]; ilamr_init[k] = ilamr[k]; }
    {
      rain_tl::TempoWork Wf;
      float dqr_s[TEMPO_NZP], dnr_s[TEMPO_NZP];
      float p_un = 0.0f;
      for (int s = 0; s < substeps_sedi; ++s) {
        for (int k = 1; k <= nz; ++k) {
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 0, s, k)] = qr_c[k];
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 1, s, k)] = nr_c[k];
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 2, s, k)] = rr[k];
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 3, s, k)] = nr[k];
          dqr_s[k] = 0.0f; dnr_s[k] = 0.0f;
        }
        for (int k = 1; k <= nz1; ++k) {
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 6, s, k)] = vtrr[k];
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 7, s, k)] = vtnr[k];
        }
        replay_sl_remap<rain_rt::DF32<1>>(P, C, nz, Wf, dz, rho, rr, dqr_s, vtrr, substeps_sedi, PS(r1), &p_un);
        replay_sl_remap<rain_rt::DF32<1>>(P, C, nz, Wf, dz, rho, nr, dnr_s, vtnr, substeps_sedi, PS(r2), nullptr);
        for (int k = 1; k <= nz; ++k) {
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 4, s, k)] = dqr_s[k];
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 5, s, k)] = dnr_s[k];
        }
        for (int k = 1; k <= nz1; ++k) { vtrr[k] = 0.0f; vtnr[k] = 0.0f; }
        replay_rain_check(P, C, nz, rho, l_qr, qr_c, nr_c, rr, nr, dqr_s, dnr_s, ilamr);
        for (int k = 1; k <= nz; ++k) {
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 8, s, k)] = rr[k];
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 9, s, k)] = ilamr[k];
        }
        replay_rain_speed(P, C, nz, rhof, l_qr, rr, ilamr, dz, vtrr, vtnr, nullptr, nullptr);
      }
    }
    next_mass.levels = next_number.levels = 0;
    float a0[TEMPO_NZP], a1[TEMPO_NZP], a2[TEMPO_NZP], a3[TEMPO_NZP];
    double dqr_bar[TEMPO_NZP], dnr_bar[TEMPO_NZP];
    for (int s = substeps_sedi - 1; s >= 0; --s) {
      for (int k = 1; k <= nz; ++k) {
        a0[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 8, s, k)];
        a1[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 9, s, k)];
      }
      rev_rain_fallspeed_df3(P, C, nz, rhof, a0, a1, dz, vtrr_bar, vtnr_bar, rhof_bar, ilamr_bar);
      for (int k = 1; k <= nz1; ++k) { vtrr_bar[k] = 0.0f; vtnr_bar[k] = 0.0f; }

      for (int k = 1; k <= nz; ++k) {
        a0[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 0, s, k)];
        a1[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 1, s, k)];
        a2[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 4, s, k)];
        a3[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 5, s, k)];
      }
      rev_rain_check(P, C, nz, rho, a0, a1, a2, a3, rho_bar, qr_bar, nr_q_bar, rr_bar, nr_bar, ilamr_bar, dqr_bar, dnr_bar, &next_mass, &next_number);

      for (int k = 1; k <= nz; ++k) a0[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 3, s, k)];
      for (int k = 1; k <= nz1; ++k) a1[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 7, s, k)];
      rev_sl_sedi_step(P, C, nz, Wa, a0, a1, dz, rho, PS(r2), substeps_sedi, false, nr_bar, dnr_bar, 0.0f, vtnr_bar, dz_bar, rho_bar, (s || carry_rain) ? &next_number : nullptr);
      if (g_mt[threadIdx.x].ovf) { atomicMax(ovf_flag, g_mt[threadIdx.x].n); col_retry[c] = 1; return; }

      for (int k = 1; k <= nz; ++k) a0[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 2, s, k)];
      for (int k = 1; k <= nz1; ++k) a1[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 6, s, k)];
      rev_sl_sedi_step(P, C, nz, Wa, a0, a1, dz, rho, PS(r1), substeps_sedi, true,  rr_bar, dqr_bar, rp_bar, vtrr_bar, dz_bar, rho_bar, (s || carry_rain) ? &next_mass : nullptr);
      if (g_mt[threadIdx.x].ovf) { atomicMax(ovf_flag, g_mt[threadIdx.x].n); col_retry[c] = 1; return; }
    }
    rev_rain_fallspeed_df3(P, C, nz, rhof, rr_init, ilamr_init, dz, vtrr_bar, vtnr_bar, rhof_bar, ilamr_bar);
  }

  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    if (carry_rain) {
      const bool wet = (flags_buf[idx] & FL_LQRA) != 0;
      restore_sl_input<rain_rt::DF32<3>>(C, k, wet, rho[k], rho_bar[k], next_mass, qr_bar[k], ya_buf[YA_RR * ntot + idx], rr_bar[k]);
      restore_sl_input<rain_rt::DF32<3>>(C, k, wet, rho[k], rho_bar[k], next_number, nr_q_bar[k], ya_buf[YA_NR * ntot + idx], nr_bar[k]);
      if (wet) {
        using D = rain_rt::DF32<1>;
        const auto density = rain_rt::df_seed<1>(rho[k], 0);
        const auto mass = rain_concentration(D(ya_buf[YA_RR * ntot + idx]), density);
        const auto number = rain_concentration(D(ya_buf[YA_NR * ntot + idx]), density);
        rho_bar[k] += rr_bar[k] * mass.d[0] + nr_bar[k] * number.d[0];
      }
    }
    xbar_out[3 * ntot + idx]                    += dz_bar[k];
    if (rain_inputs.rows && (flags_buf[idx] & FL_LQRA)) {
      for (int j = 0; j < 10; ++j) {
        const int field = j < 2 ? j : j + 2;
        const double bar = rain_inputs.partial(RAIN_MIX, j, idx) * qr_bar[k]
                         + rain_inputs.partial(RAIN_NUMBER, j, idx) * nr_q_bar[k]
                         + rain_inputs.partial(RAIN_RR, j, idx) * rr_bar[k]
                         + rain_inputs.partial(RAIN_NR, j, idx) * nr_bar[k]
                         + rain_inputs.partial(RAIN_SLOPE, j, idx) * ilamr_bar[k]
                         + rain_inputs.partial(RAIN_RHO, j, idx) * rho_bar[k]
                         + rain_inputs.partial(RAIN_RHOF, j, idx) * rhof_bar[k];
        xbar_out[(long long)field * ntot + idx] += bar;
      }
      continue;
    }
    yabar_buf[(long long)YA_RHO   * ntot + idx] += rho_bar[k];
    yabar_buf[(long long)YA_RHOF  * ntot + idx] += rhof_bar[k];
    yabar_buf[(long long)YA_QR_A  * ntot + idx] += qr_bar[k];
    yabar_buf[(long long)YA_NR_AQ * ntot + idx] += nr_q_bar[k];
    yabar_buf[(long long)YA_RR    * ntot + idx] += rr_bar[k];
    yabar_buf[(long long)YA_NR    * ntot + idx] += nr_bar[k];
    yabar_buf[(long long)YA_ILAMR * ntot + idx] += ilamr_bar[k];
  }
}

// 5c) Rain Eulerian fallback AD (zero-tape!)
extern "C" __global__ void __launch_bounds__(128) tempo_f32_sedi_rain_eul_ad(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ active_cols, int n_act,
    const float* __restrict__ x_in,
    const float* __restrict__ ya_buf, const unsigned short* __restrict__ flags_buf,
    const float* __restrict__ ybbar_buf, const float* __restrict__ sfcbar_raw_buf,
    float* __restrict__ yabar_buf, float* __restrict__ xbar_out) {
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_act) return;
  const int c = active_cols[tid];
  const long long ntot = (long long)nz * ncol;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const int nz1 = nz + 1;
  bool l_qr[TEMPO_NZP];
  float dz[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP], rr[TEMPO_NZP], nr[TEMPO_NZP], ilamr[TEMPO_NZP], vtrr[TEMPO_NZP], vtnr[TEMPO_NZP];
  float dz_bar[TEMPO_NZP], rho_bar[TEMPO_NZP], rhof_bar[TEMPO_NZP], qr_bar[TEMPO_NZP], nr_q_bar[TEMPO_NZP], rr_bar[TEMPO_NZP], nr_bar[TEMPO_NZP], ilamr_bar[TEMPO_NZP], vtrr_bar[TEMPO_NZP], vtnr_bar[TEMPO_NZP];
  for (int k = 1; k <= nz1; ++k) { vtrr[k] = vtnr[k] = vtrr_bar[k] = vtnr_bar[k] = 0.0f; }
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    l_qr[k] = (flags_buf[idx] & FL_LQRA) != 0;
    dz[k] = x_in[3 * ntot + idx]; rho[k] = ya_buf[(long long)YA_RHO * ntot + idx]; rhof[k] = ya_buf[(long long)YA_RHOF * ntot + idx];
    rr[k] = ya_buf[(long long)YA_RR * ntot + idx]; nr[k] = ya_buf[(long long)YA_NR * ntot + idx]; ilamr[k] = ya_buf[(long long)YA_ILAMR * ntot + idx];
    qr_bar[k] = ybbar_buf[(long long)YB_QR_B * ntot + idx]; nr_q_bar[k] = ybbar_buf[(long long)YB_NR_B * ntot + idx];
    rr_bar[k] = ybbar_buf[(long long)YB_RR_B * ntot + idx]; vtrr_bar[k] = ybbar_buf[(long long)YB_VTRR_B * ntot + idx];
    dz_bar[k] = rho_bar[k] = rhof_bar[k] = nr_bar[k] = ilamr_bar[k] = 0.0f;
    yabar_buf[(long long)YA_QR_A  * ntot + idx] += qr_bar[k];
    yabar_buf[(long long)YA_NR_AQ * ntot + idx] += nr_q_bar[k];
  }
  int ktop_sedi = 1, substeps_sedi = 1;
  ads_f::rain_fallspeed(P, C, nz, rhof, l_qr, rr, ilamr, dz, vtrr, vtnr, &substeps_sedi, &ktop_sedi);
  float rr_ck[EUL_MAX_CKPT][TEMPO_NZP], nr_ck[EUL_MAX_CKPT][TEMPO_NZP], rr_w[TEMPO_NZP], nr_w[TEMPO_NZP], sed_r[TEMPO_NZP], d_un[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) { rr_w[k] = rr[k]; nr_w[k] = nr[k]; d_un[k] = 0.0f; }
  float p_un = 0.0f;
  for (int n = 0; n < substeps_sedi; ++n) {
    if ((n % EUL_CKPT_STRIDE) == 0 && (n / EUL_CKPT_STRIDE) < EUL_MAX_CKPT)
      for (int k = 1; k <= nz; ++k) { rr_ck[n / EUL_CKPT_STRIDE][k] = rr_w[k]; nr_ck[n / EUL_CKPT_STRIDE][k] = nr_w[k]; }
    ads_f::sedimentation(P, C, nz, rr_w, vtrr, dz, rho, d_un, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
    ads_f::sedimentation(P, C, nz, nr_w, vtnr, dz, rho, d_un, PS(r2), substeps_sedi, ktop_sedi, nullptr, sed_r);
  }
  const float rp_bar = sfcbar_raw_buf[(long long)SFC_RAIN * ncol + c];
  float rr_seg[EUL_CKPT_STRIDE][TEMPO_NZP], nr_seg[EUL_CKPT_STRIDE][TEMPO_NZP];
  for (int b_end = substeps_sedi; b_end > 0; ) {
    int bi = (b_end - 1) / EUL_CKPT_STRIDE;
    int use_bi = (bi < EUL_MAX_CKPT) ? bi : (EUL_MAX_CKPT - 1);
    int b_start = use_bi * EUL_CKPT_STRIDE;
    for (int k = 1; k <= nz; ++k) { rr_w[k] = rr_ck[use_bi][k]; nr_w[k] = nr_ck[use_bi][k]; }
    int seg_start = (b_end - b_start > EUL_CKPT_STRIDE) ? (b_end - EUL_CKPT_STRIDE) : b_start;
    for (int n = b_start; n < seg_start; ++n) {
      ads_f::sedimentation(P, C, nz, rr_w, vtrr, dz, rho, d_un, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
      ads_f::sedimentation(P, C, nz, nr_w, vtnr, dz, rho, d_un, PS(r2), substeps_sedi, ktop_sedi, nullptr, sed_r);
    }
    int seg_len = b_end - seg_start;
    for (int s = 0; s < seg_len; ++s) {
      for (int k = 1; k <= nz; ++k) { rr_seg[s][k] = rr_w[k]; nr_seg[s][k] = nr_w[k]; }
      ads_f::sedimentation(P, C, nz, rr_w, vtrr, dz, rho, d_un, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
      ads_f::sedimentation(P, C, nz, nr_w, vtnr, dz, rho, d_un, PS(r2), substeps_sedi, ktop_sedi, nullptr, sed_r);
    }
    for (int s = seg_len - 1; s >= 0; --s) {
      rev_euler_sedi_df7(P, C, nz, nr_seg[s], vtnr, dz, rho, PS(r2), substeps_sedi, ktop_sedi, false, C.global_dt, nr_bar, nr_q_bar, 0.0f, vtnr_bar, dz_bar, rho_bar);
      rev_euler_sedi_df7(P, C, nz, rr_seg[s], vtrr, dz, rho, PS(r1), substeps_sedi, ktop_sedi, true,  C.global_dt, rr_bar, qr_bar, rp_bar, vtrr_bar, dz_bar, rho_bar);
    }
    b_end = seg_start;
  }
  rev_rain_fallspeed_df3(P, C, nz, rhof, rr, ilamr, dz, vtrr_bar, vtnr_bar, rhof_bar, ilamr_bar);
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    xbar_out[3 * ntot + idx]                    += dz_bar[k];
    yabar_buf[(long long)YA_RHO   * ntot + idx] += rho_bar[k];
    yabar_buf[(long long)YA_RHOF  * ntot + idx] += rhof_bar[k];
    yabar_buf[(long long)YA_RR    * ntot + idx] += rr_bar[k];
    yabar_buf[(long long)YA_NR    * ntot + idx] += nr_bar[k];
    yabar_buf[(long long)YA_ILAMR * ntot + idx] += ilamr_bar[k];
  }
}

// =========================================================================
// STAGE C: Split-Species Non-Cancelling Pointwise Freeze/Melt + Final Update
// =========================================================================
#define DEFINE_STAGE_C_SPLIT(PFX, NS, RT) \
__device__ __forceinline__ void PFX##_tci( \
    const TempoParams& P, const TempoCtx& C, \
    const RT& temp_a, const RT& rho_a, const RT& ocp_a, const RT& lvap_a, \
    const RT& qc_b, const RT& ncten_b, const RT& qi_b, const RT& ni_b, \
    RT* t_out, RT* qc_out, RT* qi_out, RT* ni_out) { \
  const int nz = 1; \
  RT temp[2], rho[2], ocp[2], lvap[2], ncsave[2]; \
  RT qc1d[2], qi1d[2], ni1d[2], qcten[2], ncten[2], qiten[2], niten[2], tten[2]; \
  RT rc[2], nc[2], ilamc[2], mvd_c[2], ri[2], ni[2], ilami[2]; \
  bool l_qc[2], l_qi[2]; \
  temp[1] = temp_a; rho[1] = rho_a; ocp[1] = ocp_a; lvap[1] = lvap_a; ncsave[1] = RT(PS(nt_c_l)); \
  qc1d[1] = qc_b; qi1d[1] = qi_b; ni1d[1] = ni_b; \
  qcten[1] = RT(0.0f); ncten[1] = ncten_b; qiten[1] = RT(0.0f); niten[1] = RT(0.0f); tten[1] = RT(0.0f); \
  if (!C.turn_off_micro_flag) { \
    NS::freeze_cloud_melt_ice(P, C, nz, temp, rho, ocp, lvap, qi1d, ni1d, qiten, niten, \
                              qc1d, nullptr, qcten, ncten, tten, ncsave); \
  } \
  *t_out = temp_a + tten[1] * C.global_dt; \
  NS::cloud_check_and_update(P, C, nz, rho, l_qc, qc1d, nullptr, ncsave, rc, nc, qcten, ncten, ilamc, mvd_c); \
  NS::ice_check_and_update(P, C, nz, rho, l_qi, qi1d, ni1d, ri, ni, qiten, niten, ilami); \
  *qc_out = qc1d[1]; *qi_out = qi1d[1]; *ni_out = ni1d[1]; \
} \
__device__ __forceinline__ void PFX##_rain( \
    const TempoParams& P, const TempoCtx& C, const RT& rho_a, const RT& qr_b, const RT& nr_b, \
    RT* qr_out, RT* nr_out) { \
  const int nz = 1; \
  RT rho[2], qr1d[2], nr1d[2], rr[2], nr[2], qrten[2], nrten[2], ilamr[2], mvd_r[2]; bool l_qr[2]; \
  rho[1] = rho_a; qr1d[1] = qr_b; nr1d[1] = nr_b; qrten[1] = RT(0.0f); nrten[1] = RT(0.0f); \
  NS::rain_check_and_update(P, C, nz, rho, l_qr, qr1d, nr1d, rr, nr, qrten, nrten, ilamr, mvd_r); \
  *qr_out = qr1d[1]; *nr_out = nr1d[1]; \
} \
__device__ __forceinline__ void PFX##_snow( \
    const TempoParams& P, const TempoCtx& C, const RT& rho_a, const RT& qs_b, RT* qs_out) { \
  const int nz = 1; \
  RT rho[2], qs1d[2], rs[2], qsten[2]; bool l_qs[2]; \
  rho[1] = rho_a; qs1d[1] = qs_b; qsten[1] = RT(0.0f); \
  NS::snow_check_and_update(P, C, nz, rho, l_qs, qs1d, rs, qsten); \
  *qs_out = qs1d[1]; \
} \
__device__ __forceinline__ void PFX##_graupel( \
    const TempoParams& P, const TempoCtx& C, const RT& rho_a, const RT& qg_b, RT* qg_out) { \
  const int nz = 1; \
  RT rho[2], qg1d[2], rg[2], ng[2], rb[2], qgten[2], ngten[2], qbten[2], ilamg[2], mvd_g[2]; bool l_qg[2]; int ib[2]; \
  rho[1] = rho_a; qg1d[1] = qg_b; qgten[1] = RT(0.0f); ngten[1] = RT(0.0f); qbten[1] = RT(0.0f); \
  NS::graupel_check_and_update(P, C, nz, rho, l_qg, qg1d, nullptr, nullptr, rg, ng, rb, ib, qgten, ngten, qbten, ilamg, mvd_g); \
  *qg_out = qg1d[1]; \
}

DEFINE_STAGE_C_SPLIT(sc_f32, adp_f, float)
DEFINE_STAGE_C_SPLIT(sc_df1, adp1,  adp_rt::DF32<1>)
DEFINE_STAGE_C_SPLIT(sc_df3, adp3,  adp_rt::DF32<3>)
DEFINE_STAGE_C_SPLIT(sc_df5, adp5,  adp_rt::DF32<5>)
__device__ __noinline__ FinalRainJacobian final_rain_jacobian(
    const TempoParams& P, const TempoCtx& C, float density, float mass, float number) {
  FinalRainJacobian jac;
  sc_df3_rain(P, C, adp_rt::df_seed<3>(density, 0), adp_rt::df_seed<3>(mass, 1),
               adp_rt::df_seed<3>(number, 2), &jac.mass, &jac.number);
  return jac;
}


__device__ __forceinline__ float final_graupel_partial(
    const TempoParams& P, const TempoCtx& C, float density, float mixing_ratio) {
  adp_rt::DF32<1> result;
  sc_df1_graupel(P, C, adp_rt::DF32<1>(density), adp_rt::df_seed<1>(mixing_ratio, 0), &result);
  return result.d[0];
}

// The mass left after a complete melt can be a float32 rounding residual.
// Its size-limited ice number amplifies error in the differential. Evaluate
// the generated freeze/melt and cell checks with a wide local accumulator,
// then contract the same cell Jacobian in either direction.
DEFINE_STAGE_C_SPLIT(sc_wide, stage_a_ops, CellDual)

__device__ __forceinline__ bool stage_c_phase_change(
    const TempoParams& P, const TempoCtx& C, float temp, float qc, float qi) {
  return !C.turn_off_micro_flag &&
      ((temp < PS(hgfrz) && qc > 0.0f) || (temp > PS(t0) && qi > 0.0f));
}

struct StageCPhaseJac {
  CellDual t, qc, qi, ni;
};

__device__ __noinline__ StageCPhaseJac stage_c_phase_jacobian(
    const TempoParams& P, const TempoCtx& C, float temp, float rho, float ocp, float lvap,
    float qc, float ncten, float qi, float ni, bool species) {
  auto seed = [&](float v, int i, bool particle) {
    return stage_a_rt::df_seed<5>(v, species == particle ? i : -1);
  };
  StageCPhaseJac jac;
  sc_wide_tci(P, C, seed(temp, 0, false), seed(rho, 1, false), seed(ocp, 2, false),
      seed(lvap, 3, false), seed(qc, 0, true), seed(ncten, 4, false),
      seed(qi, 1, true), seed(ni, 2, true), &jac.t, &jac.qc, &jac.qi, &jac.ni);
  return jac;
}

__device__ __forceinline__ void ice_check_jacobian(
    const TempoParams& P, const TempoCtx& C, float t, float rho, float ocp, float lvap,
    float qi, float ni, adp_rt::DF32<3>& mass, adp_rt::DF32<3>& number) {
  using D = adp_rt::DF32<3>;
  D temp, cloud;
  sc_df3_tci(P, C, D(t), adp_rt::df_seed<3>(rho, 0), D(ocp), D(lvap), D(0), D(0),
             adp_rt::df_seed<3>(qi, 1), adp_rt::df_seed<3>(ni, 2), &temp, &cloud, &mass, &number);
}

// A function, not a generic lambda: NVRTC 12 takes a lambda with an auto parameter for a host function and stops.
template <class Row>
__device__ __forceinline__ double ice_row(const Row& row, double mass, double number) {
  return row.d[1]*mass + row.d[2]*number;
}

__device__ __noinline__ void finish_ice_transport(
    const TempoParams& P, const TempoCtx& C, const float* ya, const float* yb,
    long long ntot, long long idx, double mass, double number, double* result) {
  const float t = ya[YA_TEMP*ntot+idx], rho = ya[YA_RHO*ntot+idx];
  const float qc = yb[YB_QC_B*ntot+idx], qi = yb[YB_QI_B*ntot+idx];
  const float ni = yb[YB_NI_B*ntot+idx], ocp = ya[YA_OCP*ntot+idx], lvap = ya[YA_LVAP*ntot+idx];
  double dt = 0, dc = 0, di = 0, dn = 0;
  if (mass != 0 || number != 0) {
    if (stage_c_phase_change(P, C, t, qc, qi)) {
      const auto j = stage_c_phase_jacobian(P, C, t, rho, ocp, lvap, qc,
                                           yb[YB_NCTEN_B*ntot+idx], qi, ni, true);
      dt = ice_row(j.t, mass, number); dc = ice_row(j.qc, mass, number);
      di = ice_row(j.qi, mass, number); dn = ice_row(j.ni, mass, number);
    } else if (qi > PS(r1)) {
      adp_rt::DF32<3> q, n;
      ice_check_jacobian(P, C, t, rho, ocp, lvap, qi, ni, q, n);
      di = ice_row(q, mass, number); dn = ice_row(n, mass, number);
    }
  }
  result[idx] = dt; result[2*ntot+idx] = dc;
  result[4*ntot+idx] = di; result[7*ntot+idx] = dn;
}

extern "C" __global__ void tempo_f32_stage_c_fwd(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const float* __restrict__ x_in, const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const float* __restrict__ yb_buf,
    float* __restrict__ y_out_3d) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long ntot = (long long)nz * ncol;
  if (idx >= ntot) return;
  const int c = (int)(idx % ncol);
  if (!did_micro[c]) {
    y_out_3d[0 * ntot + idx] = x_in[0 * ntot + idx];
    y_out_3d[1 * ntot + idx] = x_in[4 * ntot + idx];
    for (int m = 2; m < 9; ++m) y_out_3d[(long long)m * ntot + idx] = 0.0f;
    return;
  }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const float rho_v = ya_buf[(long long)YA_RHO * ntot + idx];
  float t_o, qc_o, qi_o, ni_o, qr_o, nr_o, qs_o, qg_o;
  sc_f32_tci(P, C,
      ya_buf[(long long)YA_TEMP * ntot + idx], rho_v,
      ya_buf[(long long)YA_OCP * ntot + idx], ya_buf[(long long)YA_LVAP * ntot + idx],
      yb_buf[(long long)YB_QC_B * ntot + idx], yb_buf[(long long)YB_NCTEN_B * ntot + idx],
      yb_buf[(long long)YB_QI_B * ntot + idx], yb_buf[(long long)YB_NI_B * ntot + idx],
      &t_o, &qc_o, &qi_o, &ni_o);
  sc_f32_rain(P, C, rho_v, yb_buf[(long long)YB_QR_B * ntot + idx], yb_buf[(long long)YB_NR_B * ntot + idx], &qr_o, &nr_o);
  sc_f32_snow(P, C, rho_v, yb_buf[(long long)YB_QS_B * ntot + idx], &qs_o);
  sc_f32_graupel(P, C, rho_v, yb_buf[(long long)YB_QG_B * ntot + idx], &qg_o);
  y_out_3d[0 * ntot + idx] = t_o;
  y_out_3d[1 * ntot + idx] = ya_buf[(long long)YA_QV * ntot + idx];
  y_out_3d[2 * ntot + idx] = qc_o; y_out_3d[3 * ntot + idx] = qr_o;
  y_out_3d[4 * ntot + idx] = qi_o; y_out_3d[5 * ntot + idx] = qs_o;
  y_out_3d[6 * ntot + idx] = qg_o; y_out_3d[7 * ntot + idx] = ni_o;
  y_out_3d[8 * ntot + idx] = nr_o;
}

extern "C" __global__ void tempo_f32_stage_c_tl(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const float* __restrict__ xdot_in, const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const float* __restrict__ yadot_buf,
    const float* __restrict__ yb_buf, const float* __restrict__ ybdot_buf,
    float* __restrict__ ydot_out_3d) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long ntot = (long long)nz * ncol;
  if (idx >= ntot) return;
  const int c = (int)(idx % ncol);
  if (!did_micro[c]) {
    ydot_out_3d[0 * ntot + idx] = xdot_in[0 * ntot + idx];
    ydot_out_3d[1 * ntot + idx] = xdot_in[4 * ntot + idx];
    for (int m = 2; m < 9; ++m) ydot_out_3d[(long long)m * ntot + idx] = 0.0f;
    return;
  }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  using D1 = adp_rt::DF32<1>;
  #define LT_YA(s) adp_rt::df_tan<1>(ya_buf[(long long)(s)*ntot+idx], yadot_buf[(long long)(s)*ntot+idx])
  #define LT_YB(s) adp_rt::df_tan<1>(yb_buf[(long long)(s)*ntot+idx], ybdot_buf[(long long)(s)*ntot+idx])
  auto store = [&](int row, double value) {
    auto& out = ydot_out_3d[(long long)row * ntot + idx];
    if (final_ice) out += value;
    else out = value;
  };
  D1 rho_d = LT_YA(YA_RHO);
  D1 t_o, qc_o, qi_o, ni_o, qr_o, nr_o, qs_o, qg_o;
  if (stage_c_phase_change(P, C, LT_YA(YA_TEMP).v, LT_YB(YB_QC_B).v, LT_YB(YB_QI_B).v)) {
    auto jacobian = [&](bool species) {
      return stage_c_phase_jacobian(P, C, LT_YA(YA_TEMP).v, rho_d.v, LT_YA(YA_OCP).v,
          LT_YA(YA_LVAP).v, LT_YB(YB_QC_B).v, LT_YB(YB_NCTEN_B).v, LT_YB(YB_QI_B).v,
          LT_YB(YB_NI_B).v, species);
    };
    const auto air = jacobian(false), hyd = jacobian(true);
    auto project = [&](const CellDual& a, const CellDual& h) {
      return a.d[0]*LT_YA(YA_TEMP).d[0] + a.d[1]*rho_d.d[0] + a.d[2]*LT_YA(YA_OCP).d[0]
           + a.d[3]*LT_YA(YA_LVAP).d[0] + a.d[4]*LT_YB(YB_NCTEN_B).d[0]
           + h.d[0]*LT_YB(YB_QC_B).d[0] + h.d[1]*LT_YB(YB_QI_B).d[0] + h.d[2]*LT_YB(YB_NI_B).d[0];
    };
    store(0, project(air.t, hyd.t));
    store(2, project(air.qc, hyd.qc));
    store(4, project(air.qi, hyd.qi));
    store(7, project(air.ni, hyd.ni));
  } else {
    sc_df1_tci(P, C, LT_YA(YA_TEMP), rho_d, LT_YA(YA_OCP), LT_YA(YA_LVAP),
               LT_YB(YB_QC_B), LT_YB(YB_NCTEN_B), LT_YB(YB_QI_B), LT_YB(YB_NI_B),
               &t_o, &qc_o, &qi_o, &ni_o);
    store(0, t_o.d[0]); store(2, qc_o.d[0]);
    store(4, qi_o.d[0]); store(7, ni_o.d[0]);
  }
  // The last remap supplies the native output slots before narrowing its stage buffers.
  const bool final_rain = final_ice && C.semi_sedi_flag;
  if (final_rain) {
    const auto jac = final_rain_jacobian(P, C, rho_d.v, LT_YB(YB_QR_B).v, LT_YB(YB_NR_B).v);
    const double dq = ydot_out_3d[3 * ntot + idx], dn = ydot_out_3d[8 * ntot + idx];
    auto project = [&](const adp_rt::DF32<3>& row) {
      return row.d[0] * (double)rho_d.d[0] + row.d[1] * dq + row.d[2] * dn;
    };
    ydot_out_3d[3 * ntot + idx] = project(jac.mass);
    ydot_out_3d[8 * ntot + idx] = project(jac.number);
  } else {
    sc_df1_rain(P, C, rho_d, LT_YB(YB_QR_B), LT_YB(YB_NR_B), &qr_o, &nr_o);
  }
  sc_df1_snow(P, C, rho_d, LT_YB(YB_QS_B), &qs_o);
  sc_df1_graupel(P, C, rho_d, LT_YB(YB_QG_B), &qg_o);
  #undef LT_YA
  #undef LT_YB
  ydot_out_3d[1 * ntot + idx] = yadot_buf[(long long)YA_QV * ntot + idx];
  ydot_out_3d[5 * ntot + idx] = qs_o.d[0];
  ydot_out_3d[6 * ntot + idx] = qg_o.d[0];
  if (!final_rain) {
    ydot_out_3d[3 * ntot + idx] = qr_o.d[0];
    ydot_out_3d[8 * ntot + idx] = nr_o.d[0];
  }
}

extern "C" __global__ void tempo_f32_stage_c_ad(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const float* __restrict__ yb_buf,
    const float* __restrict__ ybar_3d,
    float* __restrict__ xbar_out, float* __restrict__ yabar_buf, float* __restrict__ ybbar_buf) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long ntot = (long long)nz * ncol;
  if (idx >= ntot) return;
  const int c = (int)(idx % ncol);
  if (!did_micro[c]) {
    xbar_out[0 * ntot + idx] += ybar_3d[0 * ntot + idx];
    xbar_out[4 * ntot + idx] += ybar_3d[1 * ntot + idx];
    return;
  }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const float r1 = PS(r1);
  const float gt  = ybar_3d[0 * ntot + idx], gqv = ybar_3d[1 * ntot + idx];
  const float gqc = ybar_3d[2 * ntot + idx], gqr = ybar_3d[3 * ntot + idx];
  const float gqi = ybar_3d[4 * ntot + idx], gqs = ybar_3d[5 * ntot + idx];
  const float gqg = ybar_3d[6 * ntot + idx], gni = ybar_3d[7 * ntot + idx];
  const float gnr = ybar_3d[8 * ntot + idx];

  yabar_buf[(long long)YA_QV * ntot + idx] += gqv;
  const float rho_v = ya_buf[(long long)YA_RHO * ntot + idx];
  float rho_bar = 0.0f;

  const float qs_v = yb_buf[(long long)YB_QS_B * ntot + idx];
  if (qs_v > r1 && gqs != 0.0f) ybbar_buf[(long long)YB_QS_B * ntot + idx] += gqs;
  const float qg_v = yb_buf[(long long)YB_QG_B * ntot + idx];
  if (qg_v > r1 && gqg != 0.0f) ybbar_buf[(long long)YB_QG_B * ntot + idx] += gqg;

  const float qr_v = yb_buf[(long long)YB_QR_B * ntot + idx];
  if (qr_v > r1 && (gqr != 0.0f || gnr != 0.0f)) {
    using D3 = adp_rt::DF32<3>;
    D3 qr_o, nr_o;
    sc_df3_rain(P, C, adp_rt::df_seed<3>(rho_v, 0),
                adp_rt::df_seed<3>(qr_v, 1),
                adp_rt::df_seed<3>(yb_buf[(long long)YB_NR_B * ntot + idx], 2),
                &qr_o, &nr_o);
    rho_bar                                    += gqr * qr_o.d[0] + gnr * nr_o.d[0];
    ybbar_buf[(long long)YB_QR_B * ntot + idx] += gqr * qr_o.d[1] + gnr * nr_o.d[1];
    ybbar_buf[(long long)YB_NR_B * ntot + idx] += gqr * qr_o.d[2] + gnr * nr_o.d[2];
  }

  auto add_ice_bar = [&](int slot, double contribution) {
    if (ice_bar)
      ice_bar[(long long)(slot - YB_QI_B) * ntot + idx] += contribution;
    else
      ybbar_buf[(long long)slot * ntot + idx] += contribution;
  };
  const float temp_v = ya_buf[(long long)YA_TEMP * ntot + idx];
  const float ocp_v  = ya_buf[(long long)YA_OCP  * ntot + idx];
  const float lvap_v = ya_buf[(long long)YA_LVAP * ntot + idx];
  const float qc_v   = yb_buf[(long long)YB_QC_B * ntot + idx];
  const float qi_v   = yb_buf[(long long)YB_QI_B * ntot + idx];
  const float ni_v   = yb_buf[(long long)YB_NI_B * ntot + idx];
  // freeze_cloud_melt_ice runs before the species checks apply their r1 floor.
  if (stage_c_phase_change(P, C, temp_v, qc_v, qi_v)) {
    auto jacobian = [&](bool species) {
      return stage_c_phase_jacobian(P, C, temp_v, rho_v, ocp_v, lvap_v, qc_v,
          yb_buf[(long long)YB_NCTEN_B * ntot + idx], qi_v, ni_v, species);
    };
    auto pull = [&](const StageCPhaseJac& j, int i) {
      return gt*j.t.d[i] + gqc*j.qc.d[i] + gqi*j.qi.d[i] + gni*j.ni.d[i];
    };
    const auto air = jacobian(false), hyd = jacobian(true);
    yabar_buf[(long long)YA_TEMP * ntot + idx] += pull(air, 0);
    rho_bar += pull(air, 1);
    yabar_buf[(long long)YA_OCP * ntot + idx] += pull(air, 2);
    yabar_buf[(long long)YA_LVAP * ntot + idx] += pull(air, 3);
    ybbar_buf[(long long)YB_NCTEN_B * ntot + idx] += pull(air, 4);
    ybbar_buf[(long long)YB_QC_B * ntot + idx] += pull(hyd, 0);
    add_ice_bar(YB_QI_B, pull(hyd, 1));
    add_ice_bar(YB_NI_B, pull(hyd, 2));
  } else {
    yabar_buf[(long long)YA_TEMP * ntot + idx] += gt;
    if (qc_v > r1) ybbar_buf[(long long)YB_QC_B * ntot + idx] += gqc;
    if (qi_v > r1 && (gqi != 0.0f || gni != 0.0f)) {
      using D3 = adp_rt::DF32<3>;
      D3 qi_o, ni_o;
      ice_check_jacobian(P, C, temp_v, rho_v, ocp_v, lvap_v, qi_v, ni_v, qi_o, ni_o);
      rho_bar                                    += gqi * qi_o.d[0] + gni * ni_o.d[0];
      add_ice_bar(YB_QI_B, gqi * qi_o.d[1] + gni * ni_o.d[1]);
      add_ice_bar(YB_NI_B, gqi * qi_o.d[2] + gni * ni_o.d[2]);
    }
  }
  yabar_buf[(long long)YA_RHO * ntot + idx] += rho_bar;
}

// =========================================================================
// Surface Diagnostics
// =========================================================================
template<class RT, class FrzFn>
__device__ __forceinline__ void surface_diags_eval(
    const TempoParams& P, const TempoCtx& C, FrzFn frz_fn,
    const RT& rain_p, const RT& ice_p, const RT& snow_p, const RT& graupel_p,
    const RT& cloud_p, const RT& temp1, RT* out6) {
  RT ff = (ice_p + snow_p + graupel_p) / (ice_p + snow_p + graupel_p + rain_p + RT(PS(r1)));
  RT frz = RT(0.0f);
  frz_fn(P, temp1, rain_p, cloud_p, &frz);
  RT rain_out = C.rain_snow_closed_flag ? (rain_p + cloud_p) : rain_p;
  out6[0] = rain_out; out6[1] = ice_p; out6[2] = snow_p;
  out6[3] = graupel_p; out6[4] = frz; out6[5] = ff;
}

extern "C" __global__ void tempo_f32_sfc_fwd(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const float* __restrict__ sfc_raw,
    float* __restrict__ sfc_out) {
  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  if (!did_micro[c]) { for (int m = 0; m < 6; ++m) sfc_out[(long long)m * ncol + c] = 0.0f; return; }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const long long ntot = (long long)nz * ncol;
  float o6[6];
  surface_diags_eval(P, C, adp_f::freezing_rain,
      sfc_raw[(long long)SFC_RAIN*ncol+c], sfc_raw[(long long)SFC_ICE*ncol+c],
      sfc_raw[(long long)SFC_SNOW*ncol+c], sfc_raw[(long long)SFC_GRAUPEL*ncol+c],
      sfc_raw[(long long)SFC_CLOUD*ncol+c], ya_buf[(long long)YA_TEMP*ntot+c], o6);
  for (int m = 0; m < 6; ++m) sfc_out[(long long)m * ncol + c] = o6[m];
}

extern "C" __global__ void tempo_f32_sfc_tl(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const float* __restrict__ yadot_buf,
    const float* __restrict__ sfc_raw, const float* __restrict__ sfcdot_raw,
    float* __restrict__ sfcdot_out) {
  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  if (!did_micro[c]) { for (int m = 0; m < 6; ++m) sfcdot_out[(long long)m * ncol + c] = 0.0f; return; }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const long long ntot = (long long)nz * ncol;
  // The frozen flux is present on both sides of the fraction. Accumulate its
  // two differential paths before rounding the diagnostic output.
  stage_a_rt::DF32<5> o6[6];
  surface_diags_eval(P, C, stage_a_ops::freezing_rain,
      stage_a_rt::df_tan<5>(sfc_raw[(long long)SFC_RAIN*ncol+c], sfcdot_raw[(long long)SFC_RAIN*ncol+c]),
      stage_a_rt::df_tan<5>(sfc_raw[(long long)SFC_ICE*ncol+c], sfcdot_raw[(long long)SFC_ICE*ncol+c]),
      stage_a_rt::df_tan<5>(sfc_raw[(long long)SFC_SNOW*ncol+c], sfcdot_raw[(long long)SFC_SNOW*ncol+c]),
      stage_a_rt::df_tan<5>(sfc_raw[(long long)SFC_GRAUPEL*ncol+c], sfcdot_raw[(long long)SFC_GRAUPEL*ncol+c]),
      stage_a_rt::df_tan<5>(sfc_raw[(long long)SFC_CLOUD*ncol+c], sfcdot_raw[(long long)SFC_CLOUD*ncol+c]),
      stage_a_rt::df_tan<5>(ya_buf[(long long)YA_TEMP*ntot+c], yadot_buf[(long long)YA_TEMP*ntot+c]), o6);
  for (int m = 0; m < 6; ++m) sfcdot_out[(long long)m * ncol + c] = o6[m].d[0];
}

extern "C" __global__ void tempo_f32_sfc_ad(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const float* __restrict__ sfc_raw,
    const float* __restrict__ sfcbar_in,
    float* __restrict__ sfcbar_raw_out) {
  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  if (!did_micro[c]) { for (int m = 0; m < SFC_NRAW; ++m) sfcbar_raw_out[(long long)m * ncol + c] = 0.0f; return; }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const long long ntot = (long long)nz * ncol;
  using D5 = stage_a_rt::DF32<5>;
  D5 o6[6];
  surface_diags_eval(P, C, stage_a_ops::freezing_rain,
      stage_a_rt::df_seed<5>(sfc_raw[(long long)SFC_RAIN*ncol+c], 0),
      stage_a_rt::df_seed<5>(sfc_raw[(long long)SFC_ICE*ncol+c], 1),
      stage_a_rt::df_seed<5>(sfc_raw[(long long)SFC_SNOW*ncol+c], 2),
      stage_a_rt::df_seed<5>(sfc_raw[(long long)SFC_GRAUPEL*ncol+c], 3),
      stage_a_rt::df_seed<5>(sfc_raw[(long long)SFC_CLOUD*ncol+c], 4),
      D5(ya_buf[(long long)YA_TEMP*ntot+c]), o6);
  float g[6];
  for (int m = 0; m < 6; ++m) g[m] = sfcbar_in[(long long)m * ncol + c];
  for (int j = 0; j < 5; ++j) {
    double acc = 0.0;
    for (int m = 0; m < 6; ++m) acc += g[m] * o6[m].d[j];
    sfcbar_raw_out[(long long)j * ncol + c] = acc;
  }
}
"""


# ---------------------------------------------------------------------------
# Code generator (reads unmodified core/kernels/tempo325/*.cuh, verifies pins)
# ---------------------------------------------------------------------------
def _phase_transfer_interval(source: str) -> str:
    # The runtime supplies 1 / dt. With wide local differentials, converting
    # the reciprocal to float32 first leaves a spurious mass or number term
    # when a completely melted amount is multiplied back by dt.
    start = source.index("__device__ __noinline__ void freeze_cloud_melt_ice(")
    end = source.index("\n}", start) + 2
    body = source[start:end]
    factor = " * C.global_inverse_dt"
    if body.count(factor) != 10:
        raise ValueError("unexpected phase transfer rates")
    body = body.replace(factor, " * interval")
    first = body.index("  for (int k")
    body = body[:first] + """  const PhaseInverse interval{
      C.global_inverse_dt, C.global_inverse_dt == __frcp_rn(C.global_dt)
          ? 1.0 / (double)C.global_dt : (double)C.global_inverse_dt};
""" + body[first:]
    helper = """struct PhaseInverse { float primal; double differential_scale; };

__device__ __forceinline__ stage_a_rt::DF32<5> operator*(
    stage_a_rt::DF32<5> amount, PhaseInverse inverse) {
  amount.v *= inverse.primal;
  #pragma unroll
  for (int j = 0; j < 5; ++j) amount.d[j] *= inverse.differential_scale;
  return amount;
}
"""
    return source[:start] + helper + body + source[end:]


def _narrow_literals(text: str) -> str:
    out = []
    in_block = False
    for line in text.split("\n"):
        res = []
        i = 0
        L = len(line)
        while i < L:
            if in_block:
                if line[i] == "*" and i + 1 < L and line[i + 1] == "/":
                    res.append("*/"); i += 2; in_block = False
                else:
                    res.append(line[i]); i += 1
                continue
            c = line[i]
            if c == "/" and i + 1 < L and line[i + 1] == "/":
                res.append(line[i:]); break
            if c == "/" and i + 1 < L and line[i + 1] == "*":
                res.append("/*"); i += 2; in_block = True; continue
            if c in "\"'":
                res.append(c); i += 1
                while i < L:
                    res.append(line[i])
                    if line[i] == "\\" and i + 1 < L:
                        res.append(line[i + 1]); i += 2; continue
                    if line[i] == c:
                        i += 1; break
                    i += 1
                continue
            if c.isalpha() or c == "_":
                s = i
                while i < L and (line[i].isalnum() or line[i] == "_"):
                    i += 1
                res.append(line[s:i])
                continue
            if c.isdigit() or (c == "." and i + 1 < L and line[i + 1].isdigit()):
                s = i
                hexn = c == "0" and i + 1 < L and line[i + 1] in "xX"
                has_dot = (c == ".")
                has_exp = False
                while i < L:
                    d = line[i]
                    if d == "." and not hexn:
                        has_dot = True; i += 1; continue
                    if not hexn and d in "eE":
                        has_exp = True; i += 1
                        if i < L and line[i] in "+-":
                            i += 1
                        continue
                    if d.isalnum() or d == "_":
                        i += 1; continue
                    break
                tok = line[s:i]
                if (has_dot or has_exp) and not hexn and not tok.endswith(("f", "F", "l", "L")):
                    tok = tok + "f"
                res.append(tok)
                continue
            res.append(c); i += 1
        out.append("".join(res))
    return "\n".join(out)


def _rewrite_ident(text: str, mapping: dict[str, str]) -> tuple[str, int]:
    out = []
    in_block = False
    count = 0
    for line in text.split("\n"):
        res = []
        i = 0
        L = len(line)
        while i < L:
            if in_block:
                if line[i] == "*" and i + 1 < L and line[i + 1] == "/":
                    res.append("*/"); i += 2; in_block = False
                else:
                    res.append(line[i]); i += 1
                continue
            c = line[i]
            if c == "/" and i + 1 < L and line[i + 1] == "/":
                res.append(line[i:]); break
            if c == "/" and i + 1 < L and line[i + 1] == "*":
                res.append("/*"); i += 2; in_block = True; continue
            if c in "\"'":
                res.append(c); i += 1
                while i < L:
                    res.append(line[i])
                    if line[i] == "\\" and i + 1 < L:
                        res.append(line[i + 1]); i += 2; continue
                    if line[i] == c:
                        i += 1; break
                    i += 1
                continue
            if c.isalpha() or c == "_":
                s = i
                while i < L and (line[i].isalnum() or line[i] == "_"):
                    i += 1
                ident = line[s:i]
                rep = mapping.get(ident)
                if rep is not None:
                    res.append(rep); count += 1
                else:
                    res.append(ident)
                continue
            res.append(c); i += 1
        out.append("".join(res))
    return "\n".join(out), count


def _strip_pragma_and_undef(text: str) -> str:
    out = []
    for l in text.split("\n"):
        t = l.strip()
        if t == "#pragma once":
            continue
        if t.startswith("#define "):
            name = ""
            for ch in t[len("#define "):]:
                if ch.isalnum() or ch == "_":
                    name += ch
                else:
                    break
            out.append(f"#undef {name}")
        out.append(l)
    return "\n".join(out)


def _strip_block(text: str, start_marker: str, end_marker: str, replacement: str) -> str:
    if start_marker not in text or end_marker not in text:
        raise RuntimeError(f"Expected anchor missing: {start_marker!r} .. {end_marker!r}")
    a = text.index(start_marker)
    b = text.index(end_marker, a)
    return text[:a] + replacement + text[b:]


_TEMPO_WORK_START = "struct TempoWork {"
_TEMPO_WORK_END = "TEMPO_HD bool tempo_any("

_TEMPO_WORK_SEDI_MIN = """struct TempoWork {
  double sl_zi[TEMPO_NZP], sl_wi[TEMPO_NZP], sl_za[TEMPO_NZP], sl_dza[TEMPO_NZP];
  double sl_qa[TEMPO_NZP], sl_qmi[TEMPO_NZP], sl_qpi[TEMPO_NZP];
  double sl_net_flx[TEMPO_NZP], sl_precip_flx[TEMPO_NZP], sl_rr_save[TEMPO_NZP];
};

"""

_TEMPO_WORK_STAGE_A_MIN = """struct TempoWork {
#define TEMPO_WORK_ARRAYS(WA) \\
  WA(tten) WA(qvten) WA(qcten) WA(qiten) WA(qrten) WA(qsten) WA(qgten) WA(qbten) \\
  WA(niten) WA(nrten) WA(ncten) WA(ngten) WA(nwfaten) WA(nifaten) \\
  WA(temp) WA(pres) WA(qv) WA(rho) WA(rhof) WA(rhof2) WA(qvs) WA(qvsi) WA(delqvs) \\
  WA(satw) WA(sati) WA(ssatw) WA(ssati) WA(diffu) WA(visco) WA(vsc2) WA(tcond) \\
  WA(lvap) WA(ocp) WA(lvt2) \\
  WA(rc) WA(ri) WA(rr) WA(rs) WA(rg) WA(rb) WA(ni) WA(nr) WA(nc) WA(ng) WA(nwfa) WA(nifa) \\
  WA(ilamc) WA(ilami) WA(ilamr) WA(ilamg) WA(mvd_r) WA(mvd_c) WA(mvd_g) \\
  WA(qhten) WA(rh) WA(nh) WA(qh1d) WA(ilamh) WA(hail_fraction) \\
  WA(smob) WA(smo2) WA(smo1) WA(smo0) WA(smoc) WA(smoe) WA(smof) WA(smog) WA(ns) WA(smoz) \\
  WA(xrx) WA(xnx) WA(ncsave) WA(vtboost)
#define TEMPO_WA_MEMBER(name) double name[TEMPO_NZP];
  TEMPO_WORK_ARRAYS(TEMPO_WA_MEMBER)
#undef TEMPO_WA_MEMBER
  bool l_qc[TEMPO_NZP], l_qi[TEMPO_NZP], l_qr[TEMPO_NZP], l_qs[TEMPO_NZP], l_qg[TEMPO_NZP], l_qh[TEMPO_NZP];
  int idx_bg[TEMPO_NZP];
  TempoTend T;
};

"""


def _stable_particle_numbers(src: str) -> str:
    """Avoid differentiating an inverse size law followed by its forward law.

    Before a size or number limit is reached, the powers and gamma factors
    in the reconstruction cancel and the mass concentration is q * rho.
    Differentiate the incoming number plus its increment on this branch.
    Retain the original reconstructed primal for every later comparison.
    """
    ice = "PA1(cig, 1) * PS(oig2) * qi1d[k] / PS(am_i) * tempo_pow(lami, PS(bm_i))"
    rain = "PA1(crg, 2) * PS(org3) * qr1d[k] * tempo_pow(lamr, PS(bm_r)) / PS(am_r)"
    for value, number, bounded, increment in (
        (ice, "ni1d[k]", "tmax(PS(r2) / rho[k],\n          tmin({}, PS(max_ni) / rho[k]))", "niten[k] * dt_"),
        (rain, "nr1d[k]", "{}", "nrten[k] * C.global_dt"),
    ):
        original = f"{number} = {bounded.format(value)};"
        if src.count(original) != 1:
            raise RuntimeError(f"{number} reconstruction changed")
        src = src.replace(original, f"""double reconstructed = {value};
      if (!hit_limit) {{
        double incoming = {number} + {increment};
        incoming.v = reconstructed.v;
        reconstructed = incoming;
      }}
      {number} = {bounded.format("reconstructed")};""")
    return src


def _make_ns(ns_name: str, active_helpers: str, active_type: str, *,
             cell1: bool, sedi_only: bool, strip_sl: bool = False,
             sl_only: bool = False, forceinline_sedi: bool = False,
             using_rt: str | None) -> tuple[str, int]:
    src = _strip_block(
        active_helpers,
        "// Minimal complex(dp) arithmetic for the melting-reflectivity path",
        "// diags.F90:441-456.",
        "// [unused radar/radii diags omitted for GFS v17 mp_tempo]\n",
    )
    if sedi_only:
        src = _strip_block(
            src,
            "// TEMPO microphysics port for WOOF: process-rate routines.",
            "// All locals of tempo_main plus diagnostics.",
            "// [Stage A process routines omitted in Stage B sedimentation namespace]\n",
        )
        src = _strip_block(src, _TEMPO_WORK_START, _TEMPO_WORK_END, _TEMPO_WORK_SEDI_MIN)
        src = _strip_block(
            src,
            "// gpuwm closed (TempoCtx rain_snow_closed_flag): the fall is worked at the density of the state handed in.",
            "// ---------------------------------------------------------------------------\n// tempo_main, v3.2.5",
            "// [fall_on_host_mass runs in Stage A, whose work holds the state it reads]\n",
        )
        if sl_only:
            src = _strip_block(
                src,
                "// 828-848",
                "// 1545-1731 semi-Lagrangian sedimentation (Juang and Hong 2010).  W supplies scratch.",
                "// [only semilagrangian_sedimentation needed in ads_ad]\n",
            )
            src = _strip_block(
                src,
                "// 1734-1771",
                "TEMPO_HD void tempo_copy(",
                "// [fallspeeds handled zero-tape via DF32]\n",
            )
        elif strip_sl:
            src = _strip_block(
                src,
                "// 1545-1731 semi-Lagrangian sedimentation (Juang and Hong 2010).  W supplies scratch.",
                "// 1734-1771",
                "// [semilagrangian_sedimentation omitted in DF32<7> Eulerian/fallspeed namespace]\n",
            )
    else:
        src = _strip_block(src, _TEMPO_WORK_START, _TEMPO_WORK_END, _TEMPO_WORK_STAGE_A_MIN)
        src = _strip_block(
            src,
            "// 1545-1731 semi-Lagrangian sedimentation (Juang and Hong 2010).  W supplies scratch.",
            "// 1734-1771",
            "// [semilagrangian_sedimentation omitted in cell1 namespace]\n",
        )

    if using_rt in ("adp_rt", "stage_a_rt"):
        src = _stable_particle_numbers(src)
    src = _strip_pragma_and_undef(src)
    src = _narrow_literals(src)
    if cell1:
        src = src.replace("[TEMPO_NZP]", "[2]")
        src = src.replace("k < TEMPO_NZP", "k < 2")
        src = src.replace("double hgt[2];", "double hgt[3];")
    lines_out = []
    _forceinline_check_upd = (
        "void cloud_check_and_update(",
        "void rain_check_and_update(",
        "void ice_check_and_update(",
        "void snow_check_and_update(",
        "void graupel_check_and_update(",
    )
    for l in src.split("\n"):
        if l.startswith("TEMPO_HDN inline "):
            qual = "__device__ __forceinline__ " if (
                any(tok in l for tok in _forceinline_check_upd)
                or (forceinline_sedi and ("void sedimentation(" in l or "void semilagrangian_sedimentation(" in l))
            ) else "__device__ __noinline__ "
            l = qual + l[len("TEMPO_HDN inline "):]
        lines_out.append(l)
    src = "\n".join(lines_out)
    if active_type == "float":
        mapping = {
            "double": "float",
            "sqrt": "sqrtf", "fabs": "fabsf", "trunc": "truncf",
            "copysign": "copysignf", "tgamma": "tgammaf",
            "cos": "cosf", "sin": "sinf", "hypot": "hypotf", "atan2": "atan2f",
        }
    else:
        mapping = {"double": active_type}
    src, n_rw = _rewrite_ident(src, mapping)
    head = [
        f"namespace {ns_name} {{",
        "#undef TEMPO_HD", "#define TEMPO_HD __device__ __forceinline__",
        "#undef TEMPO_HDN", "#define TEMPO_HDN __device__",
    ]
    if using_rt:
        head.append(f"using namespace {using_rt};")
    return "\n".join(head) + "\n" + src + f"\n}} // namespace {ns_name}\n", n_rw


_RAIN_FALL_JACOBIAN = r"""
struct RainFallJacobian {
  adp_rt::DF32<3> mass, number;
};

// The vertical loop handles dry-level inheritance. At a wet level only
// the density factor and inverse slope enter the two fall speeds.
__device__ __forceinline__ RainFallJacobian rain_fall_jacobian(
    const TempoParams& P, const TempoCtx& C, float rhof, float rr, float ilamr, float dz) {
  using D = adp_rt::DF32<3>;
  D rf[2], mass[2], il[2], depth[2], vt[2], vtn[2];
  bool wet[2] = {false, true};
  rf[1] = adp_rt::df_seed<3>(rhof, 0);
  il[1] = adp_rt::df_seed<3>(ilamr, 1);
  mass[1] = D(rr); depth[1] = D(dz);
  adp3::rain_fallspeed(P, C, 1, rf, wet, mass, il, depth, vt, vtn, nullptr, nullptr);
  return {vt[1], vtn[1]};
}
"""


def _project_rain_fallspeed(source: str) -> str:
    """Keep the generated vertical loop and project its two wet-cell Jacobian rows."""
    start = source.index("void rain_fallspeed(")
    end = source.index("\n}", start) + 2
    func = source[start:end]
    wet = func.index("    if (rr[k] > PS(r1)) {\n") + len("    if (rr[k] > PS(r1)) {\n")
    dry = func.index("    } else {", wet)
    projection = """      const auto jac = rain_fall_jacobian(P, C, rhof[k].v, rr[k].v, ilamr[k].v, dz1d[k].v);
      auto project = [&](const adp_rt::DF32<3>& row) {
        return adp_rt::df_tan<1>(row.v, row.d[0] * rhof[k].d[0] + row.d[1] * ilamr[k].d[0]);
      };
      vt[k] = project(jac.mass);
      vtn[k] = project(jac.number);
"""
    sl_func = (func[:wet] + projection + func[dry:]).replace("void rain_fallspeed(", "void rain_sl_fallspeed(", 1)
    sl_func = sl_func.replace("dz_by_vt, lamr;", "dz_by_vt;")
    return source[:end] + "\n\n__device__ __noinline__ " + sl_func + source[end:]


def _rain_remap_tangent(source: str) -> str:
    """Instantiate just the rain remap and its projected speed with wide differentials."""
    def definition(start: str, end: str) -> str:
        first = source.index(start)
        last = source.index(end, first) + len(end)
        return source[first:last]

    body = "\n".join((
        definition("struct TempoWork {", "\n};"),
        definition("TEMPO_HD adp_rt::DF32<1> tmax(", "}"),
        definition("__device__ __noinline__ void rain_graupel_remap(", "\n}"),
        definition("__device__ __noinline__ void rain_sl_fallspeed(", "\n}"),
    ))
    body = body.replace("adp_rt::DF32<1>", "rain_rt::DF32<1>").replace("adp_rt::df_tan<1>", "rain_rt::df_tan<1>")
    return "namespace rain_tl {\nusing ads_tl::imax;\n" + body + "\n}"


def _frozen_euler_ops(source: str) -> str:
    """Use the same Eulerian flux and particle speeds with wide local derivatives."""
    functions = []
    for name in ("sedimentation", "ice_fallspeed", "snow_fallspeed", "cloud_fallspeed"):
        start = source.index(f"void {name}(")
        end = source.index("\n}", start) + 2
        body = source[start:end].replace("adp_rt::DF32<1>", "D")
        if name == "cloud_fallspeed":
            # The prescribed cloud number selects a table index using only its primal.
            body = body.replace("get_nuc(P, nc[k])", "ads_f::get_nuc(P, nc[k].v)")
        functions.append("template<class D> __device__ __noinline__ " + body)
    # These are the unmodified min/max tie rules of the source namespace.
    for name in ("tmin", "tmax"):
        start = source.index(f"adp_rt::DF32<1> {name}(")
        body = source[start:source.index("\n", start)].replace("adp_rt::DF32<1>", "D")
        functions.insert(0, "template<class D> __device__ __forceinline__ " + body)
    return ("namespace frozen_euler {\nusing stage_a_ops::imax;\n" +
            "\n".join(functions) + "\n}\n")


def _factor_sl_integrals(source: str, *, tangent: bool) -> str:
    """Preaccumulate the derivative of each linear-profile integral before rounding."""
    start = source.index("void semilagrangian_sedimentation(")
    end = source.index("\n}", start) + 2
    body = source[start:end]
    scalar = "adp_rt::DF32<1>" if tangent else "ads_rt::ARf"
    # A reconstructed linear profile has qmi = qa - qqd. Its integral
    # from tl to 1 is (1-tl)*(qa+qqd*tl). Over [tl,th] within one
    # cell its mean is qmi+qqd*(th+tl). In the multi-cell case the
    # contiguous overlap lengths sum to the receiving cell's depth.
    replacements = {
        "kb = 1;\n  kt = 1;": (
            f"auto with_value = [](float v, {scalar} x) {{ x.v = v; return x; }};\n  "
            + ("W.sl_levels = 0;\n  " if tangent else "") + "kb = 1;\n  kt = 1;"),
        "dql = qa[kb] - qql;": (
            "dql = with_value(qa[kb].v - qql.v, (1.0f - tl) * (qa[kb] + qqd * tl));"),
        "xr[k] = (qqh - qql) / (th - tl);": (
            "xr[k] = with_value((qqh.v - qql.v) / (th.v - tl.v), qmi[kb] + qqd * (th + tl));"),
        "xr[k] = qsum / zsum;": "xr[k] = qsum / with_value(zsum.v, dz1d[k]);",
    }
    if tangent:
        replacements["xr[k] = tmax(xr[k], limit);"] = "W.sl_levels = k;\n    xr[k] = tmax(xr[k], limit);"
    for old, new in replacements.items():
        if body.count(old) != 1:
            raise RuntimeError(f"SL reconstruction changed: {old}")
        body = body.replace(old, new)
    if tangent:
        body = source[start:end] + "\n\n__device__ __noinline__ " + body.replace(
            "void semilagrangian_sedimentation(", "void rain_graupel_remap(", 1)
    source = source[:start] + body + source[end:]
    if tangent:
        source = source.replace(_TEMPO_WORK_START, _TEMPO_WORK_START + "\n  int sl_levels;")
    return source


_GRAUPEL_SPEED_ROW = r"""
__device__ __forceinline__ adp_rt::DF32<3> graupel_speed_row(const TempoParams& P, const TempoCtx& C,
    float rhof, float mass, int idx, float slope, float dz) {
  using D = adp_rt::DF32<3>;
  D rf[2], rg[2], ilam[2], depth[2], vt[2], vtn[2];
  int ib[2] = {0, idx};
  rf[1] = adp_rt::df_seed<3>(rhof, 0); ilam[1] = adp_rt::df_seed<3>(slope, 1);
  rg[1] = D(mass); depth[1] = D(dz);
  adp3::graupel_fallspeed(P, C, 1, rf, nullptr, nullptr, nullptr, rg, nullptr, false, ib, ilam, depth, vt, vtn, nullptr, nullptr);
  return vt[1];
}
__device__ __forceinline__ float graupel_value(float x) { return x; }
__device__ __forceinline__ float graupel_value(rain_rt::DF32<1> x) { return x.v; }
__device__ __forceinline__ float project_speed(adp_rt::DF32<3> row, float, float) { return row.v; }
__device__ __forceinline__ rain_rt::DF32<1> project_speed(adp_rt::DF32<3> row,
    rain_rt::DF32<1> rhof, rain_rt::DF32<1> slope) {
  return rain_rt::df_tan<1>(row.v, row.d[0] * rhof.d[0] + row.d[1] * slope.d[0]);
}
"""


def _graupel_slope_from_mass(source: str) -> str:
    """Generate the one-moment size calculation from incoming concentration."""
    check = source.split("void graupel_check_and_update(", 1)[1].split("\n}", 1)[0]
    start = check.index("        ygra1 =")
    end = check.index("        ng[k] =", start)
    inverse = next(line.strip() for line in check.splitlines() if line.strip().startswith("ilamg[k] ="))
    rhs = inverse.removeprefix("ilamg[k] = ").removesuffix(";")
    body = check[start:end] + f"        return ({rhs}).d[0];"
    body = body.replace("rg[k]", "mass").replace("idx[k]", "PI(idx_bg1)").replace("tmax(", "stage_a_ops::tmax(").replace("tmin(", "stage_a_ops::tmin(")
    body = "\n".join("  " + line.strip() for line in body.splitlines())
    return """
// In the one-moment scheme the initial inverse slope depends only on
// concentration. Compose this row before rounding the stage boundary.
__device__ __forceinline__ double initial_graupel_slope_partial(const TempoParams& P, float rg) {
  using D = stage_a_rt::DF32<5>;
  const D mass = stage_a_rt::df_seed<5>(rg, 0);
  D ygra1, zans1, n0_exp, lam_exp, lamg;
""" + body + """
}
"""


def _graupel_sl_speed(source: str) -> str:
    """Use the generated vertical scan with the same wet-cell row in both sweeps."""
    start = source.index("void graupel_fallspeed(")
    end = source.index("\n}", start) + 2
    body = source[start:end]
    begin = body.index("  if (ktop_sedi)")
    wet = body.index("    if (rg[k] > PS(r1)) {") + len("    if (rg[k] > PS(r1)) {")
    dry = body.index("    } else {\n      vt[k] = vt[k + 1];", wet)
    scan = body[begin:wet] + """
      const auto row = graupel_speed_row(P, C, graupel_value(rhof[k]), graupel_value(rg[k]), idx[k],
                                         graupel_value(ilamg[k]), graupel_value(dz1d[k]));
      vt[k] = project_speed(row, rhof[k], ilamg[k]);
""" + body[dry:]
    scan = scan.replace("      vtn[k] = vtn[k + 1];\n", "").replace(" imax(", " ads_tl::imax(")
    return _GRAUPEL_SPEED_ROW + """
template<class D> __device__ __noinline__ void graupel_sl_speed(const TempoParams& P, const TempoCtx& C,
    int nz, const D* rhof, const D* rg, const int* idx, const D* ilamg, const D* dz1d,
    D* vt, int* substeps_sedi, int* ktop_sedi) {
  D dz_by_vt;
""" + scan


_DIRECT_POINTWISE = r"""
// Direct paths from the pointwise temperature and cloud mixing ratio to the
// four freeze/melt outputs. The cloud flux and all other paths run through
// the original stage sweeps. Both products use the same generated columns.
template<bool reverse, class Seed>
__device__ __forceinline__ void direct_pointwise(const float* blob, TempoCtx C, int nz, int ncol,
    const float* x_in, const float* ya_buf, const float* yb_buf, const unsigned char* did_micro,
    const Seed* direction, double* result) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long ntot = (long long)nz * ncol;
  if (idx >= ntot || !did_micro[idx % ncol]) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  constexpr int output[4] = {0,2,4,7};
  if (reverse && direction[idx] == 0 && direction[2*ntot+idx] == 0 &&
      direction[4*ntot+idx] == 0 && direction[7*ntot+idx] == 0) return;
  const float t = ya_buf[YA_TEMP*ntot+idx], qc = yb_buf[YB_QC_B*ntot+idx], qi = yb_buf[YB_QI_B*ntot+idx];
  double jt[4] = {1, 0, 0, 0}, jq[4] = {0, double(qc > PS(r1)), 0, 0};
  if (stage_c_phase_change(P, C, t, qc, qi)) {
    CellDual y[4];
    sc_wide_tci(P, C, stage_a_rt::df_seed<5>(t,0), CellDual(ya_buf[YA_RHO*ntot+idx]),
        CellDual(ya_buf[YA_OCP*ntot+idx]), CellDual(ya_buf[YA_LVAP*ntot+idx]),
        stage_a_rt::df_seed<5>(qc,1), CellDual(yb_buf[YB_NCTEN_B*ntot+idx]),
        CellDual(qi), CellDual(yb_buf[YB_NI_B*ntot+idx]), y, y+1, y+2, y+3);
    for (int r=0; r<4; ++r) { jt[r]=y[r].d[0]; jq[r]=y[r].d[1]; }
  }
  CellDual seeded[YA_NVAR];
  double tangent[4] = {};
  auto compose = [&](int field, int seed) {
    double bar = 0.0;
    for (int r=0; r<4; ++r) {
      const double coefficient = jt[r]*seeded[YA_TEMP].d[seed] + jq[r]*seeded[YA_QC_A].d[seed];
      if (reverse) bar += coefficient*direction[output[r]*ntot+idx];
      else tangent[r] += coefficient*direction[field*ntot+idx];
    }
    if (reverse) result[field*ntot+idx] += bar;
  };
  DIRECT_CELL_ROWS
  if (!reverse) for (int r=0; r<4; ++r) result[output[r]*ntot+idx] += tangent[r];
}
"""


_CLOUD_FLUX_PRODUCT = r"""
// A cloud droplet crosses one interface in the Eulerian cloud step. Contract
// that two-level mass tendency with its supplying pointwise cells and with
// the final cloud check before storing the returned derivative.
template<bool reverse, class Seed>
__device__ __noinline__ void cloud_flux_product(const float* blob, TempoCtx C, int nz, int ncol,
    const float* x_in, const float* ya_buf, const float* yb_buf, const unsigned short* flags,
    const unsigned char* any_cloud, const Seed* direction, double* result) {
  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol || !any_cloud[c] || nz < 2) return;
  const long long ntot = (long long)nz * ncol;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  // Use the original height scan to select the cloud fall layers.
  int top = 1;
  CLOUD_TOP_SCAN
  using D = stage_a_rt::DF32<9>;
  constexpr int output[4] = {0,2,4,7};
  for (int k = 1; k <= top; ++k) {
    const long long dest = (long long)(k-1)*ncol+c;
    D m[3], v[3], depth[3], density[3], rate[3]{}, flux[3]{};
    bool moving = false;
    for (int s = 0; s < 2; ++s) {
      const int pos=s+1, j=4*s;
      const long long at=dest+(long long)s*ncol;
      const float rc=ya_buf[YA_RC*ntot+at], w=x_in[2*ntot+at];
      const float dz=x_in[3*ntot+at], rho=ya_buf[YA_RHO*ntot+at];
      m[pos]=stage_a_rt::df_seed<9>(rc,j);
      depth[pos]=stage_a_rt::df_seed<9>(dz,j+3);
      density[pos]=stage_a_rt::df_seed<9>(rho, s==0 ? 8 : -1);
      v[pos]=D(0);
      if (k+s > top || rc <= PS(r1) || w >= 0.1f) continue;
      moving=true;
      bool wet[2]={false,(flags[at]&FL_LQCA)!=0};
      D factor[2],wind[2],mass[2],num[2],slope[2],dz_local[2],speed[2]{},nspeed[2]{};
      factor[1]=stage_a_rt::df_seed<9>(ya_buf[YA_RHOF*ntot+at],j+1);
      slope[1]=stage_a_rt::df_seed<9>(ya_buf[YA_ILAMC*ntot+at],j+2);
      wind[1]=D(w); mass[1]=m[pos]; num[1]=D(wet[1]?PS(nt_c_l):PS(nt_c_min)); dz_local[1]=depth[pos];
      int one=1;
      frozen_euler::cloud_fallspeed(P,C,1,factor,wind,wet,mass,num,slope,dz_local,speed,nspeed,&one);
      v[pos]=speed[1];
    }
    if (!moving) continue;
    frozen_euler::sedimentation<D>(P,C,2,m,v,depth,density,rate,D(PS(r1)),1,1,nullptr,flux);
    const D delta=rate[1]*C.global_dt;
    const float temp=ya_buf[YA_TEMP*ntot+dest], qc=yb_buf[YB_QC_B*ntot+dest], qi=yb_buf[YB_QI_B*ntot+dest];
    double weight[4]={0,double(qc>PS(r1)),0,0};
    if (stage_c_phase_change(P,C,temp,qc,qi)) {
      const auto jac=stage_c_phase_jacobian(P,C,temp,ya_buf[YA_RHO*ntot+dest],
          ya_buf[YA_OCP*ntot+dest],ya_buf[YA_LVAP*ntot+dest],qc,yb_buf[YB_NCTEN_B*ntot+dest],qi,
          yb_buf[YB_NI_B*ntot+dest],true);
      weight[0]=jac.t.d[0]; weight[1]=jac.qc.d[0]; weight[2]=jac.qi.d[0]; weight[3]=jac.ni.d[0];
    }
    double endpoint=0.0, pushed=0.0;
    if (reverse) for (int r=0;r<4;++r) endpoint+=weight[r]*direction[output[r]*ntot+dest];
    if (reverse && endpoint==0.0) continue;
    for (int s=0; s<2; ++s) {
      const int j=4*s;
      const long long idx=dest+(long long)s*ncol;
      if (reverse) result[3*ntot+idx]+=endpoint*delta.d[j+3];
      else pushed+=direction[3*ntot+idx]*delta.d[j+3];
      const double rho_partial=s==0 ? delta.d[8] : 0.0;
      if (delta.d[j]==0.0 && delta.d[j+1]==0.0 && delta.d[j+2]==0.0 && rho_partial==0.0) continue;
      CellDual seeded[YA_NVAR];
      auto compose = [&](int field,int seed) {
        const double coeff=delta.d[j]*seeded[YA_RC].d[seed] + delta.d[j+1]*seeded[YA_RHOF].d[seed]
                          +delta.d[j+2]*seeded[YA_ILAMC].d[seed] + rho_partial*seeded[YA_RHO].d[seed];
        if (reverse) result[field*ntot+idx]+=coeff*endpoint;
        else pushed+=coeff*direction[field*ntot+idx];
      };
      DIRECT_CELL_ROWS
    }
    if (!reverse) for (int r=0;r<4;++r) result[output[r]*ntot+dest]+=weight[r]*pushed;
  }
}
"""


def _rain_interface_kernels(driver: str, helpers: str) -> str:
    """Expose both the stand-alone and composed derivative of the first remap."""
    rows = (("YA_QS_A", "snow_residual"), ("YA_RS", "snow_concentration"), ("YA_SMOC", "snow_ratio"),
            ("YA_QC_A", "cloud_mixing_ratio"), ("YA_QR_A", "mass"), ("YA_NR_AQ", "number"),
            ("YA_RR", "rain_mass"), ("YA_NR", "rain_number"), ("YA_QG_A", "graupel_mass"),
            ("YA_RG", "graupel_concentration"), ("YA_ILAMG", "graupel_slope"))
    projects = []
    direct_rows = []
    initial_row = []
    ice_rows = []
    rain_rows = []
    for group in ("p0_df5", "p1_df5"):
        kernel = driver.split("tempo_f32_stage_a_ad_" + group + "(", 1)[1].split("\n}", 1)[0]
        call = "tempo_stage_a_dual(P, C," + kernel.split("tempo_stage_a_dual(P, C,", 1)[1].split(
            "ya, nullptr, carry_rain);", 1)[0] + "seeded, nullptr, true);"
        projects.extend((call, "if (snow) compose_snow_inputs(P, C, seeded);"))
        seeds = re.findall(r"df_seed<5>\(x_in\[(\d+) \* ntot \+ idx\], (\d)\)", call)
        if sorted(seed for _, seed in seeds) != list("01234"):
            raise RuntimeError(f"unrecognized Stage A seed layout in {group}")
        direct_rows.append(call)
        initial_row.append(call)
        ice_rows.append(call)
        rain_rows.append(call)
        for field, seed in seeds:
            direct_rows.append(f"compose({field}, {seed});")
            slot = int(field) if int(field) < 2 else int(field) - 2
            for row, var in (("ICE_QI", "YA_QI_A"), ("ICE_NI_AQ", "YA_NI_AQ"), ("ICE_RI", "YA_RI"),
                             ("ICE_NI", "YA_NI"), ("ICE_RHO", "YA_RHO"), ("ICE_RHOF", "YA_RHOF")):
                ice_rows.append(f"rows[({row} * 10LL + {slot}) * count + i] = seeded[{var}].d[{seed}];")
            for row, var in (("RAIN_MIX", "YA_QR_A"), ("RAIN_NUMBER", "YA_NR_AQ"), ("RAIN_RR", "YA_RR"),
                             ("RAIN_NR", "YA_NR"), ("RAIN_SLOPE", "YA_ILAMR"), ("RAIN_RHO", "YA_RHO"), ("RAIN_RHOF", "YA_RHOF")):
                rain_rows.append(f"rows[({row} * 10LL + {slot}) * count + i] = seeded[{var}].d[{seed}];")
            initial_row.append(f"row[{slot} * ntot + idx] = seeded[ROW_SLOT].d[{seed}];")
            for slot, acc in rows:
                projects.append(f"{acc} += seeded[{slot}].d[{seed}] * xdot_in[{field} * ntot + idx];")
    driver = driver.replace("SL_PROJECT_CELL_ROWS", "\n    ".join(projects))
    driver += """
extern "C" __global__ void tempo_f32_initial_graupel_row(
    const float* blob, TempoCtx C, int nz, int ncol, const float* x_in,
    const unsigned short* flags, float* row) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long ntot = (long long)nz * ncol;
  if (idx >= ntot || !(flags[idx] & FL_LQGA)) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  CellDual seeded[YA_NVAR];
""" + "\n  ".join(initial_row).replace("ROW_SLOT", "YA_RG") + "\n}\n"
    slope_row = "\n  ".join(initial_row).replace("ROW_SLOT", "YA_ILAMI")
    driver += """
extern "C" __global__ void tempo_f32_initial_ice_slope(
    const float* blob, TempoCtx C, int nz, int ncol, const float* x_in, const float* ya, float* row) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long ntot = (long long)nz * ncol;
  if (idx >= ntot) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  if (ya[YA_RI * ntot + idx] <= PS(r1)) return;
  CellDual seeded[YA_NVAR];
""" + slope_row + "\n}\n"
    for species, partials in (("ice", ice_rows), ("rain", rain_rows)):
        driver += """
extern "C" __global__ void tempo_f32_initial_SPECIES_inputs(
    const float* blob, TempoCtx C, int nz, int ncol, const float* x_in,
    const int* cells, int count, float* rows) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const long long idx = cells[i], ntot = (long long)nz * ncol;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  CellDual seeded[YA_NVAR];
""".replace("SPECIES", species) + "\n  ".join(partials) + "\n}\n"

    kernels = ("stage_a_tl", "stage_a_ad_p0_df3", "stage_a_ad_p0_df5",
               "stage_a_ad_p1_df5", "stage_b_tl", "sedi_rain_sl_ad", "sedi_graupel_sl_ad", "sedi_snow_ad")
    other_depth_pullbacks = ("sedi_cloud_ad", "sedi_ice_ad", "sedi_rain_eul_ad", "sedi_graupel_eul_ad")
    for suffix in (*kernels, *other_depth_pullbacks):
        name = "tempo_f32_" + suffix
        pos = driver.index(name + "(")
        start = driver.rindex('extern "C" __global__', 0, pos)
        end_sig = driver.index(") {", pos)
        end = driver.index("\n}", end_sig) + 2
        signature = driver[pos + len(name) + 1:end_sig]
        args = ", ".join(param.split()[-1] for param in signature.split(","))
        prefix = driver[start:pos]
        body = driver[end_sig + 1:end]
        # Each exported wrapper uses the exact same ABI as the implementation.
        params = name.upper() + "_PARAMS"
        declaration = "#define " + params + " " + signature.replace("\n", " \\\n")
        stage_a_result = suffix.startswith("stage_a_ad_")
        stage_a_direction = suffix == "stage_a_tl"
        result_kernel = stage_a_result or suffix.startswith("sedi_")
        direction_kernel = suffix in ("stage_a_tl", "stage_b_tl")
        scalar_param, impl_params = "", params
        if result_kernel:
            scalar_param = ", class Result"
            impl_params = signature.replace("float* __restrict__ xbar_out", "Result* __restrict__ xbar_out")
        elif direction_kernel:
            scalar_param = ", class Direction"
            impl_params = signature.replace("float* __restrict__ xdot_in", "Direction* __restrict__ xdot_in")
        if suffix == "stage_b_tl":
            impl_params += ", const float* yb_buf = nullptr, double* ice_result = nullptr"
        if suffix == "sedi_ice_ad":
            # The wide entry receives just the contiguous ice mass and number slots.
            scalar_param += ", class IceSeed"
            impl_params += ", const float* ice_slope = nullptr"
            target = "yabar_buf[(long long)YA_ILAMI * ntot + idx] += ilami_bar[k];"
            body = body.replace(target, """if (ice_slope && C.semi_sedi_flag < 2) {
      if (ilami_bar[k] != 0.0) for (int j = 0; j < 10; ++j) {
        const int field = j < 2 ? j : j + 2;
        xbar_out[field * ntot + idx] += ice_slope[j * ntot + idx] * ilami_bar[k];
      }
    } else """ + target)
            impl_params = impl_params.replace("const float* __restrict__ ybbar_buf",
                                              "const IceSeed* __restrict__ ybbar_buf")
            for slot in ("YB_QI_B", "YB_NI_B"):
                old = f"ybbar_buf[(long long){slot} * ntot + idx]"
                body = body.replace(old, f"ybbar_buf[(long long)({slot}-YB_QI_B) * ntot + idx]")
            full_args = args.replace("ybbar_buf", "ybbar_buf + (long long)YB_QI_B * nz * ncol")
        else:
            full_args = args
        if stage_a_result:
            impl_params += ", const double* vapor = nullptr"
            body = body.replace("if (!any_yb) return;", "if (!any_yb && (!vapor || vapor[idx] == 0.0)) return;")
            body = body.replace("const float w = yb[m];",
                                "const double w = (vapor && m == YA_QV) ? vapor[idx] : yb[m];")
        elif stage_a_direction:
            impl_params += ", double* vapor = nullptr"
            body = body.replace("if (!did_micro[c]) return;", """if (!did_micro[c]) {
    if (vapor) vapor[idx] = xdot_in[4 * ntot + idx];
    return;
  }""")
            # The native final product already includes the pointwise cloud row.
            body = body.replace("const bool cloud = ", "const bool cloud = !vapor && (").replace(
                "x_in[5 * ntot + idx] > 0.0f;", "x_in[5 * ntot + idx] > 0.0f);")
            marker = "  for (int m = 0; m < YA_NVAR; ++m) yadot_buf"
            body = body.replace(marker, "  if (vapor) vapor[idx] = ya[YA_QV].d[0];\n" + marker)
        if suffix == "stage_b_tl":
            impl_params += ", double* graupel_result = nullptr, const float* graupel_row = nullptr, const float* ice_slope = nullptr"
        elif suffix == "sedi_graupel_sl_ad":
            impl_params += ", const double* graupel_seed = nullptr, const float* qg_final = nullptr, const float* graupel_row = nullptr"
        if suffix in ("stage_b_tl", "sedi_ice_ad"):
            impl_params += ", TransportInputs ice_inputs = {}"
            impl_params += (", double* surface_result = nullptr" if suffix == "stage_b_tl"
                            else ", const double* surface_seed = nullptr")
        if suffix == "sedi_rain_sl_ad":
            impl_params += ", const double* rain_seed = nullptr, const float* final_fields = nullptr"
        if suffix in ("stage_b_tl", "sedi_rain_sl_ad"):
            impl_params += ", TransportInputs rain_inputs = {}"
        impl = (f"template<bool carry_rain{scalar_param}>\n__device__ __forceinline__ void {name}_impl("
                f"{impl_params}){body}")
        modes = (("", "false"),) if suffix in other_depth_pullbacks else (("", "false"), ("_coupled", "true"))
        entries = [f"{prefix}{name}{label}({params}) {{\n  {name}_impl<{flag}>({full_args});\n}}"
                   for label, flag in modes]
        if direction_kernel:
            # The model supplies a binary64 direction. Read it directly for the
            # projection and round once at the stored stage output.
            native = signature.replace("float* __restrict__ xdot_in", "double* __restrict__ xdot_in")
            entries.append(f"{prefix}{name}_native({native}) {{\n  {name}_impl<true>({args});\n}}")
        if suffix == "stage_b_tl":
            for label, sig in (("_ice", signature), ("_native_ice", native)):
                entries.append(f"{prefix}{name}{label}({sig}, const float* yb, double* result) {{\n"
                               f"  {name}_impl<true>({args}, yb, result);\n}}")
                entries.append(f"{prefix}{name}{label}_graupel({sig}, const float* yb, double* result) {{\n"
                               f"  {name}_impl<true>({args}, yb, result, result + 6LL * nz * ncol);\n}}")
                entries.append(f"{prefix}{name}{label}_graupel_row({sig}, const float* yb, double* result, const float* row) {{\n"
                               f"  {name}_impl<true>({args}, yb, result, result + 6LL * nz * ncol, row);\n}}")
                entries.append(f"{prefix}{name}{label}_transport_rows({sig}, const float* yb, double* result, const float* row, const float* slope) {{\n"
                               f"  {name}_impl<true>({args}, yb, result, result + 6LL * nz * ncol, row, slope);\n}}")
                entries.append(f"{prefix}{name}{label}_row({sig}, const float* yb, double* result, const float* row) {{\n"
                               f"  {name}_impl<true>({args}, yb, result, result + (long long)6 * nz * ncol, row);\n}}")
                entries.append(f"{prefix}{name}{label}_inputs({sig}, const float* yb, double* result, const float* row, const float* slope, "
                               "const float* rows, const int* offset, int count) {\n"
                               f"  {name}_impl<true>({args}, yb, result, result + (long long)6 * nz * ncol, row, slope, "
                               "{rows, offset, count});\n}")
                entries.append(f"{prefix}{name}{label}_wet({sig}, const float* yb, double* result, const float* row, const float* slope, "
                               "const float* ice, const int* io, int ni, const float* rain, const int* ro, int nr) {\n"
                               f"  {name}_impl<true>({args}, yb, result, result + 6LL * nz * ncol, row, slope, "
                               "{ice, io, ni}, nullptr, {rain, ro, nr});\n}")
                entries.append(f"{prefix}{name}{label}_wet_surface({sig}, const float* yb, double* result, const float* row, const float* slope, "
                               "const float* ice, const int* io, int ni, const float* rain, const int* ro, int nr, double* surface) {\n"
                               f"  {name}_impl<true>({args}, yb, result, result + 6LL * nz * ncol, row, slope, "
                               "{ice, io, ni}, surface, {rain, ro, nr});\n}")

                entries.append(f"{prefix}{name}{label}_inputs_surface({sig}, const float* yb, double* result, const float* row, "
                               "const float* rows, const int* offset, int count, double* surface_result) {\n"
                               f"  {name}_impl<true>({args}, yb, result, result + (long long)6 * nz * ncol, row, nullptr, "
                               "{rows, offset, count}, surface_result);\n}")
                entries.append(f"{prefix}{name}{label}_inputs_surface_slope({sig}, const float* yb, double* result, const float* row, const float* slope, "
                               "const float* rows, const int* offset, int count, double* surface_result) {\n"
                               f"  {name}_impl<true>({args}, yb, result, result + (long long)6 * nz * ncol, row, slope, "
                               "{rows, offset, count}, surface_result);\n}")

        if result_kernel:
            # Accumulate terminal contractions directly in the binary64 result.
            # Stand-alone kernel callers retain their float32 output buffers.
            wide_signature = signature.replace("float* __restrict__ xbar_out", "double* __restrict__ xbar_out")
            entries.append(f"{prefix}{name}_result({wide_signature}) {{\n  {name}_impl<true>({full_args});\n}}")
            if suffix == "sedi_ice_ad":
                sig = wide_signature.replace("const float* __restrict__ ybbar_buf",
                                             "const double* __restrict__ ybbar_buf")
                entries.append(f"{prefix}{name}_ice_result({sig}) {{\n  {name}_impl<true>({args});\n}}")
                entries.append(f"{prefix}{name}_ice_result_slope({sig}, const float* slope) {{\n"
                               f"  {name}_impl<true>({args}, slope);\n}}")
                entries.append(f"{prefix}{name}_input_result({sig}, const float* slope, const float* rows, const int* offset, int count) {{\n"
                               f"  {name}_impl<true>({args}, slope, {{rows, offset, count}});\n}}")

                entries.append(f"{prefix}{name}_input_surface_result({sig}, const float* rows, const int* offset, int count, const double* surface_seed) {{\n"
                               f"  {name}_impl<true>({args}, nullptr, {{rows, offset, count}}, surface_seed);\n}}")
                entries.append(f"{prefix}{name}_input_surface_result_slope({sig}, const float* slope, const float* rows, const int* offset, int count, const double* surface_seed) {{\n"
                               f"  {name}_impl<true>({args}, slope, {{rows, offset, count}}, surface_seed);\n}}")

        # Water vapor is final at Stage A. Its identity paths through B and C
        # can go directly to the public result and from the caller's cotangent.
        if stage_a_direction or stage_a_result:
            if stage_a_direction:
                variants = (("_vapor", signature), ("_native_vapor", native))
                param = "double* vapor"
            else:
                variants = (("_vapor_result", wide_signature),)
                param = "const double* vapor"
            for label, sig in variants:
                entries.append(f"{prefix}{name}{label}({sig}, {param}) {{\n"
                               f"  {name}_impl<true>({args}, vapor);\n}}")
        if suffix in ("stage_b_tl", "sedi_graupel_sl_ad"):
            if suffix == "stage_b_tl":
                extra, names = "double* graupel_result", "nullptr, nullptr, graupel_result"
            else:
                extra = "const double* graupel_seed, const float* qg_final"
                names = "graupel_seed, qg_final"
            variants = (("_graupel", signature), ("_native_graupel", native)) if direction_kernel else (
                ("_graupel", signature), ("_graupel_result", wide_signature))
            for label, sig in variants:
                entries.append(f"{prefix}{name}{label}({sig}, {extra}) {{\n"
                               f"  {name}_impl<true>({args}, {names});\n}}")
                if direction_kernel or sig == wide_signature:
                    entries.append(f"{prefix}{name}{label}_row({sig}, {extra}, const float* row) {{\n"
                                   f"  {name}_impl<true>({args}, {names}, row);\n}}")
        if suffix == "sedi_rain_sl_ad":
            ext = "const double* rain_seed, const float* final_fields"
            entries.append(f"{prefix}{name}_terminal({wide_signature}, {ext}) {{\n"
                           f"  {name}_impl<true>({args}, rain_seed, final_fields);\n}}")
            entries.append(f"{prefix}{name}_wet_terminal({wide_signature}, {ext}, const float* rows, const int* offset, int count) {{\n"
                           f"  {name}_impl<true>({args}, rain_seed, final_fields, {{rows, offset, count}});\n}}")
        generated = "\n".join([declaration, impl, *entries, "#undef " + params])
        driver = driver[:start] + generated + driver[end:]
    # Stage C can project straight to/from the native result and seed arrays.
    for suffix, field in (("tl", "ydot_out_3d"), ("ad", "ybar_3d")):
        name = "tempo_f32_stage_c_" + suffix
        prefix = 'extern "C" __global__ void '
        start = driver.index(prefix + name + "(")
        sig_start = start + len(prefix + name + "(")
        sig_end = driver.index(") {", sig_start)
        end = driver.index("\n}", sig_end) + 2
        signature = driver[sig_start:sig_end]
        body = driver[sig_end + 1:end]
        if suffix == "ad":
            body = re.sub(r"const float (g\w+\s*= ybar_3d)", r"const Scalar \1", body)
            body = body.replace("float rho_bar =", "Scalar rho_bar =")
        field_type = "float* __restrict__ " + field
        params = signature.replace(field_type, "Scalar* __restrict__ " + field)
        args = ", ".join(param.split()[-1] for param in signature.split(","))
        if suffix == "tl":
            params += ", bool final_pointwise_outputs = false, bool final_ice = false"
            assignment = "ydot_out_3d[6 * ntot + idx] = qg_o.d[0];"
            body = body.replace(assignment, """if (final_pointwise_outputs) {
    const float dq = final_graupel_partial(P, C, rho_d.v, yb_buf[(long long)YB_QG_B * ntot + idx]);
    ydot_out_3d[6 * ntot + idx] = dq == 0.0f ? 0.0 : dq * ydot_out_3d[6 * ntot + idx];
  } else { """ + assignment + " }")
            body = body.replace("ydot_out_3d[1 * ntot + idx] =", "if (!final_pointwise_outputs) ydot_out_3d[1 * ntot + idx] =")
        if suffix == "ad":
            params += ", double* ice_bar = nullptr"
        impl = f"template<class Scalar>\n__device__ __forceinline__ void {name}_impl({params}){body}"
        entries = []
        for label, scalar in (("", "float"), ("_native", "double")):
            sig = signature.replace(field_type, scalar + "* __restrict__ " + field)
            entries.append(f"{prefix}{name}{label}({sig}) {{\n  {name}_impl({args});\n}}")
            if suffix == "ad":
                entries.append(f"{prefix}{name}{label}_ice({sig}, double* ice_bar) {{\n"
                               f"  {name}_impl({args}, ice_bar);\n}}")
        if suffix == "tl":
            sig = signature.replace(field_type, "double* __restrict__ " + field)
            entries.append(f"{prefix}{name}_final({sig}) {{\n  {name}_impl({args}, true);\n}}")
            entries.append(f"{prefix}{name}_final_ice({sig}) {{\n  {name}_impl({args}, true, true);\n}}")
        driver = driver[:start] + "\n".join([impl, *entries]) + driver[end:]
    direct = _DIRECT_POINTWISE.replace("DIRECT_CELL_ROWS", "\n  ".join(direct_rows))
    cloud_speed = helpers.split("void cloud_fallspeed(", 1)[1]
    scan = cloud_speed.split("hgt = 0.0;", 1)[1].split("  for (int k = *ktop_sedi", 1)[0]
    scan = _narrow_literals(scan).replace("*ktop_sedi", "top")
    scan = scan.replace("rc[k]", "ya_buf[YA_RC*ntot + (long long)(k-1)*ncol + c]")
    scan = scan.replace("dz1d[k]", "x_in[3*ntot + (long long)(k-1)*ncol + c]")
    cloud = _CLOUD_FLUX_PRODUCT.replace("CLOUD_TOP_SCAN", "float hgt = 0.0f;" + scan)
    direct += cloud.replace("DIRECT_CELL_ROWS", "\n      ".join(direct_rows))
    for suffix, reverse in (("tl", "false"), ("ad", "true")):
        for name, scalar in (("f32", "float"), ("native", "double")):
            direct += f"""
extern "C" __global__ void tempo_f32_direct_{suffix}_{name}(const float* blob, TempoCtx C, int nz, int ncol,
    const float* x, const float* ya, const float* yb, const unsigned char* did, const {scalar}* seed, double* result) {{
  direct_pointwise<{reverse}>(blob, C, nz, ncol, x, ya, yb, did, seed, result);
}}
extern "C" __global__ void tempo_f32_cloud_flux_{suffix}_{name}(const float* blob, TempoCtx C, int nz, int ncol,
    const float* x, const float* ya, const float* yb, const unsigned short* flags, const unsigned char* any_cloud,
    const {scalar}* seed, double* result) {{
  cloud_flux_product<{reverse}>(blob, C, nz, ncol, x, ya, yb, flags, any_cloud, seed, result);
}}
"""
    # Ice precipitation is a public identity output. The Eulerian flux can
    # place it directly in the native result and consume its original seed.
    # The raw float32 ice flux still supplies the other surface diagnostics.
    for suffix in ("tl", "ad"):
        name = "tempo_f32_sfc_" + suffix
        start = driver.index('extern "C" __global__ void ' + name + "(")
        end = driver.index("\n}", start) + 2
        body = driver[start:end].replace(name + "(", name + "_final_ice(")
        if suffix == "tl":
            body = body.replace("float* __restrict__ sfcdot_out", "double* __restrict__ sfcdot_out")
            body = body.replace("sfcdot_out[(long long)m * ncol + c] = o6[m].d[0];",
                                "if (m != SFC_ICE) sfcdot_out[(long long)m * ncol + c] = (float)o6[m].d[0];")
        else:
            body = body.replace("  for (int j = 0; j < 5; ++j)", "  g[SFC_ICE] = 0.0f;\n  for (int j = 0; j < 5; ++j)")
        driver += "\n" + body + "\n"
    return driver + direct


def _compose_sl_updates(helpers: str, tape: str) -> tuple[str, str]:
    """Differentiate the carry between two substeps with one cell Jacobian.

    The remap tape owns the path through the new concentration. The preceding
    check owns the paths through the old concentration, density and mixing
    ratio. Both use the tendency and update expressions from the forward.
    """
    sl = helpers.split("void semilagrangian_sedimentation(", 1)[1].split("\n}", 1)[0]
    lhs = "xten[k] = xten[k] + "
    expr = sl.split(lhs, 1)[1].split(";", 1)[0]
    update = "qr1d[k] + qrten[k] * C.global_dt"
    for field, rate in (("qr1d", "qrten"), ("qg1d", "qgten")):
        stmt = f"{field}[k] = " + update.replace("qr1d", field).replace("qrten", rate) + ";"
        if stmt not in helpers:
            raise RuntimeError(f"missing SL mixing-ratio update: {stmt}")

    cell_expr = expr.replace("xr[k]", "xr_new").replace("rr_save[k]", "xr_old")
    driver = _DRIVERS_CUH.replace("SL_TENDENCY_EXPR", cell_expr).replace(
        "SL_UPDATE_EXPR", update.replace("qr1d[k]", "q").replace("qrten[k]", "tendency"))
    remap_expr = expr.replace("rr_save[k]", "ads_rt::ARf(rr_save[k].v)").replace(
        "orho", "ads_rt::ARf(orho.v)")
    line = lhs + expr + ";"
    if tape.count(line) != 1 or tape.count(_TEMPO_WORK_START) != 1:
        raise RuntimeError("SL tendency split no longer matches the generated tape")
    tape = tape.replace(_TEMPO_WORK_START, _TEMPO_WORK_START + "\n  SLRemapped* next;")
    tape = tape.replace(line, (
        "if (W.next) {\n"
        "      W.next->levels = k;\n"
        "      W.next->value[k] = xr[k].v;\n"
        f"      {lhs}{remap_expr};\n"
        "    } else {\n"
        f"      {line}\n"
        "    }"))
    return tape, _rain_interface_kernels(driver, helpers)



# Kernels whose top-level per-level arrays live in the per-thread kernel slab instead of the thread stack. The driver
# reserves the largest kernel stack for every thread the card can hold, so these arrays cost card memory on every
# card for the whole TEMPO call. Moving them changes storage only: every expression is the same.
_SLAB_KERNELS = ("tempo_f32_stage_b_tl_impl", "tempo_f32_sedi_ice_ad_impl", "tempo_f32_sedi_snow_ad_impl",
                 "tempo_f32_sedi_rain_sl_ad_impl", "tempo_f32_sedi_cloud_ad_impl",
                 "tempo_f32_sedi_graupel_sl_ad_impl")
_SLAB_TYPES = {"float": "float", "double": "double", "int": "int", "D1": "adp_rt::DF32<1>"}
_SLAB_HEADER = r"""
// Per-thread slab for kernel-level column arrays (see _SLAB_KERNELS in the generator). The fast twin sets
// tempo_kern_slab and tempo_kern_slab_stride (bytes per thread, tempo_kern_slab_bytes below) before each launch.
__host__ __device__ constexpr unsigned long long tempo_ks16(unsigned long long x) { return (x + 15ull) & ~15ull; }
extern "C" __device__ unsigned char* tempo_kern_slab = nullptr;
extern "C" __device__ unsigned long long tempo_kern_slab_stride = 0;
struct KernSlab {
  unsigned char* p;
  template<class T> __device__ __forceinline__ T* array() {
    T* r = reinterpret_cast<T*>(p); p += tempo_ks16(sizeof(T) * TEMPO_NZP); return r;
  }
  template<class T, int D> __device__ __forceinline__ T (*array2())[TEMPO_NZP] {
    T (*r)[TEMPO_NZP] = reinterpret_cast<T (*)[TEMPO_NZP]>(p); p += tempo_ks16(sizeof(T) * TEMPO_NZP * D); return r;
  }
  template<class T> __device__ __forceinline__ T& take() {
    T* r = reinterpret_cast<T*>(p); p += tempo_ks16(sizeof(T)); return *r;
  }
};
__device__ __forceinline__ KernSlab kern_slab() {
  const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  return KernSlab{tempo_kern_slab + t * (long long)tempo_kern_slab_stride};
}
"""


def _slab_kernel_locals(src: str) -> str:
    import re
    decl = re.compile(r"^  (float|double|int|D1) ((?:[A-Za-z_]\w*(?:\[[A-Z_]+\])?\[TEMPO_NZP\](?:, )?)+);$")
    one = re.compile(r"([A-Za-z_]\w*)(?:\[([A-Z_]+)\])?\[TEMPO_NZP\]")
    sizes = []
    anchor = "using SLCellDual = adp_rt::DF32<3>;"
    assert src.count(anchor) == 1
    src = src.replace(anchor, _SLAB_HEADER + anchor)
    for name in _SLAB_KERNELS:
        start = src.index("void " + name + "(")
        body0 = src.index(") {\n", start) + 4
        end = src.index("\n}\n", body0)
        lines = src[body0:end].split("\n")
        terms = []
        moved = 0
        for i, line in enumerate(lines):
            m = decl.match(line)
            if not m:
                continue
            typ = m.group(1)
            parts = []
            for var, dim in one.findall(m.group(2)):
                if dim:
                    parts.append(f"{typ} (*{var})[TEMPO_NZP] = ks.array2<{typ}, {dim}>();")
                    terms.append(f"tempo_ks16(sizeof({_SLAB_TYPES[typ]}) * TEMPO_NZP * {dim})")
                else:
                    parts.append(f"{typ}* {var} = ks.array<{typ}>();")
                    terms.append(f"tempo_ks16(sizeof({_SLAB_TYPES[typ]}) * TEMPO_NZP)")
                moved += 1
            lines[i] = "  " + " ".join(parts)
        assert moved, name
        # the slab handle first: every moved declaration follows it in the body
        body = "  KernSlab ks = kern_slab();\n" + "\n".join(lines)
        src = src[:body0] + body + src[end:]
        sizes.append(f"({' + '.join(terms)})")
    total = sizes[0]
    for t in sizes[1:]:
        total = f"({total} > {t} ? {total} : {t})"
    src += ("\n// Bytes per thread of the kernel slab: the largest of the kernels above.\n"
            f'extern "C" __device__ unsigned long long tempo_kern_slab_bytes = {total};\n')
    return src


def generate_fast_f32_source(check: bool = True) -> tuple[str, dict]:
    from gpuwm.core.tempo_runtime import composed_source

    d = kernel_dir()
    if check:
        check_pins(d)
    forward = composed_source('#include "tempo_column.cuh"\n', d)

    # The two saturation curves as the binary32 forward sums them, about -60 C.  About 0 C, in binary32, the reverse took
    # the vapour over ice 1 percent too high on average at 193 to 200 K (5 at most) and over water 0.045 too low.
    from gpuwm.core.tempo_fast import ice_saturation, liquid_saturation
    lines = ice_saturation(liquid_saturation(forward)).split("\n")
    start_idx = next(i for i, l in enumerate(lines) if l.startswith(START_MARKER))
    prefix_raw = "\n".join(lines[:start_idx])
    active_raw = "\n".join(lines[start_idx:])

    if prefix_raw.count(_MATH_START) != 1 or prefix_raw.count(_MATH_END) != 1:
        raise RuntimeError("tempo_common.cuh math markers drifted")
    a, b = prefix_raw.index(_MATH_START), prefix_raw.index(_MATH_END)
    prefix_f32 = prefix_raw[:a] + _MATH_F32_SFU + prefix_raw[b:]
    prefix_f32 = _strip_pragma_and_undef(prefix_f32)
    prefix_f32 = _narrow_literals(prefix_f32)
    prefix_f32, _ = _rewrite_ident(prefix_f32, {"double": "float"})

    if active_raw.count(_ANCHOR_MAIN_START) != 1:
        raise RuntimeError("tempo_main_column anchor not found once")
    helpers_raw = active_raw[:active_raw.index(_ANCHOR_MAIN_START)]

    ns_adp_f,   rw1 = _make_ns("adp_f",   helpers_raw, "float",           cell1=True,  sedi_only=False, using_rt=None)
    ns_adp1,    rw2 = _make_ns("adp1",    helpers_raw, "adp_rt::DF32<1>", cell1=True,  sedi_only=False, using_rt="adp_rt")
    ns_adp3,    rw3 = _make_ns("adp3",    helpers_raw, "adp_rt::DF32<3>", cell1=True,  sedi_only=False, using_rt="adp_rt")
    ns_adp5,    rw4 = _make_ns("adp5",    helpers_raw, "adp_rt::DF32<5>", cell1=True,  sedi_only=False, using_rt="adp_rt")
    ns_stage_a, rw_cell = _make_ns(
        "stage_a_ops", helpers_raw, "stage_a_rt::DF32<5>", cell1=True, sedi_only=False,
        using_rt="stage_a_rt",
    )
    ns_stage_a = _phase_transfer_interval(ns_stage_a)
    ns_ads_f,   rw5 = _make_ns("ads_f",   helpers_raw, "float",           cell1=False, sedi_only=True,  using_rt=None)
    ns_ads_tl,  rw6 = _make_ns("ads_tl",  helpers_raw, "adp_rt::DF32<1>", cell1=False, sedi_only=True,  using_rt="adp_rt")
    ns_ads_df7, rw7 = _make_ns("ads_df7", helpers_raw, "adp_rt::DF32<7>", cell1=False, sedi_only=True,  strip_sl=True, forceinline_sedi=True, using_rt="adp_rt")
    ns_ads_ad,  rw8 = _make_ns("ads_ad",  helpers_raw, "ads_rt::ARf",     cell1=False, sedi_only=True,  sl_only=True,  forceinline_sedi=True, using_rt="ads_rt")

    ns_ads_tl = _project_rain_fallspeed(_factor_sl_integrals(ns_ads_tl, tangent=True))
    ns_ads_ad = _factor_sl_integrals(ns_ads_ad, tangent=False)
    ns_ads_ad, driver = _compose_sl_updates(helpers_raw, ns_ads_ad)

    src = "\n".join([
        "// GENERATED by gpuwm.ad.gfs_v17.analytical.tempo325_ad_fast from unmodified engine TEMPO v3.2.5 forward.",
        "// REAL UNREGULARIZED TEMPO v3.2.5 — ZERO hand-written adjoints, ZERO regularized shortcuts, FP32 checkpoints.",
        f"// forward composed sha256 {hashlib.sha256(forward.encode()).hexdigest()}",
        prefix_f32,
        _dual_support("adp_rt", "float"),
        _dual_support("stage_a_rt", "double").replace("float x, float dx", "float x, double dx"),
        # The remap tape stores two float32 division partials. Use those
        # same partials in the tangent before accumulating in binary64.
        _dual_support("rain_rt", "double").replace("float x, float dx", "float x, double dx").replace(
            "(a.d[m] - q * b.d[m]) * inv", "inv * a.d[m] + (-q * inv) * b.d[m]"),
        _SUPPORT_CUH,
        ns_stage_a,
        ns_adp_f,
        ns_adp1,
        ns_adp3,
        ns_adp5,
        ns_ads_f,
        _RAIN_FALL_JACOBIAN,
        ns_ads_tl,
        _rain_remap_tangent(ns_ads_tl),
        _frozen_euler_ops(ns_ads_tl),
        _graupel_sl_speed(ns_ads_tl),
        _graupel_slope_from_mass(ns_stage_a),
        ns_ads_df7,
        ns_ads_ad,
        driver,
    ]) + "\n"
    src = _slab_kernel_locals(src)

    manifest = {
        "schema": "ad.tempo325_analytical_f32/v5",
        "version": VERSION,
        "regularized": False,
        "held_precip": False,
        "generator": "gpuwm.ad.gfs_v17.analytical.tempo325_ad_fast",
        "forward_files": forward_digests(d),
        "forward_composed_sha256": hashlib.sha256(forward.encode()).hexdigest(),
        "type_rewrites": rw1 + rw2 + rw3 + rw4 + rw5 + rw6 + rw7 + rw8 + rw_cell,
        "output_sha256": hashlib.sha256(src.encode()).hexdigest(),
        "output_bytes": len(src),
    }
    return src, manifest


def save_generated_cu(out_path: str | Path | None = None, *, check: bool = True) -> Path:
    path = Path(out_path) if out_path is not None else Path(__file__).resolve().parents[4] / "tools/ad/gfsv17/tempo325_ad_fast.cu"
    src, _ = generate_fast_f32_source(check=check)
    path.write_text(src, encoding="utf-8")
    return path


# Sub-step depth the semi-Lagrangian scratch held as a fixed size before 3.0.9. It stays the floor,
# so a case whose columns all fit uses the same depth and chunk as before.
SL_SUB_BASE = 10
# The largest per-thread tape the mini-tape can address (its id limit, 16384).
SL_SLAB_MAX = 16384


def sl_scratch_plan(chunk_cap: int, n: int, recorded_max_sub: int) -> tuple[int, int]:
    """Scratch depth and column chunk for the Stage B semi-Lagrangian adjoint kernels.

    The depth covers the deepest column the forward run recorded (it has no fixed upper bound:
    TEMPO takes as many sub-steps as fall speed, time step and layer depth demand). When the
    depth grows past SL_SUB_BASE, the chunk shrinks in proportion, so the scratch never takes
    more card memory than the old fixed 10-deep scratch did.
    """
    depth = max(SL_SUB_BASE, int(recorded_max_sub))
    chunk = min(int(chunk_cap), int(n))
    if depth > SL_SUB_BASE:
        chunk = max(32, (chunk * SL_SUB_BASE // depth) // 32 * 32)
    return depth, chunk


_CTX_F32_DTYPE = np.dtype([
    ("global_dt", "<f4"), ("global_inverse_dt", "<f4"),
    ("aerosolaware_flag", "<i4"), ("hailaware_flag", "<i4"),
    ("semi_sedi_flag", "<i4"), ("refl10cm_from_melting_flag", "<i4"),
    ("turn_off_micro_flag", "<i4"), ("cloud_condensation_flag", "<i4"),
    ("refl10cm_flag", "<i4"), ("re_cloud_flag", "<i4"),
    ("re_ice_flag", "<i4"), ("re_snow_flag", "<i4"),
    ("max_hail_diameter_flag", "<i4"), ("first_call_main", "<i4"),
    ("hailhyperaware_flag", "<i4"), ("diagnostic_aerosols_flag", "<i4"),
    ("rain_snow_closed_flag", "<i4"), ("semi_sedi_decfl", "<i4"),
])


def _ctx_to_f32(ctx: np.ndarray) -> np.ndarray:
    c32 = np.zeros(1, dtype=_CTX_F32_DTYPE)
    for name in _CTX_F32_DTYPE.names:
        c32[name] = ctx[name]
    return c32


#: THE BREAKAGE THIS PREVENTS (8 Dec 2026, RTX 5090, compute capability 12.0, NVRTC 12.9.86 from cupy-cuda12x):
#: NVRTC 12.9 builds this twin's reverse wrong for compute capability 12.x.  Its stage-A pointwise reverse
#: (tempo_f32_stage_a_ad_p0_df3) parts from the same kernel built by NVRTC 13.5 by 4.6e-4 in one call, on the same
#: inputs, and the reverse misses the twin's own tangent (dot test on the 30,120 columns of a 3 km start) by up to
#: 4.0e-3 on theta and 2.9e-3 on qv; the forward and the tangent are right.  The same NVRTC 12.9 build for compute
#: capability 8.9 (RTX 4090) passes, and so does NVRTC 13.5 on the 12.0 card.  So under an NVRTC older than 13 on a
#: compute capability 12.x card the twin is compiled for the virtual architecture compute_89 (PTX, which the driver
#: builds for the card); every other compiler and card builds a cubin for the card as before.
#: NVRTC 13 does the same, on a smaller scale (8 Dec 2026, RTX 5070 Ti and RTX 5090, compute capability 12.0, NVRTC
#: 13.2.78 and 13.5.79 from cupy-cuda13x, the same 30,120 columns): its card build's reverse misses the twin's own
#: tangent in one column by 0.2 to 0.7 % in every input field, so the whole-case dot test reads 4.0e-4 on qr and
#: 3.4e-4 on nr (1.13e-4 on z_interface on the RTX 5090; gpuwm-hex's test failed 1 of 24 there).  compute_120 PTX
#: through the driver gives the same numbers, so it is the compiler's front end for compute_120 again; built as
#: compute_89 PTX the worst field reads 6.3e-6.  So every NVRTC builds the twin as compute_89 PTX for a compute
#: capability 12.x card.
TWIN_PTX_ARCH = "compute_89"


def twin_compile_target(nvrtc_version, compute_capability) -> str | None:
    """The virtual architecture the TEMPO twin is compiled for, or None for CuPy's own build (a cubin for the card).
    ``nvrtc_version`` is kept in the signature for callers (gpuwm-hex); every NVRTC measured needs the rule on 12.x."""
    cc = int(str(compute_capability))
    if 120 <= cc < 130:
        return TWIN_PTX_ARCH
    return None


def _nvjitlink_cubin(ptx: str, compute_capability, nvrtc_version) -> bytes | None:
    """``ptx`` linked into a cubin for the card by an nvJitLink of the NVRTC's CUDA major at least as new as it (no
    driver JIT); None when none is installed.
    THE BREAKAGE: a driver older than the NVRTC cannot read its PTX (a CUDA 13.4 driver refused NVRTC 13.5's,
    CUDA_ERROR_UNSUPPORTED_PTX_VERSION), and the card build of that NVRTC is the wrong reverse named above; the cubin
    nvJitLink writes from the same PTX runs on any driver of the same CUDA major."""
    import ctypes as c
    import ctypes.util
    import importlib.metadata
    import re
    candidates = []
    for package in ("nvidia-nvjitlink", "nvidia-nvjitlink-cu12", "nvidia-nvjitlink-cu13"):
        try:
            dist = importlib.metadata.distribution(package)
        except importlib.metadata.PackageNotFoundError:
            continue
        candidates += [dist.locate_file(p) for p in dist.files or ()
                       if re.search(r"(?:libnvJitLink\.so(?:\.\d+)*|nvJitLink[^/]*\.dll)$", str(p))]
    system = ctypes.util.find_library("nvJitLink")
    if system:
        candidates.append(system)
    want = tuple(int(v) for v in tuple(nvrtc_version)[:2])
    lib = None
    for path in candidates:
        try:
            cand = c.CDLL(str(path))
            get_version = cand.nvJitLinkVersion
            get_version.argtypes, get_version.restype = [c.POINTER(c.c_uint), c.POINTER(c.c_uint)], c.c_int
            major, minor = c.c_uint(), c.c_uint()
            if not get_version(c.byref(major), c.byref(minor)) and (major.value, minor.value) >= want \
                    and major.value == want[0]:
                lib = cand
                break
        except (OSError, AttributeError):
            continue
    if lib is None:
        return None

    def api(name, types):
        f = getattr(lib, name)
        f.argtypes, f.restype = types, c.c_int
        return f

    create = api("nvJitLinkCreate", [c.POINTER(c.c_void_p), c.c_uint, c.POINTER(c.c_char_p)])
    destroy = api("nvJitLinkDestroy", [c.POINTER(c.c_void_p)])
    add = api("nvJitLinkAddData", [c.c_void_p, c.c_int, c.c_void_p, c.c_size_t, c.c_char_p])
    complete = api("nvJitLinkComplete", [c.c_void_p])
    get_size = api("nvJitLinkGetLinkedCubinSize", [c.c_void_p, c.POINTER(c.c_size_t)])
    get_data = api("nvJitLinkGetLinkedCubin", [c.c_void_p, c.c_void_p])
    log_size = api("nvJitLinkGetErrorLogSize", [c.c_void_p, c.POINTER(c.c_size_t)])
    log_data = api("nvJitLinkGetErrorLog", [c.c_void_p, c.c_void_p])
    handle = c.c_void_p()
    opts = (c.c_char_p * 1)(f"-arch=sm_{int(str(compute_capability))}".encode())
    if create(c.byref(handle), 1, opts):
        raise RuntimeError("nvJitLink could not start a link for the TEMPO twin")

    def check(code):
        if code:
            n = c.c_size_t()
            log_size(handle, c.byref(n))
            buf = c.create_string_buffer(max(1, n.value))
            log_data(handle, buf)
            raise RuntimeError(f"nvJitLink code {code} linking the TEMPO twin: {buf.value.decode('utf-8', 'replace')}")

    try:
        data = c.create_string_buffer(ptx.encode())
        check(add(handle, 2, data, len(data), b"tempo325_twin.ptx"))   # 2: NVJITLINK_INPUT_PTX
        check(complete(handle))
        n = c.c_size_t()
        check(get_size(handle, c.byref(n)))
        out = c.create_string_buffer(n.value)
        check(get_data(handle, out))
        return out.raw
    finally:
        destroy(c.byref(handle))


def load_twin_module(source: str, options: tuple, target: str | None):
    """The twin's module: CuPy's build when ``target`` is None, else NVRTC PTX for ``target`` loaded through the
    driver (kept beside CuPy's kernel cache, named by the digest of the source, options, target and NVRTC); when the
    driver is older than the NVRTC, that PTX linked for the card by nvJitLink (kept beside it as a cubin)."""
    import cupy as cp
    if target is None:
        return cp.RawModule(code=source, options=options)
    import hashlib
    from cupy.cuda import nvrtc
    from gpuwm.nvrtc_cache_key import compile_program
    ver = nvrtc.getVersion()
    key = hashlib.sha256(repr((target, tuple(options), tuple(ver))).encode() + source.encode()).hexdigest()[:24]
    # CuPy's own kernel cache folder, by CuPy's own rule (cupy/cuda/_compiler_cache.py)
    cache = Path(os.environ.get("CUPY_CACHE_DIR") or os.path.expanduser("~/.cupy/kernel_cache"))
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"gpuwm-tempo-twin-{key}.ptx"
    if not path.is_file():
        ptx = compile_program(source, list(options) + [f"-arch={target}"], name="tempo325_twin.cu",
                              target="ptx", nvrtc=nvrtc)
        ptx = (ptx.decode() if isinstance(ptx, bytes) else ptx).rstrip(chr(0))
        tmp = path.with_name(path.name + f".{os.getpid()}.part")
        tmp.write_text(ptx)
        tmp.replace(path)
    module = cp.RawModule(path=str(path))
    try:
        module.get_function("tempo_f32_stage_a_fwd")   # the driver builds the PTX here
    except cp.cuda.driver.CUDADriverError as error:
        if "UNSUPPORTED_PTX_VERSION" not in str(error):
            raise
        # THE BREAKAGE: a driver older than the NVRTC cannot read its PTX, and the card build of this NVRTC is the
        # wrong reverse named above; the same PTX is linked for the card by the NVRTC's own nvJitLink instead
        cc = cp.cuda.Device().compute_capability
        cubin_path = path.with_name(path.stem + f"-sm{cc}.cubin")
        if not cubin_path.is_file():
            cubin = _nvjitlink_cubin(path.read_text(), cc, ver)
            if cubin is None:
                raise RuntimeError(
                    f"the binary32 TEMPO twin on a compute capability 12.x card is built as {target} PTX (the "
                    f"NVRTC build for the card gives a wrong reverse), this driver cannot read PTX of NVRTC "
                    f"{ver[0]}.{ver[1]}, and no nvJitLink {ver[0]}.{ver[1]} or newer of CUDA {ver[0]} is installed "
                    f"to link it: install nvidia-nvjitlink of NVRTC's version (the gpuwm [gpu-cu13] extra has it), "
                    f"or update the driver") from error
            tmp = cubin_path.with_name(cubin_path.name + f".{os.getpid()}.part")
            tmp.write_bytes(cubin)
            tmp.replace(cubin_path)
        module = cp.RawModule(path=str(cubin_path))
        module.get_function("tempo_f32_stage_a_fwd")
    return module


class Tempo325AnalyticalF32Twin:
    """Drop-in stage-checkpointed generated twin for REAL UNREGULARIZED TEMPO v3.2.5."""

    def __init__(self, rt, nz_max: int, *, sedi_chunk: int = 163842,
                 slab_ops: int = 3200, check_pins_flag: bool = True):
        import cupy as cp
        from gpuwm.core.tempo_fast import float_blob

        self.rt = rt
        self.nz_max = int(nz_max)
        self.regularized = False
        self.held_precip = False
        self.sedi_chunk = int(sedi_chunk)
        self.slab_ops = int(slab_ops)

        if rt.blob.dtype == cp.float32:
            self.blob_f32 = rt.blob
        else:
            b_host = cp.asnumpy(rt.blob)
            self.blob_f32 = cp.asarray(float_blob(b_host, rt.layout))

        self.source, self.manifest = generate_fast_f32_source(check=check_pins_flag)
        opts = (
            "-std=c++17",
            f"-DTEMPO_NZ_MAX={self.nz_max}",
            "-DTEMPO_GEN=325",
            "-DSEDI_BLOCK=64",
            # THE BREAKAGE: the tangent and the reverse's tape are two instantiations of one remap. With multiply-adds
            # contracted, the compiler fuses them differently, the last bit of an edge value differs, and at a limiter
            # threshold the two differentiate different profiles (9 to 25 % on a graupel level of the 240 km globe).
            "--fmad=false",
            "-DGPUWM_AD_NO_CONTRACTION=1",
        )
        self.compile_target = twin_compile_target(cp.cuda.nvrtc.getVersion(), cp.cuda.Device().compute_capability)
        self.module = load_twin_module(self.source, opts, self.compile_target)
        # the stack limit before any TEMPO kernel runs: release() gives back to it (see there)
        self._stack0 = int(cp.cuda.runtime.deviceGetLimit(0))   # cudaLimitStackSize
        self._k_check     = self.module.get_function("tempo_f32_check_micro")
        self._k_a_fwd     = self.module.get_function("tempo_f32_stage_a_fwd")
        self._direct = {(op, native): self.module.get_function(
            f"tempo_f32_direct_{op}_{'native' if native else 'f32'}")
            for op in ("tl", "ad") for native in (False, True)}
        self._cloud_flux = {(op, native): self.module.get_function(
            f"tempo_f32_cloud_flux_{op}_{'native' if native else 'f32'}")
            for op in ("tl", "ad") for native in (False, True)}
        self._k_a_tl      = self.module.get_function("tempo_f32_stage_a_tl_vapor")
        self._k_a_tl_native = self.module.get_function("tempo_f32_stage_a_tl_native_vapor")
        self._k_a_ad_p0d3 = self.module.get_function("tempo_f32_stage_a_ad_p0_df3_result")
        self._k_a_ad_p0d5 = self.module.get_function("tempo_f32_stage_a_ad_p0_df5_result")
        self._k_a_ad_p1d5 = self.module.get_function("tempo_f32_stage_a_ad_p1_df5_result")
        self._a_vapor_ad = tuple(self.module.get_function("tempo_f32_stage_a_ad_" + group + "_vapor_result")
                                 for group in ("p0_df3", "p0_df5", "p1_df5"))
        self._k_ice_inputs = self.module.get_function("tempo_f32_initial_ice_inputs")
        self._k_rain_inputs = self.module.get_function("tempo_f32_initial_rain_inputs")
        self._k_ice_slope = self.module.get_function("tempo_f32_initial_ice_slope")
        self._k_rg_row = self.module.get_function("tempo_f32_initial_graupel_row")
        self._k_b_fwd     = self.module.get_function("tempo_f32_stage_b_fwd")
        self._k_b_tl      = self.module.get_function("tempo_f32_stage_b_tl_coupled")
        self._k_b_tl_native = self.module.get_function("tempo_f32_stage_b_tl_native")
        self._k_b_ice = self.module.get_function("tempo_f32_stage_b_tl_ice_wet")
        self._k_b_ice_surface = self.module.get_function("tempo_f32_stage_b_tl_ice_wet_surface")
        self._k_b_native_ice = self.module.get_function("tempo_f32_stage_b_tl_native_ice_wet")
        self._k_b_native_ice_surface = self.module.get_function("tempo_f32_stage_b_tl_native_ice_wet_surface")
        self._k_c_final_ice = self.module.get_function("tempo_f32_stage_c_tl_final_ice")
        self._k_c_fwd     = self.module.get_function("tempo_f32_stage_c_fwd")
        self._k_c_tl      = self.module.get_function("tempo_f32_stage_c_tl")
        self._k_c_ad      = self.module.get_function("tempo_f32_stage_c_ad")
        self._k_c_ad_ice  = self.module.get_function("tempo_f32_stage_c_ad_ice")
        self._k_c_tl_native = self.module.get_function("tempo_f32_stage_c_tl_final")
        self._k_c_ad_native = self.module.get_function("tempo_f32_stage_c_ad_native")
        self._k_c_ad_native_ice = self.module.get_function("tempo_f32_stage_c_ad_native_ice")
        self._k_sfc_fwd   = self.module.get_function("tempo_f32_sfc_fwd")
        self._k_sfc_tl    = self.module.get_function("tempo_f32_sfc_tl")
        self._k_sfc_tl_surface    = self.module.get_function("tempo_f32_sfc_tl_final_ice")
        self._k_sfc_ad    = self.module.get_function("tempo_f32_sfc_ad")
        self._k_sfc_ad_surface    = self.module.get_function("tempo_f32_sfc_ad_final_ice")
        self._k_cpass_ad  = self.module.get_function("tempo_f32_sedi_cloud_pass_ad")
        self._k_cloud_ad  = self.module.get_function("tempo_f32_sedi_cloud_ad_result")
        self._k_ice_ad    = self.module.get_function("tempo_f32_sedi_ice_ad_result")
        self._k_ice_ad_wide = self.module.get_function("tempo_f32_sedi_ice_ad_input_result")
        self._k_ice_ad_wide_surface = self.module.get_function("tempo_f32_sedi_ice_ad_input_surface_result_slope")
        self._k_snow_rain = self.module.get_function("tempo_f32_snow_rain_state")
        self._wide_slab_bytes = int(self._global_u64("tempo_wide_slab_bytes")[0])
        self._wide_slab = None
        self._kern_slab_bytes = int(self._global_u64("tempo_kern_slab_bytes")[0])
        self._kern_slab = None
        self._k_snow_ad   = self.module.get_function("tempo_f32_sedi_snow_ad_result")
        self._k_gsl_ad    = self.module.get_function("tempo_f32_sedi_graupel_sl_ad_result")
        self._k_geul_ad   = self.module.get_function("tempo_f32_sedi_graupel_eul_ad_result")
        self._k_gsl_ad_native = self.module.get_function("tempo_f32_sedi_graupel_sl_ad_graupel_result_row")
        self._k_rdry_ad   = self.module.get_function("tempo_f32_sedi_rain_dry_ad")
        self._k_rsl_terminal = self.module.get_function("tempo_f32_sedi_rain_sl_ad_wet_terminal")
        self._k_rsl_ad    = self.module.get_function("tempo_f32_sedi_rain_sl_ad_result")
        self._k_reul_ad   = self.module.get_function("tempo_f32_sedi_rain_eul_ad_result")

        self._mt_tag = None
        self._mt_p = None
        self._mt_av = None
        self._sl_ck = None
        self._mt_cap = (0, 0, 0)

    def _global_u64(self, name: str):
        import cupy as cp
        ptr = self.module.get_global(name)
        return cp.ndarray((1,), cp.uint64, ptr)

    def _set_wide_slab(self, n: int) -> None:
        """Point the kernels' tempo_wide_slab at one slab per column for a launch of n columns (grown, never shrunk
        until release())."""
        import cupy as cp
        need = int(n) * self._wide_slab_bytes
        if self._wide_slab is None or self._wide_slab.nbytes < need:
            self._wide_slab = cp.empty((max(need, 16),), dtype=cp.uint8)
        self._global_u64("tempo_wide_slab")[0] = self._wide_slab.data.ptr
        # the kernel slab: one per thread of a launch of up to n columns (launches index columns or active columns)
        need = (int(n) + 127) // 128 * 128 * self._kern_slab_bytes
        if self._kern_slab is None or self._kern_slab.nbytes < need:
            self._kern_slab = cp.empty((max(need, 16),), dtype=cp.uint8)
        self._global_u64("tempo_kern_slab")[0] = self._kern_slab.data.ptr
        self._global_u64("tempo_kern_slab_stride")[0] = self._kern_slab_bytes

    def release(self) -> None:
        """Free reusable SL scratch buffers so downstream dynamics AD has full VRAM."""
        import cupy as cp
        self._wide_slab = None
        self._kern_slab = None
        self._mt_tag = None
        self._mt_p = None
        self._mt_av = None
        self._sl_ck = None
        self._mt_cap = (0, 0, 0, SL_SUB_BASE)
        cp.get_default_memory_pool().free_all_blocks()
        # The driver keeps local memory for the largest stack frame a launched kernel needed, for every thread
        # the card can hold (about 4.9 GB on an RTX 4090 for these kernels), until the stack limit is set again.
        # Setting it back gives that memory to the dynamics' reverse pass; the next TEMPO launch regrows it.
        cp.cuda.Device().synchronize()
        cp.cuda.runtime.deviceSetLimit(0, self._stack0)

    def _ensure_sl_scratch(self, nchunk: int, slab_ops: int, nz: int, sub_depth: int = SL_SUB_BASE):
        import cupy as cp
        nwarps = (nchunk + 31) // 32
        nin_max = 4 * nz + 2
        s_ops = int(slab_ops)
        s_p = int(s_ops * 1.25) + 256
        s_av = nin_max + s_ops + 16
        nz1 = nz + 1
        depth = int(sub_depth)
        cap = tuple(self._mt_cap) + (SL_SUB_BASE,) * (4 - len(self._mt_cap))
        if cap[0] < nwarps or cap[1] < s_ops or cap[2] < nz1 or cap[3] != depth:
            nw = max(nwarps, cap[0]) if cap[3] == depth else nwarps
            so = max(s_ops, cap[1])
            n1 = max(nz1, cap[2])
            sp = int(so * 1.25) + 256
            sav = nin_max + so + 16
            self._mt_tag = self._mt_p = self._mt_av = self._sl_ck = None
            self._mt_tag = cp.empty(nw * so * 32, dtype=cp.uint32)
            self._mt_p   = cp.empty(nw * sp * 32, dtype=cp.float32)
            self._mt_av  = cp.empty(nw * sav * 32, dtype=cp.float64)
            self._sl_ck  = cp.empty(nw * 10 * depth * n1 * 32, dtype=cp.float32)
            self._mt_cap = (nw, so, n1, depth)
        return self._mt_tag, self._mt_p, self._mt_av, self._sl_ck, s_ops, s_p, s_av

    def _sl_launch(self, rec, c32, nz, n, ybbar, sfcbar_raw, yabar, xbar, cols_g, n_g, cols_r, n_r,
                   chunk, slab_ops, sub_depth, retry_g, retry_r, ovf_dev, terminal_seed=None):
        tag, p_buf, av, sl_ck, so, sp, sav = self._ensure_sl_scratch(chunk, slab_ops, nz, sub_depth)
        gsl = self._k_gsl_ad_native if terminal_seed is not None else self._k_gsl_ad
        terminal = (terminal_seed[6], rec["yb_buf"][7], self._initial_graupel_row(rec)) if terminal_seed is not None else ()
        for i0 in range(0, n_g, chunk):
            nch = min(chunk, n_g - i0)
            gsl(((nch + 63) // 64,), (64,), (
                self.blob_f32, c32, np.int32(nz), np.int32(n), cols_g, np.int32(i0), np.int32(nch),
                rec["x_in"], rec["did_micro"], rec["ya_buf"], rec["flags_buf"],
                ybbar, sfcbar_raw, yabar, xbar, sl_ck,
                tag, p_buf, av, np.int32(so), np.int32(sp), np.int32(sav), np.int32(sub_depth),
                retry_g, ovf_dev, *terminal))
        rain = self._k_rsl_terminal if terminal_seed is not None else self._k_rsl_ad
        rain_args = (terminal_seed, rec["yb_buf"], *self._initial_rain_inputs(rec)) if terminal_seed is not None else ()
        for i0 in range(0, n_r, chunk):
            nch = min(chunk, n_r - i0)
            rain(((nch + 63) // 64,), (64,), (
                self.blob_f32, c32, np.int32(nz), np.int32(n),
                cols_r, np.int32(i0), np.int32(nch),
                rec["x_in"], rec["ya_buf"], rec["flags_buf"],
                ybbar, sfcbar_raw, yabar, xbar, sl_ck,
                tag, p_buf, av, np.int32(so), np.int32(sp), np.int32(sav), np.int32(sub_depth),
                retry_r, ovf_dev, *rain_args))

    def _sl_stage_b(self, rec, c32, nz, n, ybbar, sfcbar_raw, yabar, xbar,
                    cols_g, n_g, cols_r, n_r, chunk, sub_depth, rec_sub, terminal_seed=None):
        """Stage B semi-Lagrangian adjoint (graupel, rain). A column whose per-step tape or sub-step
        depth does not fit is skipped by the kernel before it writes anything, then rerun here with a
        doubled tape (up to SL_SLAB_MAX) or the depth it reported. The scratch for a rerun is never
        larger than the first pass's, because the rerun chunk shrinks as the tape grows."""
        import cupy as cp
        ovf_dev = cp.zeros(1, dtype=cp.int32)
        retry_g = cp.zeros(n, dtype=cp.int32)
        retry_r = cp.zeros(n, dtype=cp.int32)
        slab, depth = self.slab_ops, sub_depth
        # Keep the old scratch byte budget when widening the tape accumulator.
        partials = int(1.25 * slab) + 256
        bars = 4 * nz + 2 + slab + 16
        words = slab + partials + bars + 10 * depth * (nz + 1)
        warps = (chunk + 31) // 32
        chunk = min(chunk, 32 * max(1, warps * words // (words + bars)))
        self._sl_launch(rec, c32, nz, n, ybbar, sfcbar_raw, yabar, xbar, cols_g, n_g, cols_r, n_r,
                        chunk, slab, depth, retry_g, retry_r, ovf_dev, terminal_seed)
        budget = chunk * self.slab_ops * depth
        while True:
            again_g = cp.flatnonzero(retry_g).astype(cp.int32)
            again_r = cp.flatnonzero(retry_r).astype(cp.int32)
            ng, nr = int(again_g.size), int(again_r.size)
            if ng == 0 and nr == 0:
                return
            code = int(ovf_dev.item())
            if slab >= SL_SLAB_MAX and code < 1000000:
                raise RuntimeError(
                    f"Stage B semi-Lagrangian adjoint: {ng + nr} column(s) need more than {SL_SLAB_MAX} tape "
                    "entries in one sedimentation sub-step (the largest tape the kernel can address)")
            if code >= 1000000:
                depth = max(depth, code - 1000000)
            slab = min(2 * slab, SL_SLAB_MAX)
            self.release()
            # release() gave the kernels' own slabs back as well. THE BREAKAGE: the rerun wrote to that freed memory
            # (CUDA_ERROR_ILLEGAL_ADDRESS in the graupel reverse, fast numerics, RTX 4090 and 5090).
            self._set_wide_slab(n)
            rchunk = max(32, min(max(ng, nr), budget // (slab * depth)) // 32 * 32)
            retry_g[:] = 0
            retry_r[:] = 0
            ovf_dev[:] = 0
            self._sl_launch(rec, c32, nz, n, ybbar, sfcbar_raw, yabar, xbar, again_g, ng, again_r, nr,
                            rchunk, slab, depth, retry_g, retry_r, ovf_dev, terminal_seed)

    def _pack_x(self, fields: dict, cols, xpert=None):
        import cupy as cp
        nz = int(fields["t"].shape[0])
        ncol_total = int(fields["t"].shape[1])
        cols_arr = cp.asarray(cols, dtype=cp.int32)
        n = int(cols_arr.size)
        is_full = (n == ncol_total)
        x_in = cp.empty((12, nz, n), dtype=cp.float32)
        for j, k in enumerate(R.IN_FIELDS):
            arr = fields[k]
            if is_full and arr.dtype == cp.float32 and arr.flags.c_contiguous:
                x_in[j] = arr
            elif is_full:
                x_in[j] = cp.asarray(arr, dtype=cp.float32)
            else:
                x_in[j] = arr[:, cols_arr].astype(cp.float32)
        if xpert is not None:
            x_in += xpert.reshape(12, nz, n).astype(cp.float32)
        return x_in, nz, n

    def record(self, fields: dict, ctx: np.ndarray, cols, *, xpert=None, replay=None, keep=True,
               log_branches: bool = False, prune: bool = True):
        import cupy as cp
        x_in, nz, n = self._pack_x(fields, cols, xpert=xpert)
        c32 = _ctx_to_f32(ctx)
        ntot = nz * n
        nin = len(R.IN_FIELDS) * nz
        nout = len(R.OUT_FIELDS) * nz + len(R.OUT_SURFACE)

        did_micro = cp.empty(n, dtype=cp.uint8)
        col_any_qr = cp.empty(n, dtype=cp.uint8)
        col_any_qc = cp.empty(n, dtype=cp.uint8)
        col_sub_r = cp.empty(n, dtype=cp.uint8)
        col_sub_g = cp.empty(n, dtype=cp.uint8)
        col_sub_s = cp.empty(n, dtype=cp.uint8)
        col_sub_i = cp.empty(n, dtype=cp.uint8)
        ya_buf = cp.empty((28, nz, n), dtype=cp.float32)
        flags_buf = cp.empty((nz, n), dtype=cp.uint16)
        yb_buf = cp.empty((10, nz, n), dtype=cp.float32)
        sfc_raw = cp.empty((5, n), dtype=cp.float32)
        y_3d = cp.empty((9, nz, n), dtype=cp.float32)
        sfc_out = cp.empty((6, n), dtype=cp.float32)

        g_col = ((n + 127) // 128,)
        g_cell = ((ntot + 255) // 256,)
        self._k_check(g_col, (128,), (self.blob_f32, np.int32(nz), np.int32(n), x_in, did_micro))
        self._k_a_fwd(g_cell, (256,), (self.blob_f32, c32, np.int32(nz), np.int32(n), x_in, did_micro, ya_buf, flags_buf))
        self._k_b_fwd(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n), x_in, did_micro,
                                      ya_buf, flags_buf, yb_buf, sfc_raw, col_any_qr, col_any_qc,
                                      col_sub_r, col_sub_g, col_sub_s, col_sub_i))
        self._k_c_fwd(g_cell, (256,), (self.blob_f32, c32, np.int32(nz), np.int32(n), x_in, did_micro, ya_buf, yb_buf, y_3d))
        self._k_sfc_fwd(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n), did_micro, ya_buf, sfc_raw, sfc_out))

        yout = cp.empty((nout, n), dtype=cp.float64)
        yout[:9 * nz] = y_3d.reshape(9 * nz, n).astype(cp.float64)
        yout[9 * nz:] = sfc_out.astype(cp.float64)

        rec = {
            "yout": yout,
            "n": n, "nz": nz, "nin": nin, "nout": nout,
            "c32": c32,
            "regularized": False,
            "total_tape_bytes": 0,
        }
        if keep:
            rec.update({
                "x_in": x_in, "did_micro": did_micro,
                "col_any_qr": col_any_qr, "col_any_qc": col_any_qc,
                "col_sub_r": col_sub_r, "col_sub_g": col_sub_g,
                "col_sub_s": col_sub_s, "col_sub_i": col_sub_i,
                "ya_buf": ya_buf, "flags_buf": flags_buf,
                "yb_buf": yb_buf, "sfc_raw": sfc_raw,
            })
        return rec

    def _initial_ice_inputs(self, rec):
        return self._wet_inputs(rec, "ice_inputs", 7, 6, self._k_ice_inputs)

    def _initial_rain_inputs(self, rec):
        return self._wet_inputs(rec, "rain_inputs", 6, 7, self._k_rain_inputs)

    def _wet_inputs(self, rec, key, flag_bit, nrows, kernel):
        """Store shared cell Jacobians only where sedimentation found this species."""
        import cupy as cp
        if key not in rec:
            nz, n = rec["nz"], rec["n"]
            wet = (rec["flags_buf"] & (1 << flag_bit)) != 0
            cells = cp.flatnonzero(wet & (rec["did_micro"][None, :] != 0)).astype(cp.int32)
            count = np.int32(cells.size)
            offset = cp.empty(nz * n, dtype=cp.int32)
            rows = cp.empty((nrows, 10, int(count)), dtype=cp.float32)
            if count:
                offset[cells] = cp.arange(count, dtype=cp.int32)
                kernel(((int(count) + 127) // 128,), (128,), (
                    self.blob_f32, rec["c32"], np.int32(nz), np.int32(n), rec["x_in"], cells, count, rows))
            rec[key] = (rows, offset, count)
        return rec[key]

    def _initial_ice_slope(self, rec):
        """Use one stored cell Jacobian for both directions through ice fall speed."""
        import cupy as cp
        if "ice_slope" not in rec:
            nz, n = rec["nz"], rec["n"]
            if int(rec["c32"]["semi_sedi_flag"][0]) < 2:
                row = cp.empty((10, nz, n), dtype=cp.float32)
                self._k_ice_slope(((nz * n + 255) // 256,), (256,), (
                    self.blob_f32, rec["c32"], np.int32(nz), np.int32(n), rec["x_in"], rec["ya_buf"], row))
            else:
                row = cp.empty(0, dtype=cp.float32)
            rec["ice_slope"] = row
        return rec["ice_slope"]

    def _initial_graupel_row(self, rec):
        """Cache the wet concentration row for both contractions of the first remap."""
        import cupy as cp
        if "rg_row" not in rec:
            nz, n = rec["nz"], rec["n"]
            if int(rec["c32"]["semi_sedi_flag"][0]):
                row = cp.empty((10, nz, n), dtype=cp.float32)
                self._k_rg_row(((nz * n + 255) // 256,), (256,), (
                    self.blob_f32, rec["c32"], np.int32(nz), np.int32(n),
                    rec["x_in"], rec["flags_buf"], row))
            else:
                row = cp.empty(0, dtype=cp.float32)
            rec["rg_row"] = row
        return rec["rg_row"]

    def tl(self, rec: dict, xdot, scratch=False):
        import cupy as cp
        nz, n = rec["nz"], rec["n"]
        ntot = nz * n
        c32 = rec["c32"]
        xdot_f32 = cp.ascontiguousarray(xdot, dtype=cp.float32).reshape(12, nz, n)

        yadot = cp.zeros((28, nz, n), dtype=cp.float32)
        ybdot = cp.zeros((10, nz, n), dtype=cp.float32)
        sfcdot_raw = cp.zeros((5, n), dtype=cp.float32)
        ydot = cp.empty((rec["nout"], n), dtype=cp.float64)
        ydot_3d = ydot[:9 * nz].reshape(9, nz, n)
        sfcdot_out = ydot[9 * nz:]

        g_col = ((n + 127) // 128,)
        g_cell = ((ntot + 255) // 256,)
        stage_a_kernel, stage_b_kernel, direction = self._k_a_tl, self._k_b_ice_surface, xdot_f32
        if getattr(xdot, "dtype", None) == cp.float64:
            stage_a_kernel = self._k_a_tl_native
            stage_b_kernel = self._k_b_native_ice_surface
            direction = cp.ascontiguousarray(xdot)
        stage_a_kernel(g_cell, (256,), (self.blob_f32, c32, np.int32(nz), np.int32(n),
                                       rec["x_in"], direction, rec["did_micro"], yadot, ydot_3d[1]))
        # The direct pointwise product supplies the incoming cloud mixing ratio.
        # Stage B supplies its generated sedimentation increment.
        yadot[6].fill(0)
        self._set_wide_slab(n)
        stage_b_kernel(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n), rec["x_in"], direction, rec["did_micro"],
                                     rec["ya_buf"], yadot, rec["flags_buf"], ybdot, sfcdot_raw, rec["yb_buf"], ydot_3d, self._initial_graupel_row(rec), self._initial_ice_slope(rec), *self._initial_ice_inputs(rec), *self._initial_rain_inputs(rec), ydot[9 * nz + 1]))
        self._k_sfc_tl_surface(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n), rec["did_micro"],
                                       rec["ya_buf"], yadot, rec["sfc_raw"], sfcdot_raw, sfcdot_out))
        if nz > 1:
            ybdot[0].fill(0)  # The two-level product supplies the cloud mass flux.
        yadot[0].fill(0)  # Temperature still reached the snow and surface sweeps.
        self._k_c_final_ice(g_cell, (256,), (self.blob_f32, c32, np.int32(nz), np.int32(n), xdot_f32, rec["did_micro"],
                                      rec["ya_buf"], yadot, rec["yb_buf"], ybdot, ydot_3d))

        self._direct["tl", direction.dtype == cp.float64](g_cell, (256,), (
            self.blob_f32, c32, np.int32(nz), np.int32(n), rec["x_in"], rec["ya_buf"],
            rec["yb_buf"], rec["did_micro"], direction, ydot))
        if nz > 1:
            self._cloud_flux["tl", direction.dtype == cp.float64](g_col, (128,), (
                self.blob_f32, c32, np.int32(nz), np.int32(n), rec["x_in"], rec["ya_buf"], rec["yb_buf"],
                rec["flags_buf"], rec["col_any_qc"], direction, ydot))
        snow_gradient = self._surface_snow_gradient(rec)
        ydot[9 * nz + 2] = cp.sum(snow_gradient * direction.reshape(12 * nz, n).astype(cp.float64, copy=False), axis=0, dtype=cp.float64)
        return ydot

    def _surface_snow_gradient(self, rec):
        """One snow gauge per independent column. Project its generated gradient in both directions."""
        import cupy as cp
        if "surface_snow_gradient" not in rec:
            unit = cp.zeros((rec["nout"], rec["n"]), dtype=cp.float64)
            unit[9 * rec["nz"] + 2] = 1
            gradient = self._adjoint_sweep(rec, unit, snow_only=True)
            rec["surface_snow_gradient"] = gradient.astype(cp.float32)
        return rec["surface_snow_gradient"]

    def adj(self, rec: dict, ybar, scratch=False):
        import cupy as cp
        weights = cp.asarray(ybar).reshape(rec["nout"], rec["n"])
        result = self._adjoint_sweep(rec, weights)
        surface_weight = weights[9 * rec["nz"] + 2].astype(cp.float64)
        result += self._surface_snow_gradient(rec) * surface_weight
        return result

    def _adjoint_sweep(self, rec, ybar, snow_only=False):
        import cupy as cp
        nz, n = rec["nz"], rec["n"]
        self._set_wide_slab(n)
        ntot = nz * n
        c32 = rec["c32"]
        semi_sedi = int(c32["semi_sedi_flag"][0])
        native = getattr(ybar, "dtype", None) == cp.float64
        yb_in = cp.ascontiguousarray(ybar, dtype=cp.float64 if native else cp.float32)
        ybar_3d = yb_in[:9 * nz].reshape(9, nz, n)
        sfcbar_in = cp.ascontiguousarray(yb_in[9 * nz:], dtype=cp.float32)
        if not snow_only:
            # The snow gauge has its own column gradient. Preserve the other
            # diagnostics, including the dependence of frozen fraction on snow.
            sfcbar_in = sfcbar_in.copy()
            sfcbar_in[2].fill(0)
        ice_surface_seed = cp.ascontiguousarray(yb_in[9 * nz + 1], dtype=cp.float64)
        stage_c_ad = self._k_c_ad_native_ice if native else self._k_c_ad_ice

        yabar = cp.zeros((28, nz, n), dtype=cp.float32)
        ybbar = cp.zeros((10, nz, n), dtype=cp.float32)
        sfcbar_raw = cp.zeros((5, n), dtype=cp.float32)

        g_col = ((n + 127) // 128,)
        g_cell = ((ntot + 255) // 256,)
        g_cell128 = ((ntot + 127) // 128,)

        self._k_sfc_ad_surface(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n),
                                       rec["did_micro"], rec["ya_buf"], rec["sfc_raw"], sfcbar_in, sfcbar_raw))
        if snow_only:
            result = cp.zeros((12, nz, n), dtype=cp.float64)
        else:
            xbar = cp.zeros((12, nz, n), dtype=cp.float32)
            # Retain the ice-number contribution to mass through sedimentation.
            ice_bar = cp.zeros((2, nz, n), dtype=cp.float64)
            stage_c_ad(g_cell, (256,), (self.blob_f32, c32, np.int32(nz), np.int32(n),
                                          rec["did_micro"], rec["ya_buf"], rec["yb_buf"],
                                          ybar_3d, xbar, yabar, ybbar, ice_bar))

            # Every sedimentation species adds its depth cotangent to the same
            # returned layer. Keep those terms until the interface-height difference.
            result = xbar.astype(cp.float64)
            del xbar
            self._k_cpass_ad(g_cell, (256,), (np.int32(nz), np.int32(n), rec["did_micro"], ybbar, yabar))
            # These two C-to-A contributions are in the direct product. Subsequent
            # sedimentation and surface pullbacks can still add to either slot.
            yabar[0].fill(0)
            yabar[6].fill(0)
            if nz > 1:
                ybbar[0].fill(0)
            active_qc = cp.flatnonzero(rec["col_any_qc"]).astype(cp.int32)
            n_qc = int(active_qc.size)
            if n_qc > 0:
                self._k_cloud_ad(((n_qc + 127) // 128,), (128,), (
                    self.blob_f32, c32, np.int32(nz), np.int32(n), active_qc, np.int32(n_qc),
                    rec["x_in"], rec["ya_buf"], rec["flags_buf"], ybbar, sfcbar_raw, yabar, result))
            self._k_ice_ad_wide_surface(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n),
                                           cp.argsort(rec["col_sub_i"]).astype(cp.int32), np.int32(n),
                                           rec["x_in"], rec["did_micro"],
                                           rec["ya_buf"], rec["flags_buf"], ice_bar, sfcbar_raw, yabar, result, self._initial_ice_slope(rec), *self._initial_ice_inputs(rec), ice_surface_seed))
        if "snow_rain" not in rec:
            snow_rain = rec["yb_buf"][8:10].copy()
            self._set_wide_slab(n)
            self._k_snow_rain(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n),
                                              rec["col_any_qr"], rec["col_sub_s"], rec["x_in"],
                                              rec["ya_buf"], rec["flags_buf"], snow_rain))
            rec["snow_rain"] = snow_rain
        self._k_snow_ad(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n),
                                        cp.argsort(rec["col_sub_s"]).astype(cp.int32), np.int32(n),
                                        rec["x_in"], rec["did_micro"],
                                        rec["ya_buf"], rec["snow_rain"], rec["flags_buf"],
                                        ybbar, sfcbar_raw, yabar, result))

        self._k_rdry_ad(g_cell, (256,), (np.int32(nz), np.int32(n), rec["did_micro"], rec["col_any_qr"], ybbar, yabar))
        rain_columns = rec["col_any_qr"]
        if snow_only:
            # Only melting snow reads the rain remap. Use its generated
            # cotangents to select the rain columns feeding this observation.
            rain_columns = (rain_columns != 0) & cp.any(ybbar[8:10] != 0, axis=(0, 1))
        active_qr = cp.flatnonzero(rain_columns).astype(cp.int32)
        n_qr = int(active_qr.size)
        if n_qr > 1:
            active_qr = active_qr[cp.argsort(rec["col_sub_r"][active_qr])]

        if semi_sedi:
            n_g = 0 if snow_only else n
            rec_sub = int(rec["col_sub_g"].max().item()) if n_g else 0
            if n_qr > 0:
                rec_sub = max(rec_sub, int(rec["col_sub_r"][active_qr].max().item()))
            sub_depth, chunk = sl_scratch_plan(self.sedi_chunk, n, rec_sub)
            order_g = cp.argsort(rec["col_sub_g"]).astype(cp.int32)
            if n_g or n_qr:
                self._sl_stage_b(rec, c32, nz, n, ybbar, sfcbar_raw, yabar, result,
                                 order_g, n_g, active_qr, n_qr, chunk, sub_depth, rec_sub,
                                 ybar_3d if native else ybar_3d.astype(cp.float64))
        else:
            if not snow_only:
                self._k_geul_ad(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n),
                                                rec["x_in"], rec["did_micro"], rec["ya_buf"], rec["flags_buf"],
                                                ybbar, sfcbar_raw, yabar, result))
            if n_qr > 0:
                self._k_reul_ad(((n_qr + 127) // 128,), (128,), (
                    self.blob_f32, c32, np.int32(nz), np.int32(n), active_qr, np.int32(n_qr),
                    rec["x_in"], rec["ya_buf"], rec["flags_buf"], ybbar, sfcbar_raw, yabar, result))

        fl_flat = rec["flags_buf"].ravel()
        did_all = bool(cp.all(rec["did_micro"] != 0))
        if did_all:
            m_r = (fl_flat & np.uint16((1 << 1) | (1 << 6))) != 0
            idx_p0d3 = cp.flatnonzero(~m_r).astype(cp.int32)
            idx_p0d5 = cp.flatnonzero(m_r).astype(cp.int32)
            idx_p1d5 = cp.flatnonzero((fl_flat & np.uint16(0x3BD)) != 0).astype(cp.int32)
        else:
            did_flat = cp.broadcast_to(rec["did_micro"][None, :] != 0, (nz, n)).ravel()
            m_r = (fl_flat & np.uint16((1 << 1) | (1 << 6))) != 0
            idx_p0d3 = cp.flatnonzero(did_flat & (~m_r)).astype(cp.int32)
            idx_p0d5 = cp.flatnonzero(did_flat & m_r).astype(cp.int32)
            idx_p1d5 = cp.flatnonzero(did_flat & ((fl_flat & np.uint16(0x3BD)) != 0)).astype(cp.int32)

        if native and not did_all:
            result[4] = cp.where(rec["did_micro"][None, :], result[4], ybar_3d[1])
        kernels = self._a_vapor_ad if native else (self._k_a_ad_p0d3, self._k_a_ad_p0d5, self._k_a_ad_p1d5)
        vapor_arg = (ybar_3d[1],) if native else ()
        for kern, idxs in zip(kernels, (idx_p0d3, idx_p0d5, idx_p1d5)):
            n_act = int(idxs.size)
            if n_act > 0:
                kern(((n_act + 127) // 128,), (128,), (
                    self.blob_f32, c32, np.int32(nz), np.int32(n),
                    idxs, np.int32(n_act), rec["x_in"], yabar, result, *vapor_arg))

        if not snow_only:
            self._direct["ad", native](g_cell, (256,), (
                self.blob_f32, c32, np.int32(nz), np.int32(n), rec["x_in"], rec["ya_buf"],
                rec["yb_buf"], rec["did_micro"], yb_in, result))
            if nz > 1:
                self._cloud_flux["ad", native](g_col, (128,), (
                    self.blob_f32, c32, np.int32(nz), np.int32(n), rec["x_in"], rec["ya_buf"], rec["yb_buf"],
                    rec["flags_buf"], rec["col_any_qc"], yb_in, result))
        return result.reshape(12 * nz, n)

    def tl_dd(self, rec: dict, xdot):
        return self.tl(rec, xdot)

    def adj_dd(self, rec: dict, ybar):
        return self.adj(rec, ybar)
