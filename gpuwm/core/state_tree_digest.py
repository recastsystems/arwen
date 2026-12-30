# SPDX-License-Identifier: Apache-2.0
"""SHA-256 of a whole model state, taken on the card.

A nest move states that the parent was not written and what the child held
before and after.  Through 3.1.4 that evidence was four
:func:`gpuwm.ensemble.state_sha.live_state_sha256` calls: every field copied
to the host and hashed on one thread, with the card idle, several hundred
milliseconds a move.

Here each field's bytes are cut into leaves of :data:`LEAF_BYTES` and every
leaf is hashed with standard SHA-256 by one kernel launch over a table of
fields.  Only the 32-byte leaf digests come to the host, where one SHA-256
over the field headers (name, dtype, shape) and the leaf digests, in order,
gives the value.  A field, a name, a shape or a single bit that differs
changes it.  :func:`host_tree_sha256` is the same reduction with hashlib.

The value differs from ``live_state_sha256`` of the same state, so whatever
records it names :data:`METHOD` beside it.
"""
from __future__ import annotations

import hashlib

import numpy as np

LEAF_BYTES = 8192

#: Named in every receipt that carries a value of this reduction, and hashed
#: in as its domain separator.
METHOD = "sha256-tree-8KiB.v1"

#: The reduction every receipt without a method name was written with.
LEGACY_METHOD = "gpuwm-ensemble-state-sha.v1"

_SOURCE = r'''
typedef unsigned int U32;
typedef unsigned long long U64;
__constant__ U32 K[64] = {
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
__device__ __forceinline__ U32 ror(U32 x, U32 n) { return __funnelshift_r(x, x, n); }
__device__ __forceinline__ U32 swap32(U32 x) {
  return (__funnelshift_l(x, x, 8) & 0x00ff00ffu) | (__funnelshift_l(x, x, 24) & 0xff00ff00u);
}
__device__ void compress(U32* h, U32* w) {
  U32 a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], s=h[7];
  for (int t = 0; t < 64; t++) {
    if (t >= 16) {
      U32 x = w[(t+1)&15], y = w[(t+14)&15];
      w[t&15] += (ror(x,7)^ror(x,18)^(x>>3)) + w[(t+9)&15] + (ror(y,17)^ror(y,19)^(y>>10));
    }
    U32 p = s + (ror(e,6)^ror(e,11)^ror(e,25)) + ((e&f)^(~e&g)) + K[t] + w[t&15];
    U32 q = (ror(a,2)^ror(a,13)^ror(a,22)) + ((a&b)^(a&c)^(b&c));
    s=g; g=f; f=e; e=d+p; d=c; c=b; b=a; a=p+q;
  }
  h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=s;
}
/* table: three words a field -- address, bytes, index of its first leaf. */
extern "C" __global__ void gpuwm_sha256_leaves(const U64* table, int fields, U64 leaves, U64 leaf_bytes, U32* out)
{
  U64 leaf = (U64)blockIdx.x * blockDim.x + threadIdx.x;
  if (leaf >= leaves) return;
  int lo = 0, hi = fields - 1;
  while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (table[3*mid+2] <= leaf) lo = mid; else hi = mid - 1; }
  U64 start = (leaf - table[3*lo+2]) * leaf_bytes, total = table[3*lo+1];
  U64 n = total - start < leaf_bytes ? total - start : leaf_bytes;
  const unsigned char* p = (const unsigned char*)table[3*lo] + start;
  bool words = ((U64)p & 3) == 0;
  U32 h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  U32 w[16];
  U64 blocks = (n + 9 + 63) / 64;
  for (U64 b = 0; b < blocks; b++) {
    U64 at = b * 64;
    for (int i = 0; i < 16; i++) {
      U64 o = at + 4*i;
      if (words && o + 4 <= n) { w[i] = swap32(*(const U32*)(p + o)); continue; }
      U32 v = 0;
      for (int k = 0; k < 4; k++) {
        U64 q = o + k;
        v = (v << 8) | (q < n ? (U32)p[q] : q == n ? 0x80u : 0u);
      }
      w[i] = v;
    }
    if (b == blocks - 1) { w[14] = (U32)((n * 8) >> 32); w[15] = (U32)(n * 8); }
    compress(h, w);
  }
  for (int i = 0; i < 8; i++) out[8*leaf + i] = swap32(h[i]);
}
'''
_KERNELS: dict = {}


def _on_card(value) -> bool:
    return hasattr(value, "__cuda_array_interface__")


def _leaf_count(nbytes: int) -> int:
    return (int(nbytes) + LEAF_BYTES - 1) // LEAF_BYTES


def _root(rows) -> str:
    """The value over ordered ``(name, dtype, shape, leaf digest bytes)`` rows."""
    digest = hashlib.sha256(METHOD.encode("ascii") + b"\0")
    for name, dtype, shape, leaves in rows:
        head = f"{name}\0{dtype}\0{tuple(int(n) for n in shape)!r}\0"
        digest.update(head.encode("utf-8"))
        digest.update(leaves)
        digest.update(b"\0")
    return digest.hexdigest()


def host_tree_sha256(arrays) -> str:
    """The same value with hashlib, for ordered ``(name, array)`` pairs."""
    rows = []
    for name, value in arrays:
        host = np.ascontiguousarray(value.get() if _on_card(value) else np.asarray(value))
        data = memoryview(host.tobytes())
        rows.append((name, host.dtype, host.shape, b"".join(
            hashlib.sha256(data[at:at + LEAF_BYTES]).digest()
            for at in range(0, len(data), LEAF_BYTES))))
    return _root(rows)


def _card_leaves(arrays) -> np.ndarray:
    """Leaf digests of arrays on the current card, one launch, one read."""
    import cupy as cp

    device = cp.cuda.runtime.getDevice()
    kernel = _KERNELS.get(device)
    if kernel is None:
        kernel = _KERNELS[device] = cp.RawKernel(_SOURCE, "gpuwm_sha256_leaves")
    # A view with gaps is gathered into C order on the card first.
    packed = [cp.ascontiguousarray(value) for value in arrays]
    table = np.zeros((len(packed), 3), dtype=np.uint64)
    leaves = 0
    kept = 0
    for value in packed:
        count = _leaf_count(value.nbytes)
        if count:
            table[kept] = value.data.ptr, value.nbytes, leaves
            kept += 1
            leaves += count
    if not leaves:
        return np.empty((0, 32), dtype=np.uint8)
    out = cp.empty((leaves, 8), dtype=cp.uint32)
    kernel(((leaves + 255) // 256,), (256,),
           (cp.asarray(table[:kept]), np.int32(kept), np.uint64(leaves),
            np.uint64(LEAF_BYTES), out))
    return out.get().view(np.uint8)


def card_tree_sha256(arrays) -> str:
    """The value for ordered ``(name, array)`` pairs that live on a card."""
    import cupy as cp

    arrays = list(arrays)
    by_card: dict[int, list[int]] = {}
    for index, (name, value) in enumerate(arrays):
        if not _on_card(value):
            raise TypeError(f"{name!r} is not on a card")
        by_card.setdefault(int(value.device.id), []).append(index)
    leaves: list = [None] * len(arrays)
    for card, members in by_card.items():
        with cp.cuda.Device(card):
            digests = _card_leaves([arrays[index][1] for index in members])
        at = 0
        for index in members:
            count = _leaf_count(arrays[index][1].nbytes)
            leaves[index] = digests[at:at + count].tobytes()
            at += count
    return _root((name, value.dtype, value.shape, leaves[index])
                 for index, (name, value) in enumerate(arrays))


def _serialized_arrays(state) -> list:
    from gpuwm.ensemble.state_sha import serialized_state_attrs

    return [(name, value) for name in serialized_state_attrs(state)
            if (value := getattr(state, name, None)) is not None]


def live_state_tree_sha256(state) -> str:
    """The value over the arrays ``live_state_sha256`` hashes, in its order."""
    arrays = _serialized_arrays(state)
    if not arrays:
        raise ValueError("state object carries none of the restart-serialised "
                         "state attributes; it is not a model state")
    return card_tree_sha256(arrays)


def digest_for(*states):
    """``(function, method name)`` for the digests of one event.

    The card's reduction when every array of every state is on a card; the
    host's for states that live in host memory (a streamed domain's store, a
    NumPy build), whose bytes would have to be uploaded to be hashed there.
    """
    values = [value for state in states
              for _name, value in _serialized_arrays(state)]
    if values and all(_on_card(value) for value in values):
        return live_state_tree_sha256, METHOD
    from gpuwm.ensemble.state_sha import live_state_sha256

    return live_state_sha256, LEGACY_METHOD


__all__ = ["LEAF_BYTES", "LEGACY_METHOD", "METHOD", "card_tree_sha256",
           "digest_for", "host_tree_sha256", "live_state_tree_sha256"]
