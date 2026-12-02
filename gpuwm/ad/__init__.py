"""Tangent-linear and adjoint building blocks for gpuwm's CUDA kernels.

``gpuwm.ad`` builds tangent-linear and adjoint versions of CUDA kernels written
in one floating type with standard maths functions, by operator overloading
(``headers/ad_dual_rev.cuh``), plus a step tape and a checkpoint schedule for
multi-step windows. It is a library, not by itself the adjoint of any engine.
Kernels that cast active values to another floating type, or use fast
intrinsics or warp shuffles, are refused; an atomic is refused only on an
active value and when it is not an accumulation (atomicAdd/atomicSub).

Pieces:
  revolve    the checkpoint schedule (fewest forward steps for a slot count)
  tape       StepTape: snapshots of named arrays under a byte budget
  gates      G1 to G4, the checks every gpuwm adjoint is judged by
  kernels    load and launch generated derivative kernels (CuPy NVRTC)
  compact    deterministic active-column compaction, gather and its adjoint
  observer   watch a real run's kernel launches and capture their arguments
  selftest   the checks on two of gpuwm's own kernels (``gpuwm adjoint-test --kernels``)
  reach      experimental, opt-in: every gpuwm kernel the generator reaches, offered when
             its checks pass and refused by name otherwise (``--kernels --reach``)

Importing this package loads none of them; each loads when first named.
The forecast path never imports it.  Documentation: docs/ad.md.
"""
from __future__ import annotations

from importlib import import_module

__all__ = ["Action", "optimal_advances", "run_schedule", "schedule", "SnapshotError", "StepTape",
           "TapeOverflow", "DerivativeKernels", "load_tl", "load_ad"]

_LAZY = {
    "Action": "gpuwm.ad.revolve", "optimal_advances": "gpuwm.ad.revolve",
    "run_schedule": "gpuwm.ad.revolve", "schedule": "gpuwm.ad.revolve",
    "SnapshotError": "gpuwm.ad.tape", "StepTape": "gpuwm.ad.tape", "TapeOverflow": "gpuwm.ad.tape",
    "DerivativeKernels": "gpuwm.ad.kernels",
}


def __getattr__(name):
    if name in _LAZY:
        return getattr(import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'gpuwm.ad' has no attribute {name!r}")


def load_tl(stem: str, *, options, precision: str = "float32", generated_dir=None):
    """The generated derivative kernels of ``stem`` (tangent-linear and adjoint)."""
    from gpuwm.ad.kernels import GENERATED_DIR, DerivativeKernels
    return DerivativeKernels(stem, options=options, precision=precision,
                             generated_dir=generated_dir or GENERATED_DIR)


load_ad = load_tl
