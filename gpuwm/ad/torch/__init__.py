# SPDX-License-Identifier: Apache-2.0
"""A PyTorch front for gpuwm's native adjoints (experimental, opt-in).

``torch.autograd`` sees an engine window as one differentiable function:
its forward runs the engine's own steps, its backward runs the engine's
native adjoint, and tensors cross between PyTorch and the engine through
DLPack on the card, without a copy to the host.

    import torch
    from gpuwm.ad.torch import EngineModel

    model = EngineModel.from_case("arwen-regional", "storm32", inputs=("thp",), steps=3)
    x = model.initial(requires_grad=True)          # {"thp": tensor on the card, float64}
    y = model(x)                                   # the engine's 3 steps
    loss = ((y["thp"] - target) ** 2).mean()
    loss.backward()                                # the native adjoint: x["thp"].grad

PyTorch is an optional extra: ``pip install "gpuwm[gpu-cu13,torch]"`` (CUDA 13)
or ``pip install "gpuwm[gpu-cu12,torch-cu12]"`` (CUDA 12); nothing in gpuwm
imports this package, and importing it imports PyTorch only when a name that
needs it is used (``EngineModel``, ``Rollout``, ``rollout``).  The engine table
(:mod:`gpuwm.ad.torch.registry`) needs no PyTorch.

Importing it refuses by name (:class:`gpuwm.nvrtc_pairing.CudaPairingError`) an
installed PyTorch built for another CUDA major than the installed CuPy: once
PyTorch is loaded, CuPy would compile gpuwm's kernels with PyTorch's NVRTC and
none would build.  The check reads the installed files only.

Engines: ``arwen-regional`` (the regional adjoint, ``gpuwm.ad.regional``)
is built in.  Another package adds its engine with
:func:`gpuwm.ad.torch.registry.register` or an entry point in the group
``gpuwm.ad.torch_engines``.  Documentation: docs/ad-torch.md.
"""
from __future__ import annotations

from importlib import import_module

from gpuwm.nvrtc_pairing import refuse_torch_cuda_mismatch as _refuse

_refuse(import_torch=False, where="import gpuwm.ad.torch")

__all__ = ["EngineModel", "Rollout", "rollout", "EngineAdapter", "register", "get_engine", "engine_names"]

_LAZY = {
    "EngineModel": ("gpuwm.ad.torch.bridge", "EngineModel"),
    "Rollout": ("gpuwm.ad.torch.bridge", "Rollout"),
    "rollout": ("gpuwm.ad.torch.bridge", "rollout"),
    "EngineAdapter": ("gpuwm.ad.torch.registry", "EngineAdapter"),
    "register": ("gpuwm.ad.torch.registry", "register"),
    "get_engine": ("gpuwm.ad.torch.registry", "get"),
    "engine_names": ("gpuwm.ad.torch.registry", "names"),
}


def __getattr__(name):
    if name in _LAZY:
        mod, attr = _LAZY[name]
        return getattr(import_module(mod), attr)
    raise AttributeError(f"module 'gpuwm.ad.torch' has no attribute {name!r}")
