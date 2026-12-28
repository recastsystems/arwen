# SPDX-License-Identifier: Apache-2.0
"""Locate the CUDA compiler for the experimental GFS v17 SAMF derivative."""
from importlib import metadata
from pathlib import Path
import shutil


def require_samf_nvcc() -> str:
    """Prevent a missing nvcc, wheel backend or headers from failing the first SAMF derivative after the forward."""
    nvcc = shutil.which("nvcc")
    if nvcc:
        return nvcc

    try:
        wheel = metadata.distribution("nvidia-cuda-nvcc")
    except metadata.PackageNotFoundError:
        pass
    else:
        # nvcc.profile resolves the CRT/runtime include and NVVM directories relative to this binary.
        root = Path(wheel.locate_file("nvidia/cu13"))
        nvcc = shutil.which(str(root / "bin" / "nvcc"))
        if (nvcc and shutil.which(str(root / "nvvm/bin/cicc"))
                and (root / "nvvm/libdevice/libdevice.10.bc").is_file()
                and (root / "include/crt/host_config.h").is_file()
                and (root / "include/cuda_runtime.h").is_file()):
            return nvcc

    nvcc = shutil.which("/usr/local/cuda/bin/nvcc")
    if nvcc:
        return nvcc
    raise RuntimeError(
        "GPUWM_GFS_V17_ANALYTICAL_AD=1 needs nvcc for the fast SAMF derivative. "
        "Install the CUDA 13 compiler with pip install 'gpuwm[fast-adjoint]' or put a CUDA toolkit's nvcc on PATH."
    )
