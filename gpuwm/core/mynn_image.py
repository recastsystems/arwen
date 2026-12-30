"""Load a kernel image of MYNN 4.7.1 or 4.8.0, with a way out where the driver does not take it."""
from __future__ import annotations

import sys

#: CUDA_ERROR_OUT_OF_MEMORY says nothing about the image.
OUT_OF_MEMORY = 2
_SAID = set()


def load_image(raw, name, scheme, whose):
    """The module of the image ``raw``, or None where this card's driver does not take it: said once for each file.

    THE BREAKAGE THIS PREVENTS: the shipped images come from the CUDA 13 compiler. A driver that does not know them refuses
    them, and the run stopped at its first MYNN call though its own compiler builds the same text. Any other trouble of the
    card comes up again when that text's own image is loaded.
    """
    import cupy as cp
    module = cp.cuda.function.Module()
    try:
        module.load(raw)
    except cp.cuda.driver.CUDADriverError as error:
        if getattr(error, "status", None) == OUT_OF_MEMORY:
            raise
        if name not in _SAID:
            _SAID.add(name)
            print(f"note: {scheme}: this driver does not take the {whose} kernel image {name} ({error}); the same kernels "
                  "are compiled on this machine instead", file=sys.stderr, flush=True)
        return None
    return module
