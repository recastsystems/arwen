"""Active post-transport columns for the standalone severe storm binding."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Window(NamedTuple):
    x: int
    y: int
    width: int
    height: int
    nx: int
    nz: int

    def launch(self, kernel, block, args):
        # Keep the backing strides of the complete window, including vertical
        # offsets. GS and NUCOND have neither block votes nor horizontal reads.
        threads, = block
        grid = ((self.width + threads - 1) // threads, self.height, self.nz)
        kernel(grid, block, (np.int32(self.x + self.y * self.nx),
                             np.int32(self.width), np.int32(self.nx), *args))


def active_columns(state, cfg, radius=2):
    """Read this visit's ownership, never the previous user of the buffer."""
    if not getattr(state, "_tile_buffer", False):
        return None
    from gpuwm.core.streaming import _WindowedIntervals
    from tilestream.physics_inventory import _mynn_severe

    intervals = getattr(getattr(state, "lateral_boundaries", None), "intervals", None)
    if (not isinstance(intervals, _WindowedIntervals) or intervals._seam != "zeros"
            or not _mynn_severe(cfg)):
        return None
    spec = intervals._spec
    if (spec.periodic_x or spec.periodic_y or (spec.cnx, spec.cny) != (cfg.nx, cfg.ny)
            or cfg.ny > 65535 or cfg.nx * cfg.ny * cfg.nz >= 2**31):
        return None
    return owned_ring(spec, cfg.nz, radius)


def owned_ring(spec, nz, radius):
    # Gust samples up to two cells including diagonals. Lightning and
    # hail history require only one. Clip exclusively at physical edges.
    x0 = max(0, spec.i0 - radius)
    y0 = max(0, spec.j0 - radius)
    x1 = min(spec.nx, spec.i1 + radius)
    y1 = min(spec.ny, spec.j1 + radius)
    if not (spec.ci0 <= x0 < x1 <= spec.ci0 + spec.cnx and
            spec.cj0 <= y0 < y1 <= spec.cj0 + spec.cny):
        return None
    return Window(x0 - spec.ci0, y0 - spec.cj0, x1 - x0, y1 - y0, spec.cnx, nz)


def source(text, function):
    """Restrict only the private, complete storm pipeline."""
    start = text.index("void " + function + "(") + len("void " + function + "(")
    head = text[:start]
    body = text[start:]
    if function == "nssl2_sediment_all_parallel_64":
        import re
        columns = list(re.finditer(r"    const int col = blockIdx\.x \* ([248]) \+ threadIdx\.x;", body))
        if len(columns) != 1 or body.index("if (category == 6)") > columns[0].start():
            raise RuntimeError("NSSL grouped fallout layout changed")
        marker, width = columns[0].group(0, 1)
        # All columns share votes and barriers. Keep the original
        # grouping, including at row transitions. Category six above this
        # point uses a flattened volume index and must not take the exit.
        test = f"""
    const int left = blockIdx.x * {width};
    const int row = left / nx;
    const int x0 = left - row * nx;
    if (x0 + {width} <= nx &&
        (row < first_y || row >= past_y || x0 + {width} <= first_x || x0 >= past_x)) return;
"""
        return (head + "int first_x, int past_x, int first_y, int past_y, " +
                body.replace(marker, test + marker, 1))
    pitch = {"nssl2_nucond_storm": "horizontal_size", "nssl2_fused_gs": "ncol"}[function]
    marker = """    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;"""
    grid = f"""    const int local_x = blockDim.x * blockIdx.x + threadIdx.x;
    if (local_x >= live_width) return;
    const int idx = start_cell + blockIdx.z * {pitch} + blockIdx.y * row_pitch + local_x;"""
    if marker not in body:
        raise RuntimeError("NSSL column layout changed")
    return (head + "int start_cell, int live_width, int row_pitch, " +
            body.replace(marker, grid, 1))
