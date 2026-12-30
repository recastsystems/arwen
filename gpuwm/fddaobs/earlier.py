"""Checkpoints with observation nudging that an earlier version wrote.

The identity of the reports holds the text of the kernels, so that a forecast does not go on with other arithmetic.  The
texts named here have the arithmetic of the present ones, word for word.  They differ in where the weights and the surface
ratios of the last call lie: in the order of WRF's arrays, with a column and a row more than there are mass cells.
"""
from __future__ import annotations

import hashlib
import json

#: What the identity held of the kernels: the versions, the digest of kernels.cu with forecast.cu, that of theta_m.cu.
SAME_ARITHMETIC = (
    ("3.1.2, 3.1.3", "7f1a309244067ca6ccd96e6784435eccccc7653b1ea8765c61e9a2c33be5a514",
     "8a9e362076fdbf5a23662042710e1efa8e9987272d7a1bed2c4f801051e1c28c"),
)


def identity(reports, kernels: str, theta_m: str | None) -> str:
    """The digest of the reports as the Rust reader describes them, their start time, and the text of the kernels."""
    words = {key: value for key, value in reports.items() if key != "workers"}
    words["cuda_source_sha256"] = kernels
    if theta_m is not None:
        words["theta_m_source_sha256"] = theta_m
    return hashlib.sha256(json.dumps(words, sort_keys=True).encode()).hexdigest()


def identities(reports, moist_theta: bool) -> tuple[str, ...]:
    """The digests the same reports had in the versions of :data:`SAME_ARITHMETIC`."""
    return tuple(identity(reports, kernels, theta_m if moist_theta else None)
                 for _versions, kernels, theta_m in SAME_ARITHMETIC)


def laid_as_now(stored, shape) -> None:
    """Lay the weights and the surface ratios in ``stored``, a checkpoint's arrays, as this version keeps them.

    ``shape`` is the domain's: levels, rows, columns of mass cells.  Arrays that lie so already stay as they are, and any
    others go on to the reader's comparison of shapes.
    """
    levels, rows, columns = (int(n) for n in shape)
    plane = (rows + 1, columns + 1)
    ways = {"savwt": lambda a: a.reshape(plane[0], levels, plane[1], 6)[:rows, :, :columns].transpose(3, 1, 0, 2),
            **dict.fromkeys(("uratx", "vratx", "tratx"), lambda a: a.reshape(plane)[:rows, :columns])}
    for name, lay in ways.items():
        held = stored.get("state/fddaobs_" + name)
        if held is not None and held.shape == (plane[0] * plane[1] * (6 * levels if name == "savwt" else 1),):
            stored["state/fddaobs_" + name] = lay(held).copy()
