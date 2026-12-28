"""Conservative vertical remapping between two eta ladders on one column.

An offline child may carry a deeper vertical ladder than the archived parent
it is built from (a 100 m LES child off a 1 km parent wants the levels, not
just the columns).  Moving a state between two ladders has to conserve dry
mass and every water substance it carries, or the child starts from an
atmosphere that holds a different amount of water than the parent did.

The coordinate makes that conservation exact rather than approximate.  WRF's
hybrid coordinate defines the reference dry pressure at an interface as
``pd_f[k] = c3f[k]*mu + c4f[k] + p_top`` (``gpuwm/core/grid.py`` ::
``compute_hybrid_coeffs``).  Because ``c3f[0] = 1``, ``c4f[0] = 0``,
``c3f[nz] = 0`` and ``c4f[nz] = 0`` for every admissible ladder, that
expression collapses at both ends::

    pd_f[0]  = mu + p_top = p_s        (surface)
    pd_f[nz] = p_top                   (model top)

So two ladders that share ``p_top``, ``hybrid_opt`` and ``etac`` partition
*exactly the same* physical mass interval ``[0, mu]``, with coincident
endpoints and no extrapolation anywhere.  Remapping is then rebinning of an
integral between two partitions of one interval -- exact by construction, not
exact to a tolerance.  Those three parameters are therefore required to match
(:func:`require_shared_column_basis`); allowing a per-domain ``p_top`` would
break the endpoint identity this module rests on.

Layer dry mass is ``dm[k] = -dnw[k]*(c1h[k]*mu + c2h[k])``, which is the same
weight ``gpuwm/offline_child.py`` :: ``_couple_parent`` already forms as
``chm`` and the same one ``gpuwm/core/grid.py`` uses in its discrete
hydrostatic recurrence.  This module computes it through
``compute_hybrid_coeffs`` so it is the tree's own arithmetic and not a second
transcription of it.

Everything here is host NumPy in float64 and runs once at prepare time.  The
integration loop is untouched.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gpuwm.core import constants as c
from gpuwm.core.grid import compute_hybrid_coeffs
from gpuwm.ingest import host_arrays


class VerticalRemapRefusal(ValueError):
    """A remap that would not conserve, or a coordinate that is folded."""


@dataclass(frozen=True)
class ColumnBasis:
    """The three coordinate parameters two ladders must share.

    Sharing them is what makes ``pd_f`` span exactly ``[p_top, p_s]`` on both
    ladders; see the module docstring.
    """

    p_top: float
    hybrid_opt: int
    etac: float


@dataclass(frozen=True)
class VerticalRemapReceipt:
    """What one remap actually did to one field.

    Reported rather than assumed: a remap that silently failed to conserve
    would otherwise reach the child as a plausible-looking atmosphere.
    """

    field: str
    source_levels: int
    target_levels: int
    source_integral: float
    target_integral: float
    max_relative_drift: float
    min_source_layer_mass_pa: float
    min_target_layer_mass_pa: float
    minimum_value: float

    def summary(self) -> str:
        return (
            f"{self.field}: {self.source_levels}->{self.target_levels} levels, "
            f"column integral {self.source_integral:.9e} -> "
            f"{self.target_integral:.9e} "
            f"(max relative drift {self.max_relative_drift:.3e}), "
            f"min layer mass {self.min_target_layer_mass_pa:.4g} Pa, "
            f"min value {self.minimum_value:.6g}")


def require_shared_column_basis(source: ColumnBasis, target: ColumnBasis,
                                *, context: str) -> None:
    """Refuse two ladders whose columns are not the same mass interval.

    ``pd_f[0] = p_s`` and ``pd_f[nz] = p_top`` hold identically only when
    ``p_top``, ``hybrid_opt`` and ``etac`` agree.  Let one of them differ and
    the two ladders stop spanning the same physical column: the operator would
    have to extrapolate above the model top, where there is no reference
    state to extrapolate from.  Refused rather than silently rescaled.
    """

    drift = []
    if float(source.p_top) != float(target.p_top):
        drift.append(f"p_top {source.p_top!r} -> {target.p_top!r}")
    if int(source.hybrid_opt) != int(target.hybrid_opt):
        drift.append(f"hybrid_opt {source.hybrid_opt!r} -> {target.hybrid_opt!r}")
    if float(source.etac) != float(target.etac):
        drift.append(f"etac {source.etac!r} -> {target.etac!r}")
    if drift:
        raise VerticalRemapRefusal(
            f"{context}: a vertical remap requires both ladders to share "
            f"p_top, hybrid_opt and etac, but {', '.join(drift)}.  Only then "
            "does the hybrid reference dry pressure span exactly "
            "[p_top, p_s] on both, giving the two ladders coincident "
            "endpoints; with any of the three changed the remap would have "
            "to extrapolate above the model top, where there is no state to "
            "extrapolate from.  Refine the level COUNT and leave these three "
            "shared.")


def _column_shape(edges: np.ndarray, name: str) -> tuple[int, ...]:
    if edges.ndim < 1 or edges.shape[0] < 2:
        raise VerticalRemapRefusal(
            f"{name} must carry at least two interfaces, got shape "
            f"{edges.shape}")
    return edges.shape[1:]


def dry_mass_edges(znw, *, hybrid_opt: int, etac: float, p_top: float,
                   mu) -> np.ndarray:
    """Cumulative dry mass at every interface, surface (``mu``) to top (0).

    ``mu`` is the FULL column dry mass (``MUB + MU``) and may carry trailing
    horizontal axes; the result is ``(nz + 1,) + np.shape(mu)``.

    Computed through ``compute_hybrid_coeffs`` so this is the tree's own
    coordinate arithmetic rather than a second transcription of it:
    ``m[k] = c3f[k]*mu + c4f[k]``, which is ``pd_f[k] - p_top``.
    """

    znw = np.asarray(znw, dtype=np.float64)
    if znw.ndim != 1 or znw.size < 2:
        raise VerticalRemapRefusal(
            f"znw must be one ladder of at least two interfaces, got shape "
            f"{znw.shape}")
    if znw[0] != 1.0 or znw[-1] != 0.0 or not np.all(np.diff(znw) < 0.0):
        raise VerticalRemapRefusal(
            "znw must decrease strictly from 1.0 at the surface to 0.0 at "
            f"the model top, got {znw[0]!r} .. {znw[-1]!r}")
    mu = np.asarray(mu, dtype=np.float64)
    hy = compute_hybrid_coeffs(znw, int(hybrid_opt), float(etac),
                               float(c.P0), float(p_top))
    edges, thinnest = host_arrays.ladder(hy["c3f"], hy["c4f"], mu)

    # WRF's own coordinate-validity check (compute_vcoord_1d_coeffs): the
    # reference dry pressure must decrease with k in every column.  At
    # hybrid_opt=2 the Klemp cubic's dB/deta exceeds 1 near the ground, so a
    # column over high terrain (small mu) can reach c1h*mu + c2h <= 0.  That
    # is a folded coordinate, and alt = dphi/dm would divide by it and carry
    # an inf into the child rather than raising.
    if not thinnest > 0.0:
        raise VerticalRemapRefusal(
            f"hybrid coordinate is folded (hybrid_opt={int(hybrid_opt)}, "
            f"etac={float(etac)}, p_top={float(p_top)} Pa): the smallest "
            f"layer dry mass is {thinnest:.2f} Pa, so the reference "
            "dry pressure stops decreasing with height and the column is not "
            "orderable (WRF compute_vcoord_1d_coeffs validity check).  "
            "Terrain is too high for this etac -- reduce etac.  Refused "
            "rather than returning the inf that alt = dphi/dm would give.")
    return edges


def layer_masses(edges) -> np.ndarray:
    """Per-layer dry mass ``dm`` from interface cumulative masses."""

    edges = np.asarray(edges, dtype=np.float64)
    _column_shape(edges, "edges")
    return edges[:-1] - edges[1:]


def column_integral(edges, values) -> np.ndarray:
    """Mass-weighted column integral ``sum(values*dm)`` of a layer field."""

    edges = np.asarray(edges, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    dm = layer_masses(edges)
    if values.shape != dm.shape:
        raise VerticalRemapRefusal(
            f"layer field shape {values.shape} does not match the "
            f"{dm.shape} layers of its ladder")
    return (values * dm).sum(axis=0)


def _columns(src_edges, dst_edges, values, extra: int, what: str):
    """Both ladders and the field in float64, their shapes checked."""
    src, dst, values = (host_arrays.contiguous(value) for value in (src_edges, dst_edges, values))
    cols, dcols = _column_shape(src, "src_edges"), _column_shape(dst, "dst_edges")
    if cols != dcols:
        raise VerticalRemapRefusal(
            f"source columns {cols} and target columns {dcols} differ; a "
            "remap moves one column between two ladders")
    levels = (src.shape[0] - 1 + extra, *cols)
    if values.shape != levels:
        raise VerticalRemapRefusal(
            f"{what} shape {values.shape} does not match the {levels} "
            f"{'interfaces' if extra else 'layers'} of the source ladder")
    return src, dst, values


def remap_layer_means(src_edges, values, dst_edges, *,
                      linear: bool = False) -> np.ndarray:
    """Exact integral rebinning of a layer-mean field between two ladders.

    Conservative, monotone and positivity preserving: the result is the exact
    layer mean of the piecewise-constant source density over each target
    layer.  A target layer contained in one source layer takes that source
    value with NO arithmetic at all, which makes a matched pair of ladders
    the exact bitwise identity and makes a pure refinement exact wherever a
    child layer nests inside a parent layer.

    ``linear`` gives each source layer a limited slope
    (the centred difference where the layer lies between its neighbours, held
    to twice the smaller one-sided jump across it; zero at an extremum and in the first and last layer) instead of one value.  It keeps every property
    above; a layer that is refined is then a profile, not a stair, which a
    field with a vertical gradient the physics reads (potential temperature,
    vapour, wind) needs: a stair in potential temperature is neutral inside
    every parent layer and twice as stable at its edge.
    """

    src, dst, values = _columns(src_edges, dst_edges, values, 0, "layer field")
    return host_arrays.remap_columns(src, values, dst, "profile" if linear else "mean")


def remap_interface_values(src_edges, values, dst_edges) -> np.ndarray:
    """Remap an interface field (``w``) linearly in dry mass.

    Exact at both ends, where the two ladders' interfaces coincide, and exact
    at any interior interface the two ladders share.
    """

    src, dst, values = _columns(src_edges, dst_edges, values, 1, "interface field")
    return host_arrays.remap_columns(src, values, dst, "interface")


def remap_receipt(field: str, src_edges, values, dst_edges,
                  remapped) -> VerticalRemapReceipt:
    """Measure one completed layer-field remap.

    Reported for every remap that runs.  A conservation number that is never
    printed is a conservation number nobody checked.
    """

    src, dst = host_arrays.contiguous(src_edges), host_arrays.contiguous(dst_edges)
    before, after, drift, thin, thin_after, least = host_arrays.remap_receipt(src, values, dst, remapped)
    # A column whose integral is exactly zero (a species this scheme does not
    # carry) scales by 1 instead of dividing by zero; its drift is then an
    # absolute number, and for an all-zero field that is exactly 0.
    return VerticalRemapReceipt(
        field=str(field),
        source_levels=int(src.shape[0] - 1),
        target_levels=int(dst.shape[0] - 1),
        source_integral=before,
        target_integral=after,
        max_relative_drift=drift,
        min_source_layer_mass_pa=thin,
        min_target_layer_mass_pa=thin_after,
        minimum_value=least,
    )


def geopotential_thickness_per_mass(phi, edges) -> np.ndarray:
    """``alt = dphi/dm``, the quantity the dycore itself diagnoses.

    ``gpuwm/core/diagnostics.py`` :: ``update_diagnostics`` computes exactly
    this at ``hypsometric_opt=1`` as ``-dphi*rdnw/(c1h*mu + c2h)``.
    """

    phi, edges = host_arrays.contiguous(phi), host_arrays.contiguous(edges)
    _column_shape(edges, "edges")
    if phi.shape != edges.shape:
        raise VerticalRemapRefusal(
            f"geopotential shape {phi.shape} does not match the "
            f"{edges.shape} interfaces of its ladder")
    return host_arrays.layer_rise(phi, edges)


def rebuild_geopotential(phi_surface, alt, edges) -> np.ndarray:
    """Integrate ``phi[k+1] = phi[k] + alt[k]*dm[k]`` from the surface.

    The exact inverse of :func:`geopotential_thickness_per_mass`, so a child
    built this way satisfies the dycore's own discrete hydrostatic relation
    rather than merely coming close to it.  Interpolating PHI directly in
    some other coordinate (eta, height) would preserve the column DEPTH --
    both ladders share the endpoints -- while leaving the child's diagnosed
    ``alt`` inconsistent with the thermodynamics it was remapped alongside.
    """

    alt, edges = host_arrays.contiguous(alt), host_arrays.contiguous(edges)
    layers = (edges.shape[0] - 1, *_column_shape(edges, "edges"))
    if alt.shape != layers:
        raise VerticalRemapRefusal(
            f"alt shape {alt.shape} does not match the {layers} layers of "
            "its ladder")
    return host_arrays.stack_rises(phi_surface, alt, edges)


__all__ = [
    "ColumnBasis",
    "VerticalRemapReceipt",
    "VerticalRemapRefusal",
    "column_integral",
    "dry_mass_edges",
    "geopotential_thickness_per_mass",
    "layer_masses",
    "rebuild_geopotential",
    "remap_interface_values",
    "remap_layer_means",
    "remap_receipt",
    "require_shared_column_basis",
]
