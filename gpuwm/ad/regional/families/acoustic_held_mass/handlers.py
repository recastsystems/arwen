# SPDX-License-Identifier: Apache-2.0
#
# Lineage of the forward code: WRF v4.8.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
"""Adjoint and tangent-linear of the column mass update under ``mu_relax_version = "wrf_481"``.

``gpuwm.core.wrf_later``, unit ``acoustic_wrf481``: inside the specified rows the pull of the column mass toward the
boundary data, ``rmu``, moves the mass (``dtau * rmu``) and the divergence damping's tendency (``rmu``) and is left out of
omega; in those rows the update is the kept one.  Both parts are linear in ``rmu``, so the kept kernel's derivative
(``families/acoustic_adv``) at ``rmu = 0`` inside the rows, with the two terms beside it, is this one's.
"""
from __future__ import annotations

import cupy as cp

from gpuwm.ad.regional.families.acoustic_adv import acoustic_col_ad as kept
from gpuwm.ad.regional.families.acoustic_adv.handlers import CONSTANT_ARGUMENTS as KEPT_CONSTANTS

MU_PP, RMU, MUDF, WRITE_MUDF = 5, 7, 8, 9
#: kernel -> (its adjoint, its tangent-linear, the position of dtau, of spec_zone)
KERNELS = {
    "advance_mu_th": (kept.bwd_advance_mu_th, kept.jvp_advance_mu_th, 27, 34),
    "advance_mu_th_msf": (kept.bwd_advance_mu_th_msf, kept.jvp_advance_mu_th_msf, 30, 37),
}


def _inside(field, spec_zone: int):
    ny, nx = field.shape
    return field[spec_zone:ny - spec_zone, spec_zone:nx - spec_zone]


def _rows_only(field, spec_zone: int):
    out = field.copy()
    _inside(out, spec_zone)[...] = 0
    return out


def _with(values, index: int, value) -> tuple:
    return (*values[:index], value, *values[index + 1:])


class _OwnMass:
    """The gradients a window hands over, with ``rmu``'s in a buffer of its own."""

    def __init__(self, grads, mass):
        self.grads, self.mass = grads, mass

    def __contains__(self, index) -> bool:
        return index in self.grads

    def get(self, index, default=None):
        return self.mass if index == RMU else self.grads.get(index, default)


def _adjoint(name: str):
    backward, _, at_dtau, at_zone = KERNELS[name]

    def bwd(meta_launch, pre_args, cotangents_out, grads_in):
        dtau, zone = float(pre_args[at_dtau]), int(pre_args[at_zone])
        pulled = grads_in.get(RMU)
        mass = None if pulled is None else cp.zeros_like(pulled)
        backward(meta_launch, _with(pre_args, RMU, _rows_only(pre_args[RMU], zone)), cotangents_out,
                 _OwnMass(grads_in, mass))
        if pulled is None:
            return
        inside = _inside(mass, zone)
        inside[...] = 0
        if cotangents_out.get(MU_PP) is not None:
            inside += dtau * _inside(cotangents_out[MU_PP], zone)
        if int(pre_args[WRITE_MUDF]) and cotangents_out.get(MUDF) is not None:
            inside += _inside(cotangents_out[MUDF], zone)
        pulled += mass

    return bwd


def _tangent(name: str):
    _, forward, at_dtau, at_zone = KERNELS[name]

    def jvp(meta_launch, pre_args, tangents_in):
        dtau, zone = float(pre_args[at_dtau]), int(pre_args[at_zone])
        given = tangents_in.get(RMU)
        if given is not None:
            tangents_in = {**tangents_in, RMU: _rows_only(given, zone)}
        out = forward(_with(pre_args, RMU, _rows_only(pre_args[RMU], zone)), tangents_in)
        if given is not None:
            _inside(out[MU_PP], zone)[...] += dtau * _inside(given, zone)
            if int(pre_args[WRITE_MUDF]):
                _inside(out[MUDF], zone)[...] += _inside(given, zone)
        return out

    return jvp


HANDLERS = {f"acoustic_wrf481::{name}": _adjoint(name) for name in KERNELS}
JVP_HANDLERS = {f"acoustic_wrf481::{name}": _tangent(name) for name in KERNELS}
CONSTANT_ARGUMENTS = {name: KEPT_CONSTANTS[name] for name in KERNELS if name in KEPT_CONSTANTS}
