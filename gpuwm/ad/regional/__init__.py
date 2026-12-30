# SPDX-License-Identifier: Apache-2.0
"""Tangent-linear and adjoint of the ArWen regional engine, for one physics suite.

Supported suite (anything else is refused, naming the option): Thompson
microphysics, YSU boundary layer, revised MM5 surface layer, Noah land
surface, RTE+RRTMGP radiation, no cumulus, 2-D Smagorinsky diffusion
(``km_opt=4``), the monotonic 6th-order filter (``diff_6th_opt=2``) or none,
specified lateral boundaries, no sea ice.  Also, experimental: the 100 m large-eddy
configuration (``km_opt=2`` or ``3``, Kessler or Thompson, periodic; ``gpuwm.ad.regional.les``),
with opt-in approximate stabilisers on ``Adjoint(...)`` (all off by default).

Doors:
  ``gpuwm adjoint-test CASE --steps 1,6``      the gates on a built-in case
  ``gpuwm sensitivity CASE --steps N --measure FIELD[:box]``  a gradient field
  ``--wrfinput DIR [--spinup S]`` on either command: a real domain from a
  WRF-style real-data start folder (experimental, opt-in)
  ``gpuwm.ad.regional.adjoint_test(...)``, ``sensitivity(...)``, ``Adjoint``

Experimental derivative-only options, every one off by default
(``Regularisation``, options.py): ``diff6_limiter_width`` smooths the 6th-order
filter's limiter in the derivative; ``cloud_fraction="held"`` omits the
sensitivity of radiation to cloud fraction (an approximation); ``trace_ice``
takes Thompson's derivative to a trace of cloud ice at a stated amount;
``trace_cut`` drops the derivative to traces of cloud, rain and ice between two
steps, for windows of more than a few minutes of moist convection.  None of them
changes the forecast that is recorded.

Nothing here is imported by a forecast.  Documentation: docs/adjoint.md.
"""
from __future__ import annotations

from importlib import import_module

__all__ = ["attach", "detach", "attached", "Adjoint", "build_case", "CASES", "PROGNOSTIC",
           "get_field", "set_field", "RefusedOption", "RefusedKernel", "adjoint_test", "sensitivity",
           "SUITE", "Regularisation"]

_LAZY = {
    "attach": "gpuwm.ad.regional.session", "detach": "gpuwm.ad.regional.session",
    "attached": "gpuwm.ad.regional.session", "Adjoint": "gpuwm.ad.regional.session",
    "PROGNOSTIC": "gpuwm.ad.regional.session", "get_field": "gpuwm.ad.regional.session",
    "set_field": "gpuwm.ad.regional.session",
    "build_case": "gpuwm.ad.regional.cases", "CASES": "gpuwm.ad.regional.cases",
    "RefusedOption": "gpuwm.ad.regional.suite", "SUITE": "gpuwm.ad.regional.suite",
    "RefusedKernel": "gpuwm.ad.regional.recorder",
    "Regularisation": "gpuwm.ad.regional.options",
    "adjoint_test": "gpuwm.ad.regional.gates", "sensitivity": "gpuwm.ad.regional.door",
}


def __getattr__(name):
    if name in _LAZY:
        return getattr(import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'gpuwm.ad.regional' has no attribute {name!r}")
