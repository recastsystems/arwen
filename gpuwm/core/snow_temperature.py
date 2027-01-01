"""Optional post-LSM temperature bound for snow-covered land."""
from __future__ import annotations

import os

from gpuwm.core import constants as c


def selection() -> str:
    """Read once per driver. The ordinary setting keeps each scheme's writer."""
    mode = os.environ.get("GPUWM_SNOW_T2", "native").strip().lower()
    if mode not in ("native", "bounded", "log_profile", "stable_profile"):
        raise ValueError("GPUWM_SNOW_T2 must be native, bounded, log_profile or stable_profile")
    return mode


def bound(fields, lowest, *, xp) -> None:
    """Limit snow T2 to the skin and lowest-air temperatures on the same call.

    WRF 4.8.1 module_sf_sfcdiags.F inverts the Noah heat flux with CHS2.
    A flux computed with a different exchange velocity can put T2 outside
    the two endpoints. Use the endpoint test of module_sf_sfcdiags_ruclsm.F
    after the land, canopy and lake writers. This is a diagnostic option,
    leaving the heat flux, skin, moisture and transfer coefficients alone.
    """
    fields["t2"][...], fields["th2"][...] = _diagnose(fields, lowest, xp=xp)


def _diagnose(fields, lowest, *, xp, height=None, stability=False):
    """Return a new pair, preserving the prognostic driver's live buffers."""
    skin, t2, th2 = fields["tsk"], fields["t2"], fields["th2"]
    real = t2.dtype.type
    snow_land = ((fields["xland"] < real(1.5)) & (fields["snow"] > real(0))
                 & (fields["xice"] <= real(0)))
    lo = xp.minimum(skin, lowest)
    hi = xp.maximum(skin, lowest)
    change = snow_land & ((t2 < lo) | (t2 > hi)) & xp.isfinite(t2)
    bounded = xp.minimum(hi, xp.maximum(lo, t2))
    if height is not None:
        # A roughness length for heat of 0.1 mm (one tenth of Noah's
        # 1 mm snow momentum roughness). Use only on the unlit, stably
        # stratified snow surface, with the first mass point above 2 m.
        profile = (snow_land & (fields["snowh"] > real(0))
                   & (fields["swdown"] <= real(1)) & (lowest > skin)
                   & (height > real(2)) & xp.isfinite(t2)
                   & xp.isfinite(height) & xp.isfinite(lowest))
        z0 = real(0.0001)
        z1 = xp.maximum(height, real(2))
        screen = xp.log1p(real(2) / z0)
        first = xp.log1p(z1 / z0)
        if stability:
            # Log-linear heat profile. RMOL is 1/L. As in MYNN's land
            # branch, limit the positive first-level z/L to 20. This
            # option uses the linear heat correction even at high z/L.
            inverse = fields.get("rmol")
            if inverse is None:
                profile &= False
            else:
                finite = xp.isfinite(inverse)
                profile &= finite
                inverse = xp.where(finite, inverse, real(0))
                zeta = xp.clip(inverse * z1, real(0), real(20))
                screen = screen + real(10) * (zeta / z1)
                first = first + real(5) * zeta
        fraction = screen / first
        estimate = skin + fraction * (lowest - skin)
        bounded = xp.where(profile, xp.minimum(hi, xp.maximum(lo, estimate)), bounded)
        change |= profile & (bounded != t2)
    # Keep the original TH2 word wherever no correction was made. Some
    # writers compute potential temperature before converting to T2.
    scale = xp.power(real(c.P0) / fields["psfc"], real(c.RCP))
    return xp.where(change, bounded, t2), xp.where(change, bounded * scale, th2)


def history(physics, output, *, xp, exner):
    """Use the simultaneous lowest air at a forecast frame, without feedback.

    The PBL and dynamics advance the air after the surface call. The same
    snow bound therefore needs the new air at history time, even when it
    held at the land call. No initial or restart state is rewritten.
    ``exner`` is the driver's own power: the preparation wheel carries this
    module and holds no physics driver to import it from.
    """
    state = physics.state
    if state.elapsed_seconds <= 0:
        return
    air = state.total_theta()[0] * exner(state.p[0])
    height = None
    if physics.snow_t2_mode in ("log_profile", "stable_profile"):
        # First mass height above the ground, half the first layer.
        phi0 = state.phb[0] + state.php[0]
        phi1 = state.phb[1] + state.php[1]
        height = (phi1 - phi0) / air.dtype.type(2 * c.G)
    output["T2"], output["TH2"] = _diagnose(
        physics.fields, air, xp=xp, height=height,
        stability=physics.snow_t2_mode == "stable_profile")
