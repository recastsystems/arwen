"""Offline resident-rank proof for chemistry sets past smoke.

The same 2-rank gate as :mod:`tilestream.ranks_smoke_gate`, for a set whose
processes are not smoke's: the domain is built through the prepared cache ->
slab initializer -> pinned store road, the ranked and the resident domain
integrate the same steps with a midpoint disk restart, and the float32 state
and history must match resident words, the float64 domain ledger within
2e-12.  A process proved here is added to
:data:`tilestream.sfire_smoke.RANKED_PROCESSES`.

``dust`` runs GOCART dust (dust_opt = 1) with gravitational settling, dry
and large-scale wet deposition, PBL mixing, the aerosol optics read by RRTMG
(aer_ra_feedback = 1) and the aerosol-aware Thompson coupling: every process
of the dust set.  Its statics (EROD, CLAYFRAC, SANDFRAC) are a smooth
function of each cell's own latitude and longitude, written onto the
resident domain before its prepared cache is sealed, so each rank reads its
window of them from the store as production does.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tilestream.ranks_smoke_gate import SyntheticFire

#: The run of each set this gate proves (the settings that switch every
#: process of the set on).
SETS = {
    "dust": dict(chem_sets="dust", chem_sources="", dust_opt=1,
                 chem_adv_opt=2, chem_mix6_off=True, wetscav_onoff=-1,
                 vertmix_onoff=1, aer_ra_feedback=1),
}
# The storms of a cumulus scheme lift the dust and rain some of it out.
SETS["dust-cumulus"] = dict(SETS["dust"], cu_physics=1)
# Dust, sea salt and the ageing of black and organic carbon, whose emission comes from a yearly inventory.
SETS["gocart"] = dict(SETS["dust"], chem_sets="gocart_primary", chem_sources="edgar-v81", seas_opt=1)
# Sulfur species with a daily background in the prepared store.
SETS["sulfur"] = dict(SETS["gocart"], chem_sets="gocart_simple", chem_sources="edgar-v81,cams-oxidants")
# The gases of the CAMS set, which settle on the ground by Wesely's resistances.
SETS["cams-aq"] = dict(chem_sets="cams_aq", chem_sources="cams-global,edgar-v81", chem_adv_opt=2, vertmix_onoff=1)


class ChemStatics(SyntheticFire):
    """Chemistry statics in place of a fire tape (see the module docstring)."""

    #: Dry enough for GOCART dust to lift (its wetness limit is half the
    #: soil's porosity; the smoke gate's 0.25 is above it on loam).
    soil_moisture = .05

    def __init__(self, directory, name):
        super().__init__(directory)
        self.name = name
        self.balance_sea_layers = name == "sulfur"
        self.sea_in_the_north = bool(SETS[name].get("seas_opt"))
        self.attached = False

    def boundary(self, state, other, cfg):
        super().boundary(state, other, cfg)
        if self.balance_sea_layers:
            import cupy as cp
            from gpuwm.core.constants import RVOVRD
            from gpuwm.core.diagnostics import update_diagnostics

            # The random acoustic fixture perturbs each interface height
            # independently. At 49 levels this can make the lowest two
            # interface pressures equal. Sea salt divides by that layer's
            # air mass. Keep the random temperature and moisture fields,
            # pin the surface and expand each layer by the moist EOS at
            # base pressure before forming either lateral boundary.
            for source in (state, other):
                theta = source.prognostic_theta()
                base = theta - source.theta_perturbation()
                if not source.use_theta_m:
                    theta *= 1 + np.float32(RVOVRD) * source.qv
                thickness = source.phb[1:] - source.phb[:-1]
                source.php[0] = 0
                cp.cumsum(thickness * (theta / base - 1), axis=0, out=source.php[1:])
                update_diagnostics(source)
                sea = slice(cfg.ny // 2, None)
                assert bool(cp.all(source.p[0, sea] > source.p[1, sea]))

            for source in (state, other):
                for row in source.chem.prescribed:
                    # Different columns on either side of a seam catch an
                    # oxidant field gathered from the wrong window.
                    value = getattr(source, row.state_attr)
                    scale = {"oh": 1.e-13, "h2o2": 1.e-9, "no3": 1.e-11}[row.sulfur_role]
                    value[...] = np.float32(scale) * (1 + cp.arange(cfg.nx, dtype=cp.float32) / cfg.nx)

    def store_bundle(self, state, cfg, boundaries, geo):
        from gpuwm.core.chem_statics import attach_solar_geometry

        if self.name == "sulfur":
            attach_solar_geometry(state, geo.grid)
        return super().store_bundle(state, cfg, boundaries, geo)

    def __call__(self, state, cfg):
        # The first call is the resident domain, before its cache is
        # sealed; the ranks' calls find their windows already in the store.
        if self.attached or not state.chem.table.rows_for("emission.dust"):
            return
        from gpuwm.core.chem_statics import attach_dust_static_fields
        import cupy as cp
        lat = cp.asnumpy(state.physics.fields["xlat"]).astype(np.float64)
        lon = cp.asnumpy(state.physics.fields["xlong"]).astype(np.float64)
        wave = 0.5 + 0.5 * np.sin(np.radians(37.0 * lat)) * np.cos(np.radians(23.0 * lon))
        erod = np.stack([0.1 + 0.4 * wave, 0.05 + 0.2 * wave, 0.02 + 0.1 * (1.0 - wave)])
        attach_dust_static_fields(state, {
            "EROD": erod, "CLAYFRAC": 0.1 + 0.2 * (1.0 - wave),
            "SANDFRAC": 0.4 + 0.4 * wave})
        self.attached = True

    def verify(self, state, streamed):
        import json
        import cupy as cp
        from gpuwm.io.ncdata import Dataset
        from gpuwm.core.chem_driver import ledger_report
        from gpuwm.io.wrfout import WrfoutWriter, streamed_carrier_provenance_attrs
        report = ledger_report(state)
        table = state.chem.table
        for process in ("emission.dust", "emission.seasalt", "emission.inventory"):
            for row in table.rows_for(process):
                assert report["rows"][row.name]["emitted_kg"] > 0, (row.name, report)
        nx = streamed.tiled_run.cfg.nx
        seam = np.zeros((1, 2))
        for name in ("chemdiag_edust", "chemdiag_emis_seas"):
            if getattr(state, name, None) is not None:
                seam = cp.asnumpy(getattr(state, name))[..., nx // 2 - 1:nx // 2 + 1]
                assert np.all(seam.sum(axis=tuple(range(seam.ndim - 1))) > 0), (name, seam)
        attrs = streamed_carrier_provenance_attrs(streamed)
        ranked_ledger = json.loads(attrs["GPUWM_CHEM_LEDGER"])
        for name, entry in report["rows"].items():
            # A change is the difference of two masses of the whole air: gigatonnes of a gas leave it their last digits.
            last = 1e-7 + 1e-14 * max(abs(value) for value in entry.values())
            for bucket, value in entry.items():
                np.testing.assert_allclose(ranked_ledger["rows"][name][bucket], value, rtol=2e-12, atol=last)
        fields = streamed.history_fields().materialize()
        cfg = streamed.tiled_run.cfg
        path = self.directory / f"{self.name}-history.nc"
        with WrfoutWriter(path, nx=cfg.nx, ny=cfg.ny, nz=cfg.nz, dx=cfg.dx, dy=cfg.dy,
                          global_attrs=attrs, field_schema=fields,
                          soil_layers=cfg.num_soil_layers) as writer:
            writer.write_frame("2026-01-01_00:00:20", fields)
        with Dataset(path) as tape:
            assert tape.getncattr("GPUWM_CHEM_LEDGER") == attrs["GPUWM_CHEM_LEDGER"]
            for name, value in fields.items():
                disk = np.asarray(tape[name][0])
                if disk.ndim and disk.ndim == value.ndim and disk.shape[0] == value.shape[0] + 1:
                    assert np.all(disk[-1] == 0), name
                    disk = disk[:-1]
                np.testing.assert_array_equal(disk.reshape(value.shape), value, err_msg=name)
        return {"ledger": report, "seam_emission_kg_m2": seam.sum(
                    axis=tuple(range(seam.ndim - 1))).tolist(),
                "history_disk_roundtrip": True}


def run(name="dust", *, devices=None, grid=(1, 2), mode="threads", nsteps=20,
        directory=None):
    from tilestream.ranks_gate import config, integrate
    if name == "sulfur":
        base = replace(config(nx=160, ny=140, nz=49, rung="mynn"), dx=3000., dy=3000.)
    else:
        base = config(nx=96, ny=80, nz=20, rung="mynn")
    cfg = replace(base, mp_physics=28, **SETS[name])
    with TemporaryDirectory(prefix=f"rank-{name}-") as temp:
        out = Path(directory or temp)
        out.mkdir(parents=True, exist_ok=True)
        statics = ChemStatics(out, name)
        from tilestream.suite_gate import _made_up_inventory
        with _made_up_inventory():
            result = integrate(cfg, grid=grid, mode=mode, nsteps=nsteps, devices=devices,
                               change_live=False, prepare=statics,
                               restart_path=out / "ranked-mid.npz",
                               ledger_tolerance=2e-12, wind=25.)
        result["prepared_store"] = statics.prepared_store
        return result


if __name__ == "__main__":
    import sys
    run(*sys.argv[1:2])
