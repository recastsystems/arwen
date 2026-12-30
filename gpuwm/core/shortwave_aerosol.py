"""WRF's shortwave aerosol (``aer_opt`` 1, 2 and 3) for the default radiation, RTE+RRTMGP.

The optics are those of the older RRTMG shortwave: the same producers, tables and kernels give optical depth, single
scattering albedo and asymmetry for each column, band and model layer.  RRTMGP has RRTMG's fourteen shortwave bands
in another order: RRTMG lists its widest band, 820 to 2600 cm-1, last, and RRTMGP lists it first, as 820 to 2680
cm-1.  All other limits are the same numbers, so each band takes the optics made for it.  The 80 cm-1 between the two
limits hold 0.1 percent of the sun.

As in WRF, the longwave takes no aerosol, and the layers above the model top hold none.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from gpuwm.core.device_cache import cuda_cache

#: RRTMG's band (0 is 2600 to 3250 cm-1, 13 is 820 to 2600) for each of RRTMGP's fourteen shortwave bands.
RRTMG_BANDS = (13, *range(13))
#: Columns of one shortwave piece with aerosol: its optics take 42 numbers a layer and column.
COLUMN_CHUNK = 16384
#: Columns whose monthly climatology (864 numbers each) is on the card at once.
CLIMATOLOGY_COLUMNS = 8192


@cuda_cache(maxsize=None, ready=True)
def _climatology_tables():
    """The six-type climatology and its band tables, on the card once."""
    import cupy as cp

    from gpuwm.core.rrtmg_sw import load_aer1_tables
    tables = load_aer1_tables()
    return SimpleNamespace(
        host=tables, climatology={name: cp.asarray(value) for name, value in tables.aer1_climatology.items()})


def prepare(adapter, *, atmosphere, fields, state, cfg):
    """The aerosol of one radiation call, or ``None`` with ``aer_opt = 0``."""
    if not int(getattr(cfg, "aer_opt", 0) or 0):
        return None
    return ShortwaveAerosol(adapter, atmosphere, fields, state, cfg)


class ShortwaveAerosol:
    """Aerosol optics by pieces of columns, and the sums the history carries.

    A piece is a slice of the columns or an index array of them.  :meth:`rrtmg` makes its optics and keeps its share
    of the diagnostics; :meth:`rest` makes the diagnostics of the columns the shortwave left out, those in the dark.
    """

    def __init__(self, adapter, atmosphere, fields, state, cfg):
        import cupy as cp

        self.option, self.cfg = int(cfg.aer_opt), cfg
        self.nz, self.ny, self.nx = (int(n) for n in atmosphere["pressure"].shape)
        self.ncol = self.ny * self.nx
        self.inputs = {"p": atmosphere["pressure"]}
        self.tables = self.aodtot = self.aod = self.diagnostics = None
        self.stock = self.option == 3 and cfg.rrtmg_aer3_source == "wrf_461"
        if self.option == 1:
            from gpuwm.core.solar import radiation_calendar
            self.julian = radiation_calendar(
                adapter.start_time, float(state.elapsed_seconds),
                generation=getattr(cfg, "solar_generation", "wrf_480"))[0]
            self.inputs["p_interface"] = atmosphere["p_interface"]
            self.latitude = cp.ascontiguousarray(cp.asarray(adapter.latitude_deg, cp.float32)).reshape(-1)
            self.longitude = cp.ascontiguousarray(cp.asarray(adapter.longitude_deg, cp.float32)).reshape(-1)
            self.tables = _climatology_tables()
            self.aodtot = cp.zeros(self.ncol, cp.float32)
            return
        self.inputs.update(t=atmosphere["temperature"], qv=state.qv, dz=atmosphere["dz"])
        if self.option == 2:
            from gpuwm.core.aer_opt2 import auxiliary_inputs
            self.inputs["height"] = state.ht
            planes = fields.get("aerosol_inputs")
            if planes is None:
                planes = auxiliary_inputs(cfg, adapter.start_time, state.elapsed_seconds, (self.ny, self.nx))
            self.planes = {name: cp.asarray(value, dtype=cp.float32).reshape(-1) for name, value in planes.items()}
        else:
            for name in ("nwfa", "nifa"):
                value = getattr(state, name, None)
                if value is None:
                    raise ValueError(
                        f"aer_opt=3 reads the Thompson aerosol numbers (state.nwfa, state.nifa; mp_physics=28) and "
                        f"this state carries no {name}: the shortwave would run zero aerosol under aer_opt=3")
                self.inputs[name] = value
            self.over_land = fields["xland"] if cfg.rrtmg_aer3_type_source == "landmask" else None
        if self.option == 2 or self.stock:
            self.aod = cp.zeros((self.nz, self.ncol), cp.float32)
            self.diagnostics = cp.zeros((self.ncol, 4), cp.float32)

    def _piece(self, columns):
        """The inputs of a piece, each (column, level) or (column,), bottom level first."""
        import cupy as cp

        def take(value):
            if value.ndim == 2:
                return cp.ascontiguousarray(cp.asarray(value, cp.float32).reshape(-1)[columns])
            return cp.ascontiguousarray(cp.asarray(value, cp.float32).reshape(value.shape[0], -1)[:, columns].T)
        return SimpleNamespace(**{name: take(value) for name, value in self.inputs.items()})

    def rrtmg(self, columns):
        """``(tau, ssa, asymmetry)`` of a piece, each (column, RRTMG band, layer), the bottom layer first."""
        x = self._piece(columns)
        if self.option == 1:
            return self._climatology(x, columns)
        if self.option == 2:
            from gpuwm.core import aer_opt2 as user
            cfg = self.cfg
            tau, ssa, asymmetry, aod, diagnostics = user.optics_device(
                x.p, x.t, x.qv, x.dz, x.height, aer_type=cfg.aer_type,
                options=tuple(getattr(cfg, name) for name in user.OPTION_KEYS),
                values=tuple(getattr(cfg, name) for name in user.VALUE_KEYS),
                inputs={name: value[columns] for name, value in self.planes.items()})
            self.aod[:, columns] = aod.T
            self.diagnostics[columns] = diagnostics
            return tau, ssa, asymmetry
        if self.stock:
            from gpuwm.core.wrf_stock_aer3 import optics_device
            (tau, asymmetry, ssa), _, diagnostics = optics_device(x.p, x.t, x.qv, x.dz, x.nwfa, x.nifa)
            # WRF leaves AOD5503D alone under this option.
            for place, row in enumerate((2, 3, 0, 1)):
                self.diagnostics[columns, place] = diagnostics[row]
            return tau, ssa, asymmetry
        from gpuwm.core import rrtmg_aerosol_optics as thompson
        land = self.over_land
        kind = {} if land is None else {
            "aer_type": thompson.aer_type_from_xland_device(land.reshape(-1)[columns])}
        tau, asymmetry, ssa, _ = thompson.aer3_sw_optics_device(
            x.p, x.t, x.qv, x.dz, x.nwfa, x.nifa, self.nz, **kind)
        return tau, ssa, asymmetry

    def _climatology(self, x, columns):
        """The six-type climatology of this day on the piece's own pressures."""
        import cupy as cp

        from gpuwm.core import rrtmg_aerosol_optics as tegen
        lat, lon = self.latitude[columns], self.longitude[columns]
        depth, total = [], []
        for first in range(0, int(lat.size), CLIMATOLOGY_COLUMNS):
            part = slice(first, first + CLIMATOLOGY_COLUMNS)
            monthly = tegen.aer1_climatology_device(lat[part], lon[part], self.tables.climatology)
            layers, whole, _ = tegen.aer1_time_pressure_device(
                monthly, self.julian, x.p[part], x.p_interface[part], self.tables.climatology)
            depth.append(layers)
            total.append(whole)
            del monthly
        layers = depth[0] if len(depth) == 1 else cp.concatenate(depth)
        self.aodtot[columns] = total[0] if len(total) == 1 else cp.concatenate(total)
        tau, asymmetry, ssa = tegen.aer1_sw_optics_device(layers, self.nz + 1, self.tables.host)
        return tau, ssa, asymmetry

    def modern(self, columns, nlay, kind):
        """The optics of a piece as :func:`gpuwm.core.chem_radiation.solve_sw` mixes them: (column, layer, RRTMGP
        band), no aerosol above the model top."""
        import cupy as cp

        if kind != "sw":
            raise ValueError("WRF's aer_opt acts on the shortwave alone")
        made = self.rrtmg(columns)
        order = np.asarray(RRTMG_BANDS)
        out = []
        for value in made:
            wide = cp.zeros((value.shape[0], nlay, len(RRTMG_BANDS)), cp.float32)
            wide[:, :self.nz] = value[:, order, :self.nz].transpose(0, 2, 1)
            out.append(wide)
        return tuple(out)

    def rest(self, dark):
        """The diagnostics of the ``dark`` columns (an index array), which no shortwave piece covered."""
        if self.aodtot is None and self.diagnostics is None:
            return
        for first in range(0, int(dark.size), COLUMN_CHUNK):
            self.rrtmg(dark[first:first + COLUMN_CHUNK])

    def publish(self, result):
        """Hand the diagnostics of the call to the driver."""
        import cupy as cp

        plane = (self.ny, self.nx)
        if self.aodtot is not None:
            result.aodtot = self.aodtot.reshape(plane)
        if self.diagnostics is not None:
            from gpuwm.core.aer_opt2 import INPUT_FIELDS
            result.aod5503d = self.aod.reshape(self.nz, *plane)
            result.aerosol2d = {name: cp.ascontiguousarray(self.diagnostics[:, i]).reshape(plane)
                                for i, name in enumerate(INPUT_FIELDS)}


def storage_bytes(cfg, p_top, column_chunk, columns):
    """The bytes of :func:`memory_shapes` for a window of ``columns`` columns."""
    return sum(4 * int(np.prod(shape, dtype=np.int64))
               for part in memory_shapes(cfg, p_top, column_chunk, columns) for shape in part.values())


def memory_shapes(cfg, p_top, column_chunk, columns=None):
    """What the aerosol holds on the card beside the radiation, as ``(kept, during a call)``."""
    from gpuwm.config import radiation_scheme_ids
    from gpuwm.physics_compat import RRTMG_VARIANT_LEGACY, rrtmg_variant
    option = int(getattr(cfg, "aer_opt", 0) or 0)
    if not option or int(radiation_scheme_ids(cfg)[1]) != 4 or rrtmg_variant(cfg) == RRTMG_VARIANT_LEGACY:
        return {}, {}
    from gpuwm.core.rrtmgp import rrtmgp_above_model_layer_counts
    nz, columns = int(cfg.nz), int(cfg.nx) * int(cfg.ny) if columns is None else int(columns)
    nc = min(columns, COLUMN_CHUNK, int(column_chunk or COLUMN_CHUNK))
    kept, call = {}, {
        "shortwave_aerosol/inputs": (7, nc, nz + 1),
        "shortwave_aerosol/bands": (3, nc, 14, nz + 1),
        "shortwave_aerosol/bands_in_order": (3, nc, 14, nz + max(rrtmgp_above_model_layer_counts(p_top))),
    }
    if option == 1:
        kept["shortwave_aerosol/climatology"] = _climatology_shape()
        part = min(nc, CLIMATOLOGY_COLUMNS)
        call["shortwave_aerosol/monthly"] = (part, 13, 12, 6)
        call["shortwave_aerosol/six_types"] = (2, nc, nz, 6)
        call["shortwave_aerosol/depth"] = (columns,)
    elif option == 2 or cfg.rrtmg_aer3_source == "wrf_461":
        call["shortwave_aerosol/depth"] = (nz, columns)
        call["shortwave_aerosol/sums"] = (2, 4, columns)
        call["shortwave_aerosol/planes"] = (4, columns)
    return kept, call


def _climatology_shape():
    import json

    from gpuwm.ingest.rrtmg_coeffs import DATA_DIR
    arrays = json.loads((DATA_DIR / "rrtmg_aer1_manifest.json").read_text())["arrays"]
    return (sum(int(np.prod(row["shape"])) for row in arrays.values()),)
