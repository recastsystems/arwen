from types import SimpleNamespace

import numpy as np

from conftest import requires_netcdf_bridge
from gpuwm.ingest import cpu_backend
from gpuwm.offline_child_geography import surface_on_child_geography
from test_offline_child_ice_thickness import WHEN, _parent


@requires_netcdf_bridge
def test_surface_fields_and_branch_counts_match_serial(tmp_path, monkeypatch):
    path = _parent(tmp_path / "parent")
    placement = SimpleNamespace(parent_grid_ratio=27, i_parent_start=4, j_parent_start=4)
    flat = np.zeros((270, 270), np.float32)
    lu = flat + 17
    lu[:, 120:180] = 7
    lu[50:100, 80:120] = 21
    land = lu == 7
    static = {"LU_INDEX": lu, "LANDMASK": land,
              "SCT_DOM": np.where(land, 6, 14), "TMN": flat + 271,
              "GREENFRAC": np.zeros((12, *flat.shape), np.float32)}
    geography = SimpleNamespace(fields=static, landuse_attrs=dict(
        MMINLU="MODIFIED_IGBP_MODIS_NOAH", ISWATER=17, ISLAKE=21, ISICE=15))

    def build(workers):
        monkeypatch.setattr(cpu_backend, "automatic_workers", lambda: workers)
        return surface_on_child_geography(
            path, placement=placement, geography=geography, num_soil_layers=4,
            valid_time=WHEN, terrain_child=flat)

    serial = build(1)
    parallel = build(4)
    assert serial.receipt == parallel.receipt
    assert list(serial.fields) == list(parallel.fields)
    for name, field in serial.fields.items():
        assert field.tobytes() == parallel.fields[name].tobytes(), name
