"""Moving-analysis field and boundary bytes recorded with public gpuwm 3.1.2."""
from datetime import datetime, timedelta
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import offline_child as child
from gpuwm import offline_child_geography as geography
from test_offline_child_vertical import _cfg, _deep_history, _ladder, _physics_binding


def _snapshot(tmp_path, levels, position):
    paths = []
    for frame in range(2):
        path = tmp_path / f"parent-{frame}"
        _deep_history(path, datetime(2001, 1, 1) + timedelta(minutes=5*(frame+position)),
                      nz=49, stretch=1.75, nx=35, ny=33)
        paths.append(path)
    binding = _physics_binding(tmp_path)
    contract = child.validate_parent_history(paths, max_boundary_interval_seconds=300,
                                              physics_binding=binding)
    place = child.OfflineChildPlacement(35, 33, 42, 36, 3, 6+position, 6+position)
    eta = _ladder(levels, 1.75)
    cfg = _cfg(levels, nx=42, ny=36, eta_levels=eta, spec_zone=1,
               relax_zone=4, spec_bdy_width=5, hypsometric_opt=2)
    terrain = np.arange(36*42, dtype=np.float64).reshape(36, 42) / 4 + 100 + position
    ground = SimpleNamespace(terrain=terrain, receipt={}, keeps_parent_pressure=(
        geography.default_child_pressure(moving=True) == "parent"))
    options = dict(child_cfg=cfg, child_eta_levels=eta, geography=ground,
                   target_mp_physics=8, backend="cpu")
    state = child.interpolate_parent_initial_state(
        paths[0], place, physics_binding=binding, **options)
    tables = child.build_offline_lateral_boundaries(contract, place, initial_state=state, **options)
    entries = {}
    for label, inventory in (("state", state.fields), ("species", state.microphysics)):
        for name, value in inventory.items():
            entries[label, name] = value
    for key, sides in tables.boundaries.intervals[0].fields.items():
        for side in ("west", "east", "south", "north"):
            for part in ("value", "tendency"):
                entries[key, side, part] = getattr(getattr(sides, side), part)
    return entries


def _fingerprint(entries):
    digest = hashlib.sha256()
    for key, value in sorted(entries.items()):
        digest.update(repr((key, value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


@pytest.mark.parametrize("levels,position,expected", [
    (49, 0, "3f915ed178b8d4e14bee439093092aac22278356e21aa3bdb7f50a46532a3d1c"),
    (49, 1, "1a11dc64e340ee68d6b6ed1cafb6b9591f30505e7447ada7b0b57d1acc028dcf"),
    (64, 0, "f29c8ad61117d25f477a5cddeed7efd8b024bc3c61022f41ee507d2f8c64b323"),
    (64, 1, "6f045a57d7308540bea50d575d04a123a24cdaf117ed908a036dd569503531c7"),
])
def test_default_initial_and_shifted_analyses(tmp_path, levels, position, expected):
    assert _fingerprint(_snapshot(tmp_path, levels, position)) == expected
