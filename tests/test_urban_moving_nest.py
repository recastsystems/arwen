"""A following nest takes its city along (CPU)."""
from types import SimpleNamespace

import numpy as np

from gpuwm.ingest.moved_ground import MovedColumns, capture_columns


def test_a_nest_with_an_urban_canopy_moves(monkeypatch):
    """BREAKAGE PREVENTED.  `gpuwm go --follow` (and [relocation]) with
    sf_urban_physics 1, 2 or 3 loaded, downloaded, prepared and ran to the
    nest's first move, then stopped: "sf_urban_physics=1 on a moving domain:
    the relocation does not carry the urban state arrays".  The move has
    carried every per-column field of the driver since 3.0.20."""
    from gpuwm.core import physics

    shape = (3, 5)
    held = np.arange(15, dtype=np.float32).reshape(shape)
    names = {"tr_urb2d": held, "trl_urb3d": np.stack([held + 100 * k for k in range(4)]),
             "utype_urb2d": np.ones(shape, np.int32), "frc_urb2d": held / 15}
    old = SimpleNamespace(fields=names)
    columns = capture_columns(old, shape)
    assert set(columns) == {"tr_urb2d", "trl_urb3d"}, "the city map is the new ground's own"

    move = SimpleNamespace(window=lambda _shape: (
        (slice(None), slice(None)), (slice(0, -1), slice(1, None))))
    new = np.zeros(shape, bool)
    new[:, -1] = True
    driver = physics.PhysicsDriver.__new__(physics.PhysicsDriver)
    driver.fields = {name: np.full_like(value, -1) for name, value in names.items()}
    MovedColumns(columns, move, None, None, new).install(driver)
    for name in columns:
        got = driver.fields[name]
        assert np.array_equal(got[..., :-1], names[name][..., 1:]), name
        assert np.all(got[..., -1] == -1), "new ground keeps the rebuilt driver's start"

    driver.urban = SimpleNamespace(option=1)
    driver.pbl_raw_rates, driver.noah_mosaic = {}, None
    driver.radiation_active = False
    called = []
    monkeypatch.setattr(driver, "recouple_cumulus_tendencies",
                        lambda *args: called.append(True), raising=False)
    driver.recouple_after_relocation(SimpleNamespace(), SimpleNamespace())
    assert called == [True]
