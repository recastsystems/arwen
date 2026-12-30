"""The dense scalar launch changes only the order of entire face tiles."""
import pytest

from gpuwm.core import scalar_pack as pack, regional_speed


@pytest.mark.parametrize("nx,ny,nz", [
    (9, 8, 4), (31, 70, 49), (32, 71, 64), (90, 80, 49), (61, 139, 80),
    (97, 142, 49), (405, 405, 64), (699, 630, 49), (700, 630, 49),
    (33, 76, 6554), (63, 7 * 65536 * 10, 49)])
def test_whole_tiles_exactly_once(nx, ny, nz):
    gx, gy = (nx + 30) // 31, (ny + 6) // 7
    grid = pack._dense_grid((gx, gy, nz))
    if gy <= 10 or 10 * nz > 65535 or (gy + 9) // 10 > 65535:
        assert grid is None
        return
    assert grid[0] == gx
    landed = [(block_z * 10 + block_y % 10, block_y // 10)
              for block_z in range(grid[2]) for block_y in range(grid[1])
              if (block_z * 10 + block_y % 10) * 7 < ny]
    assert sorted(landed) == [(y, k) for y in range(gy) for k in range(nz)]


@pytest.mark.parametrize("middle", [False, True])
def test_only_the_index_changes(middle):
    source = pack._face_tiles(pack._ordered_fluxes(pack.unit_source()), 3)
    if middle:
        source = pack._middle_stage(source)
    moved = pack._dense_stage_source(source)
    origin = "j = blockIdx.y * 7 + ty, k = blockIdx.z;"
    remap = ("j = (blockIdx.z * 10 + blockIdx.y % 10) * 7 + ty,\n"
             "        k = blockIdx.y / 10;\n    if (j - ty >= ny) return;")
    assert moved.count(remap) == 1
    assert moved.replace(remap, origin) == source
    with pytest.raises(ValueError):
        pack._dense_stage_source(moved)


def test_proof_modes_and_opt_out(monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.delenv("GPUWM_DENSE_SCALAR_BANDS", raising=False)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.setattr(regional_speed, "strict_requested", lambda *_: False)
    assert pack._dense_enabled()
    for switch in ("GPUWM_FAST_DEFAULTS", "GPUWM_DENSE_SCALAR_BANDS"):
        with monkeypatch.context() as m:
            m.setenv(switch, "0")
            assert not pack._dense_enabled()
    for gate, value in (("_mode_now", "strict"), ("wrf_exact_requested", True),
                        ("_adjoint_attached", True)):
        with monkeypatch.context() as m:
            m.setattr(regional_speed, gate, lambda: value)
            assert not pack._dense_enabled()
