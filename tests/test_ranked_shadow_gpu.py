"""cloud_shadow_3d on two thread ranks: the rank gate (tilestream.ranks_shadow_gate)."""
import pytest


def _card():
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("requires one CUDA card; two ranks share it")


def test_two_thread_ranks_shade_the_surface_as_one_card_does(tmp_path):
    _card()
    from tilestream.ranks_shadow_gate import run
    result = run(nsteps=12, devices=[0], directory=tmp_path)
    assert result["completed_steps"] == 12
    assert result["resident_fires"]["radiation"] >= 2
    assert result["state_differing"] == []
    assert result["restart_roundtrip"] and result["health_equal"]


def test_ranks_that_read_only_their_window_do_not(tmp_path):
    _card()
    from tilestream.ranks_shadow_gate import run
    result = run(nsteps=12, devices=[0], control="window_shadow", directory=tmp_path)
    assert result["state_differing"]
