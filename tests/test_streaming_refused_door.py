"""A refusal of [tiles] reaches the user of the command line as the loader wrote it."""

from __future__ import annotations

import textwrap

from gpuwm import cli


def _narrow_halo_config(tmp_path):
    """Tiles whose margin is narrower than what one step reads past the edge of a tile."""
    path = tmp_path / "narrow_halo.toml"
    path.write_text(textwrap.dedent("""\
        [experiment]
        name = "synth"
        start_time = 2024-05-03T12:00:00
        run_seconds = 3600.0
        restart_interval_s = 0.0

        [fetch]
        source = "gfs"
        cycle = "2024-05-03T12"
        hours = 6

        [shared]
        nz = 49
        ztop = 20000.0
        moist = true
        moist_cq = true
        mp_physics = 10
        ra_lw_physics = 4
        ra_sw_physics = 4
        sf_sfclay_physics = 91
        sf_surface_physics = 2
        bl_pbl_physics = 1
        cu_physics = 1
        nwp_diagnostics = 1

        [tiles]
        mode = "on"
        halo = 2
        tile_nx = 96
        tile_ny = 96

        [[domain]]
        grid_id = 1
        parent_id = 0
        i_parent_start = 1
        j_parent_start = 1
        parent_grid_ratio = 1
        parent_time_step_ratio = 1
        nx = 120
        ny = 120
        time_step = 20
        dx = 3000.0
        history_interval_s = 3600.0

        [[domain]]
        grid_id = 2
        parent_id = 1
        i_parent_start = 30
        j_parent_start = 30
        parent_grid_ratio = 3
        parent_time_step_ratio = 3
        nx = 90
        ny = 90
        history_interval_s = 3600.0
        """), encoding="utf-8")
    return path


def test_check_prints_the_streaming_refusal_and_exits_2(tmp_path, capsys):
    path = _narrow_halo_config(tmp_path)
    code = cli.main(["check", str(path)])
    err = capsys.readouterr().err
    assert code == 2, err
    # The core's own sentence: the key, the domain and what would go wrong.
    assert "[tiles] halo = 2 is too narrow for d01" in err and "would be wrong" in err
    # What to do instead survives at the boundary and is not buried under stack frames.
    assert "Leave halo out of the" in " ".join(err.split())
    # A refusal is one message, never a traceback.
    assert "Traceback (most recent call last)" not in err


def test_the_refusal_text_is_the_loaders_own(tmp_path, capsys):
    """The door relays the message; it does not restate it."""
    import pytest

    from gpuwm.core.streaming import StreamingRefused
    from gpuwm.domain_wizard import experiment_from_text

    path = _narrow_halo_config(tmp_path)

    with pytest.raises(StreamingRefused) as caught:
        experiment_from_text(path.read_text(encoding="utf-8"),
                             source=str(path))
    code = cli.main(["check", str(path)])
    err = capsys.readouterr().err
    assert code == 2
    # The first (user-facing) layer of the loader's sentence is what the
    # door prints -- gpuwm.explain.layered's boundary picks it, exactly
    # as the ValueError refusals are printed.
    from gpuwm.explain import split

    assert split(str(caught.value))[0] in err
