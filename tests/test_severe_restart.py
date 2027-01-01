"""Output-only severe diagnostics on the resident and tiled checkpoint paths."""
from dataclasses import replace

import numpy as np
import pytest

from gpuwm.core.severe_diagnostics import PERSISTENT, PRESSURE_SLOTS
from gpuwm.io import restart
from tilestream import checkpoint, physics_inventory, restart_stream
from test_restart import (
    _advance_nssl2_restart_fixture, _cfg, _fill_setup, _rewrite_restart_archive,
    _shim_driver_state,
)

_ROADS = ("resident", "streamed", "store")
_PLANES = {"scratch/" + name for name in PERSISTENT}
_SWITCH = "enable_severe_diagnostics"


def _domain(monkeypatch, cfg, seed):
    state, driver = _shim_driver_state(cfg, monkeypatch)
    _fill_setup(state)
    state.thp.fill(seed)
    state.thp.flat[0] = np.float32(-0.0)
    state.thp.flat[-1] = np.float32(1.e-42)
    if cfg.mp_physics == 18:
        _advance_nssl2_restart_fixture(state, driver, cfg, 3)
    else:
        state.elapsed_seconds = 3 * cfg.dt
    if cfg.enable_severe_diagnostics:
        for i, slot in enumerate(PERSISTENT):
            state.existing_scratch(slot).fill(seed + i + 1)
    return state


def _words(state):
    return {k: v.tobytes() for k, v in physics_inventory.carrier_manifest(state).items()}


def _forecast_words(state):
    return {key: words for key, words in _words(state).items() if key not in _PLANES}


def _write(road, path, state, cfg):
    if road == "resident":
        return restart.write_restart(path, state, cfg)
    store = physics_inventory.carrier_manifest(state)
    scalars = physics_inventory.carrier_scalars(state)
    if road == "store":
        return checkpoint.write_store_restart(
            path, store, scalars, checkpoint.DomainSetup.capture(state, cfg), cfg)
    return restart_stream.write_streamed_restart(
        path, store, cfg, scalars=scalars,
        setup=restart_stream.capture_domain_setup(state),
        template_state=state, check_pinned=False).path


def _read(road, path, state, cfg, *, allow_missing=False):
    if road == "resident":
        restart.restore_restart(path, state, cfg)
        return
    store = physics_inventory.carrier_manifest(state)
    if road == "store":
        scalars = checkpoint.read_store_restart(
            path, store, checkpoint.DomainSetup.capture(state, cfg), cfg)
    else:
        scalars = physics_inventory.carrier_scalars(state)
        staged = restart_stream.validate_streamed_restart(
            path, store, cfg, setup=restart_stream.capture_domain_setup(state),
            template_state=state, scalars=scalars, allow_missing=allow_missing)
        staged.apply()
    physics_inventory.set_carrier_scalars(state, scalars)


@pytest.mark.parametrize("writer,reader", [
    ("resident", "resident"), ("resident", "streamed"), ("streamed", "resident"),
    ("streamed", "streamed"), ("store", "store")])
@pytest.mark.parametrize("mp", [10, 18])
@pytest.mark.parametrize("old,new", [(False, False), (False, True), (True, False), (True, True)])
def test_severe_checkpoint_transitions(monkeypatch, tmp_path, capsys, writer, reader, mp, old, new):
    cfg = _cfg(moist=True, mp_physics=mp, enable_severe_diagnostics=old)
    live = replace(cfg, enable_severe_diagnostics=new)
    assert restart._configuration_fingerprint(cfg) == restart._configuration_fingerprint(live)
    source = _domain(monkeypatch, cfg, 3)
    path = _write(writer, tmp_path / "state.npz", source, cfg)
    header = restart.read_restart_header(path)
    if old:
        assert header["config"][_SWITCH] is True
    else:
        # Older checkpoints carry no severe flag or planes.
        assert _SWITCH not in header["config"]
    assert _PLANES.intersection(header["array_manifest"]) == (_PLANES if old else set())
    target = _domain(monkeypatch, live, 100)
    capsys.readouterr()
    _read(reader, path, target, live)
    lines = capsys.readouterr().out.splitlines()
    assert sum("severe diagnostics" in line for line in lines) == int(new and not old)
    assert target.elapsed_seconds == source.elapsed_seconds
    left, right = _words(source), _words(target)
    assert _forecast_words(source) == _forecast_words(target)
    assert _PLANES.intersection(right) == (_PLANES if new else set())
    if new:
        for key in _PLANES:
            assert right[key] == (left[key] if old else bytes(cfg.nx * cfg.ny * 4))
    if mp == 18:
        # Advance the same deterministic first-call-sensitive CPU fixture.
        for state, config in ((source, cfg), (target, live)):
            _advance_nssl2_restart_fixture(state, state.physics, config, 2)
        assert source.physics.microphysics_updates == target.physics.microphysics_updates
        assert _forecast_words(source) == _forecast_words(target)


@pytest.mark.parametrize("road", _ROADS)
@pytest.mark.parametrize("new", [False, True])
@pytest.mark.parametrize("mp,slot", [(10, "sv_ltg_ema"), (18, "sv_uh25_min"),
                                      (18, "sv_ltg_dvar")])
def test_missing_enabled_plane_refuses_before_mutation(
        monkeypatch, tmp_path, capsys, road, new, mp, slot):
    cfg = _cfg(moist=True, mp_physics=mp, enable_severe_diagnostics=True)
    path = _write("resident", tmp_path / "state.npz", _domain(monkeypatch, cfg, 4), cfg)
    # Rebuild the archive's own manifest. Only the config can prove the omission.
    bad = _rewrite_restart_archive(
        path, tmp_path / "bad.npz", lambda words, header: words.pop("scratch/" + slot))
    live = replace(cfg, enable_severe_diagnostics=new)
    target = _domain(monkeypatch, live, 10)
    target.elapsed_seconds = 0
    before = _words(target)
    capsys.readouterr()
    with pytest.raises((restart.RestartMismatchError, restart_stream.RestartRefused),
                       match=slot):
        _read(road, bad, target, live, allow_missing=True)
    assert target.elapsed_seconds == 0
    assert _words(target) == before
    assert "start at this restart" not in capsys.readouterr().out


@pytest.mark.parametrize("road", _ROADS)
def test_incomplete_enabled_state_cannot_be_written(monkeypatch, tmp_path, road):
    cfg = _cfg(moist=True, mp_physics=18, enable_severe_diagnostics=True)
    state = _domain(monkeypatch, cfg, 5)
    state._scratch.pop("sv_max_gust10")
    path = tmp_path / "missing.npz"
    with pytest.raises((restart.RestartManifestError, restart_stream.RestartRefused),
                       match="sv_max_gust10"):
        _write(road, path, state, cfg)
    assert not path.exists()


@pytest.mark.parametrize("road", _ROADS)
@pytest.mark.parametrize("defect", ["shape", "dtype", "marker"])
def test_disabled_destination_still_validates_the_source(
        monkeypatch, tmp_path, road, defect):
    cfg = _cfg(moist=True, mp_physics=18, enable_severe_diagnostics=True)
    path = _write("resident", tmp_path / "state.npz", _domain(monkeypatch, cfg, 3), cfg)
    key = "scratch/sv_ltg_ema"

    def change(words, header):
        if defect == "marker":
            header["config"][_SWITCH] = "true"
        elif defect == "shape":
            words[key] = words[key][:-1]
        else:
            words[key] = words[key].astype(np.float64)

    bad = _rewrite_restart_archive(path, tmp_path / "bad.npz", change)
    live = replace(cfg, enable_severe_diagnostics=False)
    target = _domain(monkeypatch, live, 11)
    before = _words(target)
    with pytest.raises((restart.RestartMismatchError, restart_stream.RestartRefused),
                       match=_SWITCH if defect == "marker" else key):
        _read(road, bad, target, live)
    assert _words(target) == before


@pytest.mark.parametrize("road", _ROADS)
def test_explicit_off_starts_new_severe_window_after_validation(
        monkeypatch, tmp_path, capsys, road):
    cfg = _cfg(moist=True, mp_physics=18, enable_severe_diagnostics=False)
    path = _write("resident", tmp_path / "state.npz", _domain(monkeypatch, cfg, 3), cfg)
    explicit = _rewrite_restart_archive(
        path, tmp_path / "off.npz", lambda _, h: h["config"].update({_SWITCH: False}))
    live = replace(cfg, enable_severe_diagnostics=True)
    target = _domain(monkeypatch, live, 67)
    before = _words(target)
    capsys.readouterr()
    store = physics_inventory.carrier_manifest(target)
    if road == "resident":
        restart._validate_restart(explicit, target, live)
    elif road == "streamed":
        restart_stream.validate_streamed_restart(
            explicit, store, live, setup=restart_stream.capture_domain_setup(target),
            template_state=target, scalars=physics_inventory.carrier_scalars(target))
    else:
        checkpoint.read_store_restart(
            explicit, store, checkpoint.DomainSetup.capture(target, live), live, fill=False)
    assert _words(target) == before
    assert "start at this restart" not in capsys.readouterr().out
    _read(road, explicit, target, live)
    assert capsys.readouterr().out.count("start at this restart") == 1
    assert all(not target.existing_scratch(slot).any() for slot in PERSISTENT)


@pytest.mark.parametrize("road", _ROADS)
@pytest.mark.parametrize("mp", [10, 18])
@pytest.mark.parametrize("new", [False, True])
def test_a_checkpoint_from_before_the_pressure_extremes_is_carried_on(monkeypatch, tmp_path, capsys, road, mp, new):
    """THE BREAKAGE THIS PREVENTS: a run stopped under the release before could not be carried on with the set on."""
    cfg = _cfg(moist=True, mp_physics=mp, enable_severe_diagnostics=True)
    source = _domain(monkeypatch, cfg, 3)
    pressure = {"scratch/" + slot for slot in PRESSURE_SLOTS}

    def earlier(words, header, gone=pressure):
        for key in gone:
            words.pop(key)

    path = _write("resident", tmp_path / "state.npz", source, cfg)
    old = _rewrite_restart_archive(path, tmp_path / "old.npz", earlier)
    live = replace(cfg, enable_severe_diagnostics=new)
    target = _domain(monkeypatch, live, 100)
    capsys.readouterr()
    _read(road, old, target, live)
    assert capsys.readouterr().out.count("They start at this restart") == int(new)
    left, right = _words(source), _words(target)
    assert _forecast_words(source) == _forecast_words(target)
    for key in _PLANES if new else ():
        assert right[key] == (bytes(cfg.nx * cfg.ny * 4) if key in pressure else left[key]), key
    # One of the two alone is a damaged file.
    half = _rewrite_restart_archive(path, tmp_path / "half.npz", lambda w, h: earlier(w, h, ["scratch/" + PRESSURE_SLOTS[1]]))
    with pytest.raises((restart.RestartMismatchError, restart_stream.RestartRefused), match=PRESSURE_SLOTS[1]):
        _read(road, half, _domain(monkeypatch, live, 7), live)
