"""A checkpoint of an earlier release, or of a shorter forecast, goes on.

Breakage it prevents: the identity a checkpoint carries digests the program's
own files and the preparation as a whole, so every saved forecast ended at an
upgrade ("runtime_source_identity differ(s) from the checkpoint"), and a
finished forecast prepared for more hours was refused as another model setup.
"""
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.command_output import AdvisoryLines
from gpuwm import checkpoint_identity
from gpuwm.io import restart, restart_continuation
from test_restart import _cfg, _fill_setup, _rewrite_restart_archive, _shim_state
from test_restart_preserved_forcing import _live, _specified, _streamed


@pytest.fixture
def fast(monkeypatch):
    import gpuwm.numerics
    monkeypatch.setattr(gpuwm.numerics, "is_strict", lambda: False)


def _with_length(cfg, seconds):
    return dataclasses.replace(cfg, run_seconds=float(seconds))


def _another_release(path, tmp_path, version="3.0.19"):
    return _rewrite_restart_archive(
        path, tmp_path / "older.npz",
        lambda payload, header: header["producer"].update(version=version))


def test_a_scheme_that_moved_between_releases_is_named_and_the_forecast_goes_on(
        tmp_path, monkeypatch, fast):
    cfg = _cfg(moist=True, mp_physics=6)
    original = _shim_state(cfg, monkeypatch)
    _fill_setup(original)
    original.thp.fill(3.)
    with monkeypatch.context() as old:
        old.setitem(checkpoint_identity.MICROPHYSICS_ALGORITHM_IDENTITIES, 6, "wsm6-as-it-was")
        path = restart.write_restart(tmp_path / "state.npz", original, cfg)
    live = _shim_state(cfg, monkeypatch)
    _fill_setup(live)
    # The same release with other arithmetic is another build of it: refused.
    with pytest.raises(restart.RestartMismatchError, match="scheme implementations"):
        restart.restore_restart(path, live, cfg)
    info = restart.restore_restart(_another_release(path, tmp_path), live, cfg)
    np.testing.assert_array_equal(live.thp, original.thp)
    lines = restart_continuation.said(
        {1: info.header}, SimpleNamespace(root=SimpleNamespace(cfg=SimpleNamespace(run=cfg))))
    assert "started with gpuwm 3.0.19 and goes on with" in lines[0]
    assert "mp_physics=6" in lines[1] and "wsm6-as-it-was" in lines[1]


def test_strict_numerics_goes_on_only_under_the_build_that_wrote_it(tmp_path, monkeypatch):
    import gpuwm.numerics
    monkeypatch.setattr(gpuwm.numerics, "is_strict", lambda: True)
    cfg = _cfg(moist=True, mp_physics=6)
    original = _shim_state(cfg, monkeypatch)
    _fill_setup(original)
    with monkeypatch.context() as old:
        old.setitem(checkpoint_identity.MICROPHYSICS_ALGORITHM_IDENTITIES, 6, "wsm6-as-it-was")
        path = restart.write_restart(tmp_path / "state.npz", original, cfg)
    live = _shim_state(cfg, monkeypatch)
    _fill_setup(live)
    with pytest.raises(restart.RestartMismatchError, match="scheme implementations"):
        restart.restore_restart(_another_release(path, tmp_path), live, cfg)


def test_a_changed_setting_is_still_refused_by_name_from_another_release(tmp_path, monkeypatch, fast):
    cfg = _cfg(moist=True, mp_physics=6)
    original = _shim_state(cfg, monkeypatch)
    _fill_setup(original)
    path = _another_release(restart.write_restart(tmp_path / "state.npz", original, cfg), tmp_path)
    changed = dataclasses.replace(cfg, epssm=0.3)
    live = _shim_state(changed, monkeypatch)
    _fill_setup(live)
    with pytest.raises(restart.RestartMismatchError, match="epssm"):
        restart.restore_restart(path, live, changed)


@pytest.mark.parametrize("ready", [None, 3])
def test_a_finished_forecast_goes_on_over_a_longer_preparation(tmp_path, monkeypatch, ready):
    cfg = _specified()
    original = _live(cfg, monkeypatch, count=2)
    end = float(original.lateral_boundaries.intervals[-1].end_seconds)
    original.elapsed_seconds = end
    original.thp.fill(17.)
    path = restart.write_restart(tmp_path / "state.npz", original, _with_length(cfg, end))
    live = _live(cfg, monkeypatch, count=4)
    if ready is not None:  # the longer preparation is still being written
        _streamed(live, ready=ready, head="b" * 64)
    longer = _with_length(cfg, 2 * end)
    info = restart.restore_restart(path, live, longer)
    assert info.elapsed_seconds == end
    np.testing.assert_array_equal(live.thp, original.thp)


def test_a_checkpoint_from_before_the_seal_goes_on_over_a_longer_preparation(tmp_path, monkeypatch):
    cfg = _specified()
    original = _streamed(_live(cfg, monkeypatch, count=3), ready=2)
    end = float(original.lateral_boundaries.intervals._intervals[-1].end_seconds)
    original.elapsed_seconds = 60.
    path = restart.write_restart(tmp_path / "state.npz", original, _with_length(cfg, end))
    live = _streamed(_live(cfg, monkeypatch, count=4), ready=2, head="b" * 64)
    # Another preparation of the same length is another run.
    with pytest.raises(restart.RestartMismatchError, match="prepared head"):
        restart.restore_restart(path, live, _with_length(cfg, end))
    assert restart.restore_restart(path, live, _with_length(cfg, 2 * end)).elapsed_seconds == 60.


@pytest.mark.parametrize("other", ["forcing", "base"])
def test_a_longer_preparation_of_other_data_is_refused_before_any_write(tmp_path, monkeypatch, other):
    cfg = _specified()
    original = _live(cfg, monkeypatch, count=2)
    end = float(original.lateral_boundaries.intervals[-1].end_seconds)
    original.elapsed_seconds = end
    path = restart.write_restart(tmp_path / "state.npz", original, _with_length(cfg, end))
    live = _live(cfg, monkeypatch, count=4, seed=12 if other == "forcing" else 11)
    if other == "base":
        live.thb += 1
    before = live.thp.copy()
    with pytest.raises(restart.RestartMismatchError, match="different model setup"):
        restart.restore_restart(path, live, _with_length(cfg, 2 * end))
    np.testing.assert_array_equal(live.thp, before)


@pytest.mark.parametrize("length", [1, .5])
@pytest.mark.parametrize("beside_the_steps", [False, True])
def test_a_run_given_fewer_boundary_files_goes_on(tmp_path, monkeypatch, beside_the_steps, length):
    """Seven met_em files, five of them past the end of the run: without those five the restart was refused."""
    cfg = _specified()
    original = _live(cfg, monkeypatch, count=4)
    original.elapsed_seconds = 60.
    original.thp.fill(17.)
    end = float(original.lateral_boundaries.intervals[1].end_seconds)
    ran = _with_length(cfg, end)
    path = tmp_path / "state.npz"
    if beside_the_steps:
        from gpuwm.io.checkpoint_staging import StagedSnapshot
        restart.prepare_restart(path, original, ran, staging=StagedSnapshot())()
    else:
        restart.write_restart(path, original, ran)
    live = _live(cfg, monkeypatch, count=2)
    info = restart.restore_restart(path, live, _with_length(cfg, length * end))
    assert info.elapsed_seconds == 60. and info.header[restart_continuation.FEWER_INTERVALS_KEY]
    np.testing.assert_array_equal(live.thp, original.thp)


@pytest.mark.parametrize("other", ["forcing", "base", "clock", "file"])
def test_fewer_boundary_files_of_another_run_are_refused_before_any_write(tmp_path, monkeypatch, other):
    cfg = _specified()
    original = _live(cfg, monkeypatch, count=4)
    original.elapsed_seconds = (float(original.lateral_boundaries.intervals[2].end_seconds)
                                if other == "clock" else 60.)
    path = restart.write_restart(tmp_path / "state.npz", original, cfg)
    if other == "file":  # written before each interval had its own digest
        path = _rewrite_restart_archive(path, tmp_path / "older.npz", lambda payload, header: header.pop(
            restart_continuation.INTERVALS_KEY))
    live = _live(cfg, monkeypatch, count=2, seed=12 if other == "forcing" else 11)
    if other == "base":
        live.thb += 1
    before = live.thp.copy()
    with pytest.raises(restart.RestartMismatchError, match="different model setup"):
        restart.restore_restart(path, live, cfg)
    np.testing.assert_array_equal(live.thp, before)


def _older_preparation(cfg, monkeypatch, tmp_path, *, streamed=False):
    """A 3.0.19 checkpoint, and the forcing the next release prepares for it."""
    original = _live(cfg, monkeypatch, count=3)
    original.alt[...] = original.alb[:, None, None] + original.al
    if streamed:
        original = _streamed(original, ready=2)
    original.elapsed_seconds = 60.
    original.thp.fill(17.)
    path = _another_release(restart.write_restart(tmp_path / "state.npz", original, cfg), tmp_path)
    live = _live(cfg, monkeypatch, count=3)
    def rounded(side):
        return dataclasses.replace(side, value=side.value * (1 + 2e-6))

    def again(field):
        return dataclasses.replace(field, **{
            side.name: rounded(getattr(field, side.name)) for side in dataclasses.fields(field)})

    live.lateral_boundaries = dataclasses.replace(live.lateral_boundaries, intervals=tuple(
        dataclasses.replace(interval, fields={
            name: again(field) for name, field in interval.fields.items()})
        for interval in live.lateral_boundaries.intervals))
    return path, live, original


@pytest.mark.parametrize("streamed", [False, True])
def test_a_forecast_of_another_release_goes_on_over_boundaries_prepared_again(
        tmp_path, monkeypatch, fast, streamed):
    cfg = _specified()
    path, live, original = _older_preparation(cfg, monkeypatch, tmp_path, streamed=streamed)
    info = restart.restore_restart(path, live, cfg)
    np.testing.assert_array_equal(live.thp, original.thp)
    assert "boundary data was prepared again by this release" in restart_continuation.said(
        {1: info.header}, SimpleNamespace(root=SimpleNamespace(cfg=SimpleNamespace(run=cfg))))[0]


def test_another_release_does_not_go_on_over_another_terrain(tmp_path, monkeypatch, fast):
    cfg = _specified()
    path, live, _ = _older_preparation(cfg, monkeypatch, tmp_path)
    live.alb *= 1 + 5e-6  # what about half a metre more terrain does near the ground
    before = live.thp.copy()
    with pytest.raises(restart.RestartMismatchError, match="different model setup"):
        restart.restore_restart(path, live, cfg)
    np.testing.assert_array_equal(live.thp, before)


def _model(cfg, **components):
    return SimpleNamespace(root=SimpleNamespace(cfg=SimpleNamespace(run=cfg)),
                           _experiment_fingerprint_components=components)


def _header(cfg, version, **components):
    return {"producer": {"version": version}, "config": {"run_seconds": cfg.run_seconds},
            "experiment_fingerprint_components": components}


def test_which_identity_components_may_differ(fast):
    six, twelve = (_with_length(_specified(), hours * 3600) for hours in (6, 12))
    this = restart_continuation._this_version()
    accepts = restart_continuation.accepts
    # Another build of the program over the same preparation.
    same = dict(source="hrrr", prepared_content_sha256="a")
    assert accepts(_header(six, this, runtime_source_identity="1", **same),
                   _model(six, runtime_source_identity="2", **same))
    # Another preparation of the same length, same release: another run.
    assert not accepts(_header(six, this, source="hrrr", prepared_content_sha256="a"),
                       _model(six, source="hrrr", prepared_content_sha256="b"))
    # A longer preparation, and the plan and inputs that come with it.
    files = [{"role": "forcing", "path": "f06", "sha256": "6"}]
    more = [*files, {"role": "forcing", "path": "f12", "sha256": "12"}]
    short = dict(prepared_content_sha256="a", input_catalog={"files": files})
    long_ = dict(prepared_content_sha256="b", input_catalog={"files": more})
    assert accepts(_header(six, this, **short), _model(twelve, **long_))
    assert not accepts(_header(six, this, **short), _model(
        twelve, prepared_content_sha256="b",
        input_catalog={"files": [{**files[0], "sha256": "other"}, more[1]]}))
    # An earlier end, and the same length with fewer boundary files; the files that stay are the same ones.
    assert accepts(_header(twelve, this, **long_), _model(six, **short))
    assert accepts({**_header(six, this, **long_), restart_continuation.FEWER_INTERVALS_KEY: True},
                   _model(six, **short))
    assert not accepts(_header(six, this, **long_), _model(six, **short))
    assert not accepts(_header(twelve, this, **long_), _model(
        six, prepared_content_sha256="a", input_catalog={"files": [{**files[0], "sha256": "other"}]}))
    # What the forecast is stays bound whatever the release or the length.
    assert not accepts(_header(six, "3.0.19", source="hrrr"), _model(twelve, source="gfs"))
    assert not accepts(_header(six, "3.0.19", terrain_autosmooth={"passes": 1}), _model(six))


def test_the_restore_says_what_differs(fast, capsys):
    six, twelve = (_with_length(_specified(), hours * 3600) for hours in (6, 12))
    model = _model(twelve)
    restart_continuation.announce({1: _header(six, "3.0.19")}, model)
    printed = capsys.readouterr().err
    assert "started with gpuwm 3.0.19" in printed and "ran to 6 h and goes on to 12 h" in printed
    # ``gpuwm go`` hands a run's notes on to the terminal and nothing else: a run went on with moved defaults unseen.
    shown = AdvisoryLines()
    assert [shown.shown(line) for line in printed.splitlines()] == printed.splitlines()
    assert model._restart_differs
    assert restart_continuation.announce({1: _header(six, restart_continuation._this_version())},
                                         _model(six)) == []
    assert restart_continuation.announce({1: _header(twelve, restart_continuation._this_version())}, _model(six)) == [
        "The forecast was to run to 12 h and now ends at 6 h."]


def _written(tmp_path, monkeypatch, cfg, version="3.1.2"):
    original = _shim_state(cfg, monkeypatch)
    _fill_setup(original)
    original.thp.fill(3.)
    path = restart.write_restart(tmp_path / "state.npz", original, cfg)

    def older(payload, header):
        header["producer"].update(version=version)
        header.pop(restart_continuation.DEFAULTS_KEY, None)   # 3.1.2 wrote no such entry
    return original, _rewrite_restart_archive(path, tmp_path / "older.npz", older)


def _new_default(monkeypatch, key, value):
    """This release's default of ``key`` is ``value`` from here on."""
    ordinary = restart._run_config_default
    monkeypatch.setattr(restart, "_run_config_default",
                        lambda name: value if name == key else ordinary(name))


def _lines(info, cfg):
    return restart_continuation.said(
        {1: info.header}, SimpleNamespace(root=SimpleNamespace(cfg=SimpleNamespace(run=cfg))))


@pytest.mark.parametrize("scheme, key", [(dict(mp_physics=56), "ntu_version"),
                                         (dict(mp_physics=27), "udm_version"),
                                         (dict(mp_physics=26), "wdm7_version"),
                                         (dict(mp_physics=6, bl_pbl_physics=11), "shinhong_version"),
                                         (dict(mp_physics=6, grav_settling=2), "fogdes_version"),
                                         (dict(mp_physics=6, km_opt=5), "km5_version"),
                                         (dict(mp_physics=6, km_opt=4, diff_opt=1), "diff_opt1_version"),
                                         (dict(mp_physics=6, nested=True), "mu_relax_version")])
def test_a_default_that_moved_since_goes_on_and_is_said(tmp_path, monkeypatch, fast, scheme, key):
    """The defaults of 3.1.2 that WRF 4.8.1's fixes replaced (29 Dec 2026)."""
    now = _cfg(moist=True, **scheme)
    assert getattr(now, key) == "wrf_481"
    before = dataclasses.replace(now, **{key: "wrf_480"})
    _new_default(monkeypatch, key, "wrf_480")
    original, path = _written(tmp_path, monkeypatch, before)
    live = _shim_state(now, monkeypatch)
    _fill_setup(live)
    # The user asked for it: another model, refused by name.
    with pytest.raises(restart.RestartMismatchError, match=key) as refused:
        restart.restore_restart(path, live, now)
    assert "started with gpuwm 3.1.2" in str(refused.value) and "back to the value" in str(refused.value)
    # The user writes this release's default into the configuration: it goes on, and the line names the scheme and the
    # way to keep the old one.  (What nobody wrote stays: tests/test_a_run_keeps_its_settings.py.)
    _new_default(monkeypatch, key, "wrf_481")
    info = restart.restore_restart(path, live, now)
    np.testing.assert_array_equal(live.thp, original.thp)
    text = "\n".join(_lines(info, now))
    option, number = list(scheme.items())[-1]
    # The edge rows' pull belongs to no scheme: the line gives its name alone.
    scheme_said = "" if key == "mu_relax_version" else f" ({option} = {number})"
    assert f"{key} 'wrf_480' -> 'wrf_481'{scheme_said}" in text
    assert f"set {key} = 'wrf_480'" in text
    assert "goes on with the settings it began with (3.1.2), but for what is named below" in text


@pytest.mark.parametrize("before, extra, words", [
    (0, {}, "WRF mixes the aerosol, cloud and ice numbers in the boundary layer where mp_physics = 28 takes its aerosol from "
            "the input: scalar_pblmix runs as 1 (the checkpoint ran 0)."),
    (1, dict(bl_pbl_physics=5, bl_mynn_mixscalars=1), "MYNN mixes the numbers itself there (bl_mynn_mixscalars = 1), and WRF "
     "turns the other mixing off: scalar_pblmix runs as 0 (the checkpoint ran 1).")])
def test_what_wrf_settles_is_no_default_that_moved(fast, before, extra, words):
    """Breakage (30 Dec 2026): the page said "Defaults that changed since then: scalar_pblmix 0 -> 1", and it is none."""
    run = _cfg(**{**dict(moist=True, mp_physics=28, aer_init_opt=1, wif_input_opt=1, bl_pbl_physics=1, specified=True), **extra})
    header, live = {"config": {}, "producer": {"version": "3.1.2"}}, dataclasses.asdict(run)
    assert restart_continuation.settled_as_wrf(header, "scalar_pblmix", before, 1 - before, object(), live)
    lines = restart_continuation.said({1: header, 2: dict(header)}, SimpleNamespace(root=SimpleNamespace(cfg=SimpleNamespace(run=run))))
    assert lines.count(words) == 1 and not any("Defaults that changed" in line for line in lines), lines


def test_a_version_the_user_names_is_kept(tmp_path, monkeypatch, fast):
    cfg = _cfg(moist=True, mp_physics=26, wdm7_version="wrf_480")
    _, path = _written(tmp_path, monkeypatch, cfg)
    _new_default(monkeypatch, "wdm7_version", "wrf_481")
    live = _shim_state(cfg, monkeypatch)
    _fill_setup(live)
    info = restart.restore_restart(path, live, cfg)
    assert not info.header.get(restart_continuation.MOVED_DEFAULTS_KEY)


def test_an_older_version_the_user_had_named_does_not_become_the_default(tmp_path, monkeypatch, fast):
    """ysu_version = wrf_461 is not written into a header; its absence is not the default of 3.1.2."""
    named = _cfg(moist=True, mp_physics=6, bl_pbl_physics=1, ysu_version="wrf_461")
    _, path = _written(tmp_path, monkeypatch, named)
    now = dataclasses.replace(named, ysu_version="wrf_480")
    live = _shim_state(now, monkeypatch)
    _fill_setup(live)
    with pytest.raises(restart.RestartMismatchError):
        restart.restore_restart(path, live, now)


def test_a_changed_scheme_is_refused_by_name_and_says_what_to_do(tmp_path, monkeypatch, fast):
    cfg = _cfg(moist=True, mp_physics=6)
    _, path = _written(tmp_path, monkeypatch, cfg)
    now = dataclasses.replace(cfg, mp_physics=8)
    live = _shim_state(cfg, monkeypatch)
    _fill_setup(live)
    with pytest.raises(restart.RestartMismatchError, match="mp_physics: restart=6 run=8") as refused:
        restart.restore_restart(path, live, now)
    assert "start it again" in str(refused.value)


def test_an_array_the_older_file_lacks_is_named_and_one_no_longer_used_is_left_out(
        tmp_path, monkeypatch, fast):
    cfg = _cfg(moist=True, mp_physics=6)
    original, path = _written(tmp_path, monkeypatch, cfg)

    def without(payload, header):
        del payload["state/qg"], header["array_manifest"]["state/qg"]
    short = _rewrite_restart_archive(path, tmp_path / "short.npz", without)
    live = _shim_state(cfg, monkeypatch)
    _fill_setup(live)
    before = live.thp.copy()
    with pytest.raises(restart.RestartMismatchError) as refused:
        restart.restore_restart(short, live, cfg)
    text = str(refused.value)
    assert "needs qg for this run" in text
    assert "Finish it with gpuwm 3.1.2, or start it again" in text
    np.testing.assert_array_equal(live.thp, before)
    # The other way round: this release computes without it.
    live = _shim_state(cfg, monkeypatch)
    _fill_setup(live)
    live.qg = None
    info = restart.restore_restart(path, live, cfg)
    assert any("without qg" in line for line in _lines(info, cfg))


@pytest.mark.parametrize("strict", [False, True])
def test_how_many_columns_radiation_takes_at_once_does_not_bind(monkeypatch, strict):
    """Under strict numerics a run in tiles was refused the checkpoint of the same run computed whole."""
    import gpuwm.numerics
    monkeypatch.setattr(gpuwm.numerics, "is_strict", lambda: strict)

    def setup(chunk, workspace, gas=1.0):
        return {"radiation": {"scheme_id": 4, "column_chunk": chunk, "trace_vmr": {"co2": gas},
                              "callable": {"adapters": [{"chunk_workspace": workspace}]}}}
    bare = restart_continuation.without_radiation_layout
    assert bare(setup(3125, {"present": True})) == bare(setup(50000, {"present": False}))
    assert bare(setup(3125, None)) != bare(setup(3125, None, gas=2.0))


def _cut(count, tile, *, cards=(), road="tiles", detail=None):
    from gpuwm.core.streaming import StreamingDecision

    return SimpleNamespace(decision=StreamingDecision(
        stream=True, reason="", tile_ny=tile[0], tile_nx=tile[1], ntiles=count, cards=cards, road=road,
        detail=detail or {}))


def _slabs(*ids, **more):
    return _cut(len(ids), (60, 132), road="ranks", detail={"devices": {"ids": list(ids), **more}})


@pytest.mark.parametrize("domain, words", [
    (SimpleNamespace(), "whole"),
    (SimpleNamespace(decision=None), "whole"),
    (_cut(4, (60, 66)), "in 4 tiles of 66x60 cells"),
    (_cut(4, (60, 66), cards=(0, 1)), "in 4 tiles of 66x60 cells on 2 cards"),
    (_slabs(0, 0), "in 2 slabs on one card"),
    (_slabs(0, 1), "in 2 slabs on 2 cards"),
    (_slabs(0, 0, hosts="a:0,b:0"), "in 2 slabs on 2 cards")])
def test_a_checkpoint_records_the_layout_it_was_written_in(tmp_path, monkeypatch, domain, words):
    cfg = _cfg()
    state = _shim_state(cfg, monkeypatch)
    _fill_setup(state)
    state._streamed_domain = domain
    path = restart.write_restart(tmp_path / "state.npz", state, cfg)
    note = restart.read_restart_header(path)["written_mode"]
    assert note["shape"] == [cfg.ny, cfg.nx] and restart_continuation.layout_words(note) == words
    assert note["mode"] == ("resident" if words == "whole" else "streamed")


@pytest.mark.parametrize("before, now, said", [
    (SimpleNamespace(), _cut(4, (60, 66)), "d01 was computed whole, now in 4 tiles of 66x60 cells"),
    (_cut(4, (60, 66)), SimpleNamespace(), "d01 was computed in 4 tiles of 66x60 cells, now whole"),
    (_cut(4, (60, 66)), _cut(6, (60, 44)), ", now in 6 tiles of 44x60 cells"),
    (_slabs(0, 0), _slabs(0, 1), "d01 was computed in 2 slabs on one card, now in 2 slabs on 2 cards"),
    (_slabs(0, 1), _slabs(0, 1), None), (SimpleNamespace(), SimpleNamespace(), None)])
def test_a_run_that_goes_on_in_another_layout_says_so_in_one_line(capsys, before, now, said):
    cfg = _cfg()
    header = {**_header(cfg, restart_continuation._this_version()),
              "written_mode": restart.written_mode_note(cfg=cfg, **restart.layout_of(before))}
    model = _model(cfg)
    lines = restart_continuation.announce({1: header}, model, {1: now, 2: None})
    printed = capsys.readouterr().err
    assert (lines == [] and printed == "" if said is None
            else len(lines) == 1 and said in lines[0] and printed == f"note: {lines[0]}\n")
    assert getattr(model, "_restart_differs", ()) == tuple(lines)


def test_a_file_that_does_not_say_its_layout_gets_no_line():
    cfg = _cfg()
    for note in (None, {"mode": "streamed", "shape": [4, 4], "store": "host"}):
        header = {**_header(cfg, "3.1.3"), **({} if note is None else {"written_mode": note})}
        assert restart_continuation.other_layout({1: header}, {1: SimpleNamespace()}) is None
    asleep = {"written_mode": {"mode": "resident"}, "domain_lifecycle": "NOT_STARTED"}
    assert restart_continuation.other_layout({1: asleep}, {1: _cut(4, (60, 66))}) is None


def test_the_header_names_a_default_that_is_not_the_one_of_3_1_2(tmp_path, monkeypatch, fast):
    def header(cfg):
        original = _shim_state(cfg, monkeypatch)
        _fill_setup(original)
        written = restart.read_restart_header(restart.write_restart(tmp_path / "state.npz", original, cfg))
        named = dict(written.get(restart_continuation.DEFAULTS_KEY, {}))
        named.pop("solar_generation", None)   # these tests start under strict numerics, whose sun is WRF's
        return named
    _new_default(monkeypatch, "wdm7_version", "wrf_480")   # as in 3.1.3
    ordinary = _cfg(moist=True, mp_physics=6, wdm7_version="wrf_480")
    assert header(ordinary) == {}
    assert header(_cfg(moist=True, mp_physics=26, wdm7_version="wrf_481")) == {"wdm7_version": "wrf_480"}
    _new_default(monkeypatch, "wdm7_version", "wrf_481")
    assert header(_cfg(moist=True, mp_physics=26, wdm7_version="wrf_481")) == {"wdm7_version": "wrf_481"}
    # What the user set stays the user's, also where a header leaves the earlier value out.
    assert header(_cfg(moist=True, mp_physics=26, wdm7_version="wrf_480")) == {"wdm7_version": "wrf_481"}
    assert header(dataclasses.replace(ordinary, wdm7_version="wrf_481")) == {}


def test_a_version_set_under_a_later_release_is_not_taken_for_its_default(tmp_path, monkeypatch, fast):
    _new_default(monkeypatch, "wdm7_version", "wrf_481")
    named = _cfg(moist=True, mp_physics=26, wdm7_version="wrf_480")
    original = _shim_state(named, monkeypatch)
    _fill_setup(original)
    path = _another_release(restart.write_restart(tmp_path / "state.npz", original, named), tmp_path, "3.1.5")
    now = dataclasses.replace(named, wdm7_version="wrf_481")
    live = _shim_state(now, monkeypatch)
    _fill_setup(live)
    with pytest.raises(restart.RestartMismatchError, match="wdm7_version"):
        restart.restore_restart(path, live, now)


def test_the_whole_runs_identity_leaves_a_moved_default_to_its_domains(monkeypatch, fast):
    cfg = _specified()
    def experiment(run, **more):
        return {"experiment_identity": {"domains": [{"grid_id": 1, "run": run}], **more}}
    accepts, older = restart_continuation.accepts, "3.1.2"
    _new_default(monkeypatch, "wdm7_version", "wrf_480")
    now = _model(cfg, **experiment({"mp_physics": 26, "wdm7_version": "wrf_481"}))
    for run in ({"mp_physics": 26}, {"mp_physics": 26, "wdm7_version": "wrf_480"}):
        assert not accepts(_header(cfg, older, **experiment(run)), now)
    _new_default(monkeypatch, "wdm7_version", "wrf_481")
    for run in ({"mp_physics": 26}, {"mp_physics": 26, "wdm7_version": "wrf_480"}):
        assert accepts(_header(cfg, older, **experiment(run)), now)
        assert not accepts(_header(cfg, restart_continuation._this_version(), **experiment(run)), now)
    assert not accepts(_header(cfg, older, **experiment({"mp_physics": 8})), now)
    assert not accepts(_header(cfg, older, **experiment({"mp_physics": 26}, feedback=1)), now)
