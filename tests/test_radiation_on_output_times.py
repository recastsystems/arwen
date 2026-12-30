"""Cloud and outgoing-longwave maps are of the time printed on them."""

from dataclasses import dataclass, replace
import textwrap
from types import SimpleNamespace

import pytest

from gpuwm import correct_mode, numerics, radiation_phase
from gpuwm.config import RunConfig
from gpuwm.core.adaptive_clock import _physics_deadline_due
from gpuwm.core.physics import _physics_interval_steps, _radiation_step_due
from gpuwm.io import restart
from gpuwm.io.restart import _require_config_match, configuration_echo

# An exact run and a strict-numerics run (the battery's default) keep WRF's phase, ra_call_offset = 0.
WRF_PHASE = correct_mode.STRICT or numerics.strict_promised()
correct_run_only = pytest.mark.skipif(WRF_PHASE, reason="an exact or strict run keeps WRF's phase")


def _run(**changes):
    values = dict(nx=8, ny=8, nz=8, dx=3000., dy=3000., dt=15., ztop=20000., run_seconds=3600.,
                  ra_lw_physics=4, ra_sw_physics=4, radt=15.0)
    values.update(changes)
    return RunConfig(**values)


@dataclass(frozen=True)
class _Domain:
    grid_id: int
    run: RunConfig


def _domains(raw, **changes):
    domains = (_Domain(1, _run(**changes)), _Domain(2, _run(**changes)))
    return radiation_phase.default_phase(domains, raw)


def _age_at_output(run, minutes):
    """Seconds between the last radiation call's state and a frame written at ``minutes``."""
    stepra = _physics_interval_steps(run.radt, run.dt)
    steps = int(minutes * 60 / run.dt)
    called = [step for step in range(1, steps + 1) if _radiation_step_due(step, stepra, run.radt, run.ra_call_offset)]
    return (steps - (called[-1] - 1)) * run.dt, len(called)


@correct_run_only
@pytest.mark.parametrize("minutes", (15, 30, 60, 540))
def test_a_frame_on_the_interval_is_one_step_old_and_not_fifteen_minutes(minutes):
    before = _run()
    after = _domains({})[0].run
    assert _age_at_output(before, minutes)[0] == 900.0
    assert _age_at_output(after, minutes)[0] == after.dt == 15.0
    assert _age_at_output(after, minutes)[1] - _age_at_output(before, minutes)[1] in (0, 1), "no extra cost"


@correct_run_only
def test_a_phase_written_in_the_configuration_is_kept():
    assert [dc.run.ra_call_offset for dc in _domains({})] == [-1, -1]
    assert [dc.run.ra_call_offset for dc in _domains({"shared": {"ra_call_offset": 0}})] == [0, 0]
    assert [dc.run.ra_call_offset for dc in _domains({"domain": [{"grid_id": 1}, {"grid_id": 2, "ra_call_offset": 0}]})
            ] == [-1, 0]
    # Exact physics, every correction off, keeps WRF's own phase.
    exact = {key: False for key in correct_mode.CORRECTION_KEYS}
    assert _domains({}, **exact)[0].run.ra_call_offset == 0
    # No radiation, radiation every step, and the scheme with a calendar of its own have no phase to choose.
    assert _domains({}, ra_lw_physics=0, ra_sw_physics=0)[0].run.ra_call_offset == 0
    assert _domains({}, radt=0.0, radt_minutes=0.0)[0].run.ra_call_offset == 0
    assert _domains({}, ra_lw_physics=99, ra_sw_physics=99)[0].run.ra_call_offset == 0


def _node(run, ticks, step):
    return SimpleNamespace(cfg=SimpleNamespace(run=run), state=SimpleNamespace(physics=None),
                           clock=SimpleNamespace(ticks=ticks, step_ticks=step,
                                                 spec=SimpleNamespace(start_ticks=0, radt_ticks=900)))


@correct_run_only
def test_an_adaptive_run_computes_radiation_on_the_step_that_reaches_the_interval():
    late, first = _run(ra_call_offset=-1), _run()
    # Steps of 0-20, 20-40, ..., 880-900, 900-920 s, one shortened to land.
    for run, due_at in ((late, (0, 880, 1780)), (first, (0, 900, 1800))):
        due = [t for t in range(0, 1820, 20) if _physics_deadline_due(_node(run, t, 20), "radt")]
        assert tuple(due) == due_at
    # A step that would pass the deadline still calls once.
    assert _physics_deadline_due(_node(late, 890, 40), "radt")
    assert not _physics_deadline_due(_node(late, 930, 40), "radt")


@correct_run_only
def test_a_checkpoint_of_the_earlier_phase_resumes():
    earlier = _run()
    _require_config_match(configuration_echo(earlier), replace(earlier, ra_call_offset=-1), "earlier-checkpoint")


def test_a_run_going_on_from_the_earlier_phase_calls_radiation_at_once():
    late = _run(ra_call_offset=-1)
    driver = SimpleNamespace(radiation_active=True)
    asked = radiation_phase.call_on_the_first_step(driver, late, 0)
    assert asked is (not correct_mode.STRICT) and getattr(driver, "force_radiation_next_step", False) is asked
    for cfg, written in ((late, -1), (_run(), 0), (_run(), -1)):
        driver = SimpleNamespace(radiation_active=True)
        assert not radiation_phase.call_on_the_first_step(driver, cfg, written)
        assert not hasattr(driver, "force_radiation_next_step")


@pytest.mark.parametrize("phase", [0, -1])
def test_a_rebuilt_nest_keeps_the_radiation_times_of_its_checkpoint(monkeypatch, tmp_path, phase):
    """Breakage: a nest that had moved called radiation on the first step after a restart, and every later file of it differed."""
    from gpuwm.core.streaming import StreamedDomain
    from test_restart import _cfg, _fill_serialized, _fill_setup, _shim_driver_state

    cfg = _cfg(moist=True, mp_physics=10, ra_call_offset=phase)
    state, driver = _shim_driver_state(cfg, monkeypatch)
    _fill_setup(state)
    _fill_serialized(state, seed=5)
    state.elapsed_seconds = 180.0
    path = restart.write_restart(tmp_path / "rst.npz", state, cfg)
    whole, rebuilt = _shim_driver_state(cfg, monkeypatch)
    _fill_setup(whole)
    rebuilt.force_radiation_next_step = True  # what gpuwm.runtime.rebuild_child_driver_from_land_state leaves on it
    restart.restore_restart(path, whole, cfg)
    assert rebuilt.force_radiation_next_step is False

    driver = SimpleNamespace(radiation_active=True, force_radiation_next_step=True)
    domain = object.__new__(StreamedDomain)
    domain._run, domain._state, domain.scalars = SimpleNamespace(cfg=cfg, tiles=()), SimpleNamespace(physics=driver), None
    domain.apply_restart(SimpleNamespace(apply=lambda: "info", header={"config": {"ra_call_offset": phase}},
                                         restart_only=None, hailcast_version=None))
    assert driver.force_radiation_next_step is False


def test_a_streamed_run_going_on_from_the_earlier_phase_calls_radiation_at_once():
    from gpuwm.core.streaming import StreamedDomain

    late = _run(ra_call_offset=-1)
    for header, asked in (({"config": {}}, not correct_mode.STRICT), ({"config": {"ra_call_offset": -1}}, False)):
        driver = SimpleNamespace(radiation_active=True)
        domain = object.__new__(StreamedDomain)
        domain._run = SimpleNamespace(cfg=late, tiles=())
        domain._state = SimpleNamespace(physics=driver)
        domain.scalars = None
        validated = SimpleNamespace(apply=lambda: "info", header=header, restart_only=None, hailcast_version=None)
        assert domain.apply_restart(validated) == "info"
        assert getattr(driver, "force_radiation_next_step", False) is asked


@correct_run_only
def test_a_saved_run_document_names_the_phase_only_when_it_is_not_the_default():
    from dataclasses import asdict
    from gpuwm.experiment import _drop_inert_public_run_keys

    for run, kept in ((_run(ra_call_offset=-1), None), (_run(), 0), (_run(ra_lw_physics=0, ra_sw_physics=0), None)):
        document = asdict(run)
        _drop_inert_public_run_keys(document)
        assert document.get("ra_call_offset") == kept


def test_the_loader_gives_the_phase_to_every_domain(tmp_path):
    from gpuwm.experiment import load_experiment
    from test_output_history_config import _EXPERIMENT

    text = textwrap.dedent(_EXPERIMENT)
    assert "ra_physics = 0" in text
    text = text.replace("ra_physics = 0", "ra_lw_physics = 4\nra_sw_physics = 4\nradt = 15.0", 1)
    path = tmp_path / "exp.toml"
    path.write_text(text, encoding="utf-8")
    exact = correct_mode.resolution_of(load_experiment(path).root.run).mode == correct_mode.PHYSICS_MODE_EXACT
    assert {dc.run.ra_call_offset for dc in load_experiment(path).domains} == {0 if exact or WRF_PHASE else -1}


def _written_by(step, elapsed, minutes, offset, source="radiation_scheme"):
    """A checkpoint's header after a run on ``step``: the time its last radiation call was made."""
    from gpuwm.core.physics import _physics_interval_steps, _radiation_step_due
    interval = _physics_interval_steps(minutes, step)
    last = max(n for n in range(1, round(elapsed / step) + 1) if _radiation_step_due(n, interval, minutes, offset))
    return {"elapsed_seconds": elapsed, "driver": {"carriers": {
        "glw": {"source": source, "last_update_model_time": (last - 1) * step}}}}


@pytest.mark.parametrize("was, now, asked", [(12.5, 50.0, True), (12.5, 12.5, False), (50.0, 50.0, False), (50.0, 12.5, False)])
def test_a_run_going_on_with_another_step_calls_radiation_before_the_fluxes_are_stale(was, now, asked):
    """Breakage: a nest back on its own 50 s step met longwave of 1,262 s ago and the land surface ended the run."""
    cfg = _run(ra_call_offset=-1, dt=now)
    driver = SimpleNamespace(radiation_active=True, radt_minutes=12.0)
    header = _written_by(was, 3600.0, 12.0, -1)
    assert restart.call_when_the_next_is_late(driver, cfg, header) is asked
    assert getattr(driver, "force_radiation_next_step", False) is asked


@pytest.mark.parametrize("step", [6.0, 10.0, 12.0, 15.0, 18.0, 60.0])
@pytest.mark.parametrize("offset", [0, -1])
def test_an_unchanged_step_is_never_asked(step, offset):
    cfg = _run(ra_call_offset=offset, dt=step)
    for elapsed in range(1800, 1800 + 40 * int(step), int(step)):
        driver = SimpleNamespace(radiation_active=True, radt_minutes=10.0)
        assert not restart.call_when_the_next_is_late(driver, cfg, _written_by(step, float(elapsed), 10.0, offset))


@pytest.mark.parametrize("was, now", [(12.5, 50.0), (15.0, 60.0), (30.0, 60.0), (60.0, 30.0), (20.0, 24.0), (50.0, 12.5)])
def test_radiation_is_asked_for_exactly_where_the_land_surface_would_refuse(was, now):
    """A run that went on before goes on with the same numbers; one that the land surface ended gets its call."""
    minutes, both = 12.0, set()
    interval = _physics_interval_steps(minutes, now)
    for count in range(60, 300):
        elapsed = count * max(was, now)
        header = _written_by(was, elapsed, minutes, -1)
        called = header["driver"]["carriers"]["glw"]["last_update_model_time"]
        step = round(elapsed / now) + 1
        refused = False
        while not _radiation_step_due(step, interval, minutes, -1):
            refused = refused or (step - 1) * now - called > interval * now + now + 1e-3
            step += 1
        driver = SimpleNamespace(radiation_active=True, radt_minutes=minutes)
        assert restart.call_when_the_next_is_late(driver, _run(ra_call_offset=-1, dt=now), header) is refused
        both.add(refused)
    assert False in both


def test_only_a_radiation_scheme_on_a_fixed_step_is_asked():
    header = _written_by(12.5, 3600.0, 12.0, -1)
    driver = SimpleNamespace(radiation_active=True, radt_minutes=12.0)
    late = _run(ra_call_offset=-1, dt=50.0)
    assert not restart.call_when_the_next_is_late(driver, replace(late, use_adaptive_time_step=True), header)
    assert not restart.call_when_the_next_is_late(SimpleNamespace(radiation_active=False), late, header)
    assert not restart.call_when_the_next_is_late(driver, late, {"elapsed_seconds": 3600.0})
    assert not restart.call_when_the_next_is_late(driver, late, _written_by(12.5, 3600.0, 12.0, -1, "analytic"))


def _suns_read_by_the_land(monkeypatch, cfg, hours, *, steps=None, resume_at=None, farms=False):
    """(time, time of the last radiation call, time of the held sun, of the direct/diffuse split) at every surface call.

    ``PhysicsDriver.compute`` runs its own schedule; the schemes it calls are stood in for.
    ``steps`` gives an adaptive clock's step lengths, with radiation on the step that runs up to each whole ``radt``;
    before step ``resume_at`` the run is taken up again: a new process holds no sun, and has what the checkpoint keeps.
    ``farms`` renews SWDOWN and its time on every step, as swint_opt = 2 with couple_farms does.
    """
    import numpy as np
    from gpuwm.core import physics, solar_diagnostics
    from gpuwm.core.radiation_carriers import CARRIER_SOURCE_RADIATION_SCHEME, CarrierContract
    from gpuwm.ocean import seaice

    monkeypatch.setattr(physics, "cp", np)
    monkeypatch.setattr(physics, "_prepare_atmosphere", lambda state: {"p_interface": np.ones((2, 1, 1), np.float32)})
    monkeypatch.setattr(physics, "resolve_physics_dispatch", lambda cfg: {
        "sf_sfclay_physics": None, "sf_surface_physics": "_land", "sf_ocean_physics": None, "bl_pbl_physics": None})
    monkeypatch.setattr(physics.PhysicsTendencies, "zeros", classmethod(lambda cls, *a, **k: None))
    for owner, name in ((solar_diagnostics, "prepare"), (seaice, "capture_precipitation"), (seaice, "step")):
        monkeypatch.setattr(owner, name, lambda *a: None)
    sun, seen = SimpleNamespace(model_time=None, split=None), []

    class Coupler:
        def update_solar(self, now, radt_seconds):
            sun.model_time = now

        def split_shortwave(self, fields, *, ht):
            sun.split = sun.model_time

        def after_surface_diagnostics(self, *a):
            pass

    class Contract(CarrierContract):
        def unsourced_consumed(self, *a):
            return ()

        def check_before_consumption(self, **k):
            pass

    class Driver(physics.PhysicsDriver):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return None

        def _run_radiation(self, *a):
            self.radiated = self.state.elapsed_seconds
            for name in ("glw", "swdown"):
                self.carriers.declare(name, source=CARRIER_SOURCE_RADIATION_SCHEME, model_time=self.radiated)

        def _land(self, *a):
            seen.append((self.state.elapsed_seconds, self.radiated, sun.model_time, sun.split))

        def _nothing(self, *a, **k):
            pass

        accumulate_radiation_boundary_fluxes = _reset_step_tracer_tendencies = accumulate_surface_energy = _nothing
        _refresh_surface_diagnostics = couple_cumulus_history = _compose_tendencies = _nothing

    driver, state = object.__new__(Driver), SimpleNamespace(elapsed_seconds=0.0, ht=None)
    driver.__dict__.update(
        state=state, _spp_flags={}, fields={"psfc": np.zeros((1, 1), np.float32), "swddir": 0}, pbl_history_rates=(),
        call_counts={"radiation": 0, "noah": 0}, surface_enabled=True, cudt_minutes=0.0,
        radt_minutes=cfg.radt, radt_seconds=cfg.radt * 60.0, stepbl=_physics_interval_steps(cfg.bldt, cfg.dt),
        bldt_seconds=cfg.bldt * 60.0, urban_coupler=Coupler(), urban=SimpleNamespace(solar=sun), _swdd_from_scheme=False,
        carriers=Contract())
    if farms:
        monkeypatch.setattr(physics, "radiation_total_ice", lambda *a: ())
        driver._with_cumulus_clouds = lambda atmosphere: atmosphere
        driver.farms = SimpleNamespace(every_step=lambda driver, *a: driver.carriers.declare(
            "swdown", source=CARRIER_SOURCE_RADIATION_SCHEME, model_time=driver.state.elapsed_seconds))
    adaptive, now = steps is not None, 0.0
    for step, dt in enumerate(steps if adaptive else [cfg.dt] * int(hours * 3600 / cfg.dt)):
        if adaptive:
            cfg = replace(cfg, dt=dt)
            driver.radiation_due_override = step == 0 or (now + dt) // driver.radt_seconds > now // driver.radt_seconds
        if step == resume_at:
            sun.model_time = None
        state.elapsed_seconds = now
        driver.compute(state, cfg)
        now = now + dt if adaptive else (step + 1) * cfg.dt
    return seen


@pytest.mark.parametrize("offset", (0, -1))
@pytest.mark.parametrize("radt,bldt,dt", ((15.0, 0.0, 15.0), (15.0, 1.0, 15.0), (15.0, 2.0, 18.0), (10.0, 3.0, 20.0)))
def test_cities_read_the_sun_of_the_last_radiation_call_at_any_surface_interval(monkeypatch, radt, bldt, dt, offset):
    """With ``bldt = 1`` and WRF's phase no radiation step is a surface step, and the sun stood still from the first step."""
    from gpuwm.config import validate_run_config

    cfg = validate_run_config(_run(radt=radt, bldt=bldt, dt=dt, ra_call_offset=offset, moist=True, mp_physics=6,
                                   sf_sfclay_physics=1, sf_surface_physics=2, bl_pbl_physics=1, sf_urban_physics=1))
    seen = _suns_read_by_the_land(monkeypatch, cfg, hours=6)
    assert len({radiated for _, radiated, _, _ in seen}) > 6 * 60 / radt - 2
    assert max(radiated - held for _, radiated, held, _ in seen) == 0.0
    assert all(split == radiated for _, radiated, _, split in seen)


def test_a_resumed_run_on_the_adaptive_clock_gives_the_cities_the_same_sun(monkeypatch):
    """The sun of the last radiation call was counted back in whole steps of the present length, which on a clock whose
    steps change is another time: a resumed run with cities went on with a sun some seconds off, minutes after a day."""
    from gpuwm.config import validate_run_config

    cfg = validate_run_config(_run(radt=15.0, dt=12.0, moist=True, mp_physics=6, sf_sfclay_physics=1,
                                   sf_surface_physics=2, bl_pbl_physics=1, sf_urban_physics=1))
    steps = [12.0] * 100 + [13.0] * 200 + [14.0] * 200 + [17.0] * 200
    unbroken = _suns_read_by_the_land(monkeypatch, cfg, 0, steps=steps)
    for step in (90, 250, 480, 650):
        resumed = _suns_read_by_the_land(monkeypatch, cfg, 0, steps=steps, resume_at=step)
        assert [(time, held) for time, _, held, _ in resumed] == [(time, held) for time, _, held, _ in unbroken]


def test_a_resumed_run_with_farms_gives_the_cities_the_sun_of_the_last_radiation_call(monkeypatch):
    """FARMS (swint_opt = 2, couple_farms) stamps SWDOWN on every step; that time is not a radiation call's."""
    from gpuwm.config import validate_run_config

    cfg = validate_run_config(_run(radt=15.0, dt=12.0, moist=True, mp_physics=6, sf_sfclay_physics=1,
                                   sf_surface_physics=2, bl_pbl_physics=1, sf_urban_physics=1))
    unbroken = _suns_read_by_the_land(monkeypatch, cfg, 1, farms=True)
    for step in (40, 100, 200):
        resumed = _suns_read_by_the_land(monkeypatch, cfg, 1, farms=True, resume_at=step)
        assert [(time, held) for time, _, held, _ in resumed] == [(time, held) for time, _, held, _ in unbroken]
