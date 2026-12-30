"""The GOCART processes' host-side decisions: WRF step cadences and the rows
a process may write.

CPU-only on purpose: conftest marks a whole module ``gpu`` when a helper in it
imports cupy, and these are pure integer decisions that every routine run
should check.
"""
from types import SimpleNamespace

import numpy as np
import pytest


def test_optics_cadence_is_wrf_photstep_on_the_radiation_interval():
    """do_photstep (chem_driver.F:349-365) with stepphot =
    max(nint(photdt*60/dt), 1) (chemics_init.F:643-648), photdt = radt."""
    from gpuwm.core.chem_optics import photolysis_step

    cfg = SimpleNamespace(radt=0.0, radt_minutes=10.0)
    assert [k for k in range(1, 41) if photolysis_step(cfg, k, 30.0)] == [1, 20, 40]
    # nint rounds half away from zero: 1.25 min at 30 s is 2.5 -> 3 steps.
    cfg = SimpleNamespace(radt=1.25, radt_minutes=10.0)
    assert [k for k in range(1, 10) if photolysis_step(cfg, k, 30.0)] == [1, 3, 6, 9]
    cfg = SimpleNamespace(radt=0.0, radt_minutes=0.0)
    assert all(photolysis_step(cfg, k, 30.0) for k in range(1, 5))


def test_chem_step_is_wrf_stepchem_with_fortran_nint():
    """chem_driver.F:393-416: ktau 1 over dt, then every stepchem-th step over
    the time since the last one; stepchem = max(nint(chemdt*60/dt), 1)."""
    from gpuwm.core.chem_sulfur import chem_step_dt

    cfg = SimpleNamespace(chemdt=1.25, dt=30.0)   # 2.5 steps: nint -> 3
    got = [(k, chem_step_dt(cfg, k, 30.0)) for k in range(1, 8)]
    assert [k for k, (run, _) in got if run] == [1, 3, 6]
    assert dict((k, d) for k, (run, d) in got if run) == {1: 30.0, 3: 60.0, 6: 90.0}
    cfg = SimpleNamespace(chemdt=0.0, dt=30.0)
    assert all(chem_step_dt(cfg, k, 30.0) == (True, 30.0) for k in range(1, 4))


@pytest.mark.parametrize("chemdt", [2.0, 10.0, 60.0])
def test_chemistry_keeps_its_interval_on_an_adaptive_step(monkeypatch, chemdt):
    """chem_driver.F:397-402: due on the step that reaches a multiple of chemdt, whatever the steps were.  Counted in
    steps of the moment, chemistry every 2 minutes paused for 9 and hourly chemistry for 2 hours."""
    from gpuwm.core import chem_ageing

    calls, clock = [], SimpleNamespace(seconds=0.0)
    monkeypatch.setattr(chem_ageing, "launch_ageing",
                        lambda fields, params, dtstepc, workspace=None: calls.append((clock.end, dtstepc)))
    ctx = SimpleNamespace(state=SimpleNamespace(chem=SimpleNamespace(gocart_ageing_cache=((None,), None, ()))),
                          field=lambda row: None)
    steps, period = [60.0, 63.0, 66.15, 72.0, 45.5, 58.35, 19.25, 71.75], 60.0 * chemdt
    while clock.seconds < 21600.0:
        dt = min(steps[len(calls) % 3 + int(clock.seconds) % 6], 3600.0 - clock.seconds % 3600.0)  # lands on the hours
        ctx.cfg = SimpleNamespace(chemdt=chemdt, dt=dt, use_adaptive_time_step=True)
        ctx.state.elapsed_seconds = float(np.float32(clock.seconds))
        clock.end = clock.seconds + dt
        chem_ageing.step(ctx, dt, int(np.floor(clock.seconds / dt + 0.5)) + 1)
        clock.seconds = clock.end
    ends = [end for end, _ in calls]
    assert ends[0] == 60.0 and len(ends) == 1 + 21600 / period
    assert all(n * period <= end + 0.02 and end < n * period + 72.0 for n, end in enumerate(ends[1:], start=1))
    assert sum(dtstepc for _, dtstepc in calls) == pytest.approx(21600.0, abs=15.0)
    assert all(dtstepc == period for _, dtstepc in calls[2:])


def test_ageing_refuses_a_target_row_that_does_not_name_it():
    """The driver books a process's change only on rows that name it; a
    partner row outside that set had its aged mass filed under another
    process (seen in a 4 h forecast: oc2's under coupling, bc2's under
    transport).  The shipped rows name it; a table that does not is refused."""
    from dataclasses import replace

    import pytest

    from gpuwm.chem_table import chem_names, load_sets
    from gpuwm.core.chem_ageing import KEY, participants

    table = load_sets(chem_names("gocart_simple"), ())
    ordered, _ = participants(table)
    assert [r.name for r in ordered] == ["bc1", "bc2", "oc1", "oc2"]
    stripped = tuple(
        replace(r, processes=tuple(p for p in r.processes if p != KEY))
        if r.name == "bc2" else r for r in table.rows)
    broken = replace(table, rows=stripped, _by_name=None)
    with pytest.raises(ValueError, match=r"\['bc2'\] receive aged mass"):
        participants(broken)



def test_every_gocart_process_names_its_kernels_and_each_has_a_ceiling():
    """The preflight prices a chem domain's kernel frames from each
    process's KERNEL_MODULES and refuses a process without one; every
    module a GOCART set launches must also carry a shipped frame ceiling,
    or pricing fails closed.  (wetdep.ls, whose module lands with
    development branch, is dropped from the rows here.)"""
    import dataclasses

    from gpuwm.chem_table import chem_names, load_sets
    from gpuwm.core import preflight as pf
    from gpuwm.core.chem_context import chem_kernel_modules

    for name in ("gocart_simple", "gocart_lite", "dust", "gocart_primary"):
        table = load_sets(chem_names(name), ())
        rows = tuple(dataclasses.replace(r, processes=tuple(
            p for p in r.processes if p != "wetdep.ls")) for r in table.rows)
        table = dataclasses.replace(table, rows=rows, _by_name=None)
        modules = chem_kernel_modules(table, 1)
        assert {"chem_dust", "chem_settling", "chem_drydep_gocart",
                "chem_optics"} <= modules, name
        missing = sorted(m for m in modules
                         if m not in pf.KERNEL_MAX_LOCAL_SIZE_BYTES)
        assert not missing, (name, missing)
