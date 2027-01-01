"""Each door's way to carry a run on, walked without a card.

A carry-on branch runs only when a checkpoint is handed over, so a name it reads
and nobody binds stays unseen until a forecast is carried on.  Here every such
module is read whole, and the inner domain's branch is run on stand-ins.
"""

import ast
import dataclasses
import builtins
import importlib
import importlib.util
import inspect
import symtable
from fractions import Fraction
from types import SimpleNamespace

import pytest
from conftest import requires_cupy

DOORS = (
    "gpuwm.metem_forecast",
    "gpuwm.wrfinput_forecast",
    "gpuwm.prepared_domain_tree_forecast",
    "gpuwm.prepared_single_domain_forecast",
    "gpuwm.downscale",
    "gpuwm.moving_downscale",
    "gpuwm.moving_restart",
    "gpuwm.offline_child_run",
    "gpuwm.offline_child_resume",
    "gpuwm.offline_child_carry",
    "gpuwm.resume",
    "gpuwm.io.restart",
    "gpuwm.io.restart_continuation",
    "gpuwm.io.restart_prefetch",
    "gpuwm.io.child_checkpoint_read",
    "tilestream.checkpoint",
    "tilestream.restart_stream",
)
# The last one is the interpreter's own from Python 3.14 on, in a module with annotations.
MODULE_NAMES = {"__file__", "__name__", "__doc__", "__spec__", "__package__", "__path__",
                "__conditional_annotations__"}


def _tables(table):
    yield table
    for child in table.get_children():
        yield from _tables(child)


def unbound_names(source, name="<door>"):
    """``[(function, line, name)]`` read as a global that the module never binds."""

    top = symtable.symtable(source, name, "exec")
    bound = {s.get_name() for s in top.get_symbols()
             if s.is_assigned() or s.is_imported() or s.is_namespace()}
    bound |= {s.get_name() for table in _tables(top) for s in table.get_symbols()
              if s.is_declared_global() and s.is_assigned()}
    return [(table.get_name(), table.get_lineno(), s.get_name())
            for table in _tables(top) for s in table.get_symbols()
            if s.is_referenced() and s.is_global() and s.get_name() not in bound
            and not hasattr(builtins, s.get_name()) and s.get_name() not in MODULE_NAMES]


def _has(module, name):
    if hasattr(module, name):
        return True
    try:
        importlib.import_module(f"{module.__name__}.{name}")
    except ImportError:
        return False
    return True


def missing_imports(source, package):
    """``[(line, module, name)]`` of this package's own imports, at any depth, that do not exist."""

    missing = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.ImportFrom):
            continue
        wanted = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
        if wanted.split(".")[0] not in ("gpuwm", "tilestream"):
            continue
        module = importlib.import_module(wanted)
        missing += [(node.lineno, wanted, alias.name) for alias in node.names
                    if alias.name != "*" and not _has(module, alias.name)]
    return missing


def test_the_reader_sees_a_name_nobody_binds():
    source = "import json\ndef door(x):\n    if x:\n        return Space(json.dumps(x))\n"
    assert unbound_names(source) == [("door", 2, "Space")]
    assert unbound_names(source.replace("    if x:", "    from m import Space\n    if x:")) == []


@requires_cupy
@pytest.mark.parametrize("name", DOORS)
def test_every_name_of_a_door_exists(name):
    module = importlib.import_module(name)
    source = inspect.getsource(module)
    assert unbound_names(source, name) == []
    assert missing_imports(source, module.__package__) == []


class _Locals(dict):
    """The locals of ``_run`` at the branch: given ones, stand-ins for its others.

    Any other name raises, so it is looked up in the real module and fails there
    as it would in a forecast.
    """

    def __init__(self, own, **given):
        super().__init__(given)
        self.own = own

    def __missing__(self, name):
        if name not in self.own:
            raise KeyError(name)
        raise AssertionError(f"the branch reads {name!r} of _run: give this test a value for it")


def _branch(module, test, imports):
    """The statements of the one ``if TEST:`` in ``_run`` that imports ``imports``."""
    run = next(node for node in ast.parse(inspect.getsource(module)).body
               if isinstance(node, ast.FunctionDef) and node.name == "_run")
    found = [node for node in ast.walk(run) if isinstance(node, ast.If)
             and ast.unparse(node.test) == test
             and any(isinstance(inner, ast.ImportFrom) and any(
                 alias.name == imports for alias in inner.names)
                 for inner in ast.walk(node))]
    assert len(found) == 1
    return compile(ast.Module(found[0].body, []), module.__file__, "exec")


@pytest.mark.parametrize("written_by, said, lost", (("3.1.2", True, False), (None, False, False), ("3.1.2", True, True)))
@pytest.mark.parametrize("shares_rates", (True, False))
def test_the_inner_domains_branch_runs_to_its_end(
        monkeypatch, capsys, written_by, said, lost, shares_rates):
    import contextlib

    import gpuwm.numerics
    from gpuwm import offline_child_run as door
    from gpuwm.config import RunConfig
    from gpuwm.core import child_memory
    from gpuwm.ingest import lake_state
    from gpuwm.io import restart

    monkeypatch.setattr(gpuwm.numerics, "is_strict", lambda: False)   # strict numerics never changes its release
    header = {"producer": {"version": written_by or gpuwm.__version__}}
    if lost:   # that run ended at step 36, between two history files, and set its maxima to zero there
        header |= {"config": {"nwp_diagnostics": 1, "run_seconds": 180.0}, "elapsed_seconds": 180.0}
    done, events = [], []
    read_under = []
    monkeypatch.setattr(restart, "restore_restart",
                        lambda path, child, cfg, **k: read_under.append(cfg) or SimpleNamespace(header=header))
    monkeypatch.setattr(lake_state, "mark_restored", lambda *a, **k: done.append("lakes"))
    monkeypatch.setattr(child_memory, "rejoin_held_rates", lambda *a: done.append("rates") or True)
    real = dict(vars(door))
    real["_log"] = lambda event, **fields: events.append((event, fields))
    cfg = RunConfig(nx=8, ny=8, nz=5, dx=1000.0, dy=1000.0, ztop=5000.0, dt=5.0, run_seconds=360.0,
                    bl_pbl_physics=11 if shares_rates else 5)
    checkpoint_cfg = dataclasses.replace(cfg)       # the run's settings as a checkpoint records them
    run = next(table for table in _tables(symtable.symtable(inspect.getsource(door), "door", "exec"))
               if table.get_name() == "_run")
    clock = SimpleNamespace(ticks=0, tick_den=1, elapsed_seconds=Fraction(0),
                            spec=SimpleNamespace(step_ticks=5),
                            seek=lambda *a, **k: None, advance=lambda *a, **k: None)
    monkeypatch.setattr("gpuwm.offline_child_resume.seek_child_clock",
                        lambda c, step: setattr(c, "ticks", step * c.spec.step_ticks)
                        or setattr(c, "elapsed_seconds", Fraction(step * c.spec.step_ticks)))
    from gpuwm import offline_child_resume

    def seek_clock(count, header):                  # as _run sets the clock of a child with a fixed step
        assert count == 36
        offline_child_resume.seek_child_clock(clock, count)

    names = _Locals(
        set(run.get_locals()),
        child_restart=SimpleNamespace(path="gpuwmrst_d02.npz", step=36, receipt=lambda: {"step": 36}),
        checkpoint_read=SimpleNamespace(restoring=lambda path: contextlib.nullcontext()),
        child=SimpleNamespace(elapsed_seconds=180.0), cfg=cfg, checkpoint_cfg=checkpoint_cfg, clock=clock,
        seek_clock=seek_clock, count_ticks=clock.spec.step_ticks,
        output_steps=24 if lost else 36,
        driver=SimpleNamespace(radiation_callable=None),
        devices=SimpleNamespace(enabled=False), streaming_decision=SimpleNamespace(stream=False),
        pricing=SimpleNamespace(estimate=SimpleNamespace(private_rate_bytes=0)),
        cp=SimpleNamespace(get_default_memory_pool=lambda: SimpleNamespace(free_all_blocks=lambda: None)),
        set_model_seconds=lambda *a: done.append("clock"),
        restart_frames=["wrfout_d02"], publish_start=lambda: done.append("published"))
    exec(_branch(door, "child_restart is not None", "restore_restart"), real, names)

    assert len(read_under) == 1 and read_under[0] is checkpoint_cfg
    assert done == ["lakes", "clock", *(["rates"] if shares_rates else []), "published"]
    (event, fields), = events
    assert event == "child_restart" and fields["step"] == 36
    assert ("differs" in fields) is said
    heard = capsys.readouterr().err
    assert ("started with gpuwm 3.1.2 and goes on with" in heard) is said
    assert ("the maxima in the next history file" in heard) is lost


@pytest.mark.parametrize("written", ["", 'mu_relax_version = "wrf_481"\n'])
def test_a_stopped_child_is_admitted_with_the_settings_it_began_with(monkeypatch, tmp_path, written):
    """THE BREAKAGE: the child goes on from its checkpoint, and what its file does not name stood at this release's
    default: a child begun with 3.1.2 was refused at ``mu_relax_version``, or went on by another rule."""
    import gpuwm.numerics
    from gpuwm import offline_child_keeps
    from gpuwm import offline_child_resume as resume
    from gpuwm import offline_child_run as door
    from gpuwm.config import RunConfig
    from gpuwm.io import restart

    monkeypatch.setattr(gpuwm.numerics, "is_strict", lambda: False)
    now = RunConfig(nx=8, ny=8, nz=5, dx=1000.0, dy=1000.0, ztop=5000.0, dt=5.0, run_seconds=360.0, nested=True)
    began = dataclasses.replace(now, mu_relax_version="wrf_480", km_opt=2)
    header = {"producer": {"version": "3.1.2"}, "config": restart.configuration_echo(began)}
    monkeypatch.setattr(restart, "read_restart_header", lambda path: {**header, "config": dict(header["config"])})
    monkeypatch.setattr(resume, "locate_child_checkpoint", lambda *a, **k: ("gpuwmrst_d02.npz", ()))
    admitted = []
    monkeypatch.setattr(resume, "admit_child_checkpoint",
                        lambda path, cfg, **k: admitted.append(cfg) or SimpleNamespace(path=path, step=36))
    monkeypatch.setattr(resume, "kept_frames", lambda *a, **k: [])
    file = tmp_path / "child.toml"
    file.write_text("[grid]\nnx = 8\n\n[run]\nkm_opt = 4\n" + written, encoding="utf-8")
    run = next(table for table in _tables(symtable.symtable(inspect.getsource(door), "door", "exec"))
               if table.get_name() == "_run")
    names = _Locals(
        set(run.get_locals()) | {"args"}, restart_spec="latest", outdir=tmp_path, cfg=now, keeps=offline_child_keeps,
        args=SimpleNamespace(child_config=file), exact_step=None, count_step=None, count_seconds=now.dt,
        cadence=SimpleNamespace(steps=72, output_steps=36), contract=SimpleNamespace(start_time=None))
    exec(_branch(door, "restart_spec is not None", "admit_child_checkpoint"), dict(vars(door)), names)

    cfg, = admitted
    assert names["cfg"] is cfg
    assert cfg.mu_relax_version == ("wrf_481" if written else "wrf_480")    # what its file names counts
    assert cfg.km_opt == now.km_opt                                         # and is compared by the admission itself
