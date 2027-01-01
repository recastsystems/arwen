"""Both checkpoint writers and both readers know the same records of a domain."""
from __future__ import annotations

import ast
import importlib
import inspect
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import nest_rain_relocation as rain
from gpuwm.io import checkpoint_records, restart
from tilestream import checkpoint as tiled_header
from tilestream import physics_inventory, restart_stream
from test_held_pbl_restart import _shim_driver_state
from test_restart import _cfg, _fill_setup

#: Header functions both writers or one of them call; their keys count as the caller's.
HELPERS = {"strict_mass_header": tiled_header.strict_mass_header, "driver_restart_header": tiled_header.driver_restart_header,
           "strict_theta_header": restart.strict_theta_header, "_fire_header": restart._fire_header,
           "header_defaults": restart.restart_continuation.header_defaults,
           "header_widths": restart.restart_continuation.header_widths,
           "maxima_header": importlib.import_module("gpuwm.core.uh_diag").maxima_header}
#: Named by both writers in a loop over one list, or a copy of what the caller or the state gives.
OPAQUE = {"written", "dict"}


def _keys(source, module):
    """Every header key a function sets, spelled ``KEY`` or ``driver.KEY``; anything it cannot read is an error."""
    tree = ast.parse(textwrap.dedent(source))
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for name in node.names:
                aliases[name.asname or name.name] = (node.module, name.name)
    found = set()

    def named(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in aliases:
                home, name = aliases[node.id]
                return getattr(importlib.import_module(home), name)
            return getattr(module, node.id)
        if isinstance(node, ast.Attribute):
            return getattr(named(node.value), node.attr)
        raise AssertionError(f"line {node.lineno}: a header key this test cannot read")

    def called(node):
        return node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id

    def take(node, prefix):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if key is None:
                    take(value, prefix)
                    continue
                found.add(prefix + named(key))
                if named(key) == "driver" and isinstance(value, (ast.Call, ast.IfExp)):
                    take(value, "driver.")
        elif isinstance(node, ast.IfExp):
            take(node.body, prefix), take(node.orelse, prefix)
        elif isinstance(node, ast.Call) and called(node) in HELPERS:
            helper = HELPERS[called(node)]
            deeper = _keys(inspect.getsource(helper), inspect.getmodule(helper))
            found.update(prefix + key.removeprefix("driver.") for key in deeper)
        elif isinstance(node, ast.Call) and called(node) in OPAQUE:
            found.update(prefix + entry.arg for entry in node.keywords if entry.arg)
        elif isinstance(node, ast.Subscript) and named(node.slice) == "fire_header":
            take(ast.parse("_fire_header(driver)", mode="eval").body, prefix)   # tilestream.sfire.header_values
        elif not (isinstance(node, ast.Constant) and node.value is None):
            raise AssertionError(f"line {node.lineno}: a header entry this test cannot read; add its function to HELPERS")

    prefixes = {"header": "", "driver_header": "driver."}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id in prefixes and node.value is not None:
                    take(node.value, prefixes[target.id])
                elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id in prefixes:
                    found.add(prefixes[target.value.id] + named(target.slice))
                elif (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Subscript)
                        and isinstance(target.value.value, ast.Name) and target.value.value.id == "header"
                        and named(target.value.slice) == "driver"):
                    found.add("driver." + named(target.slice))
        elif isinstance(node, ast.Return) and isinstance(node.value, (ast.Dict, ast.IfExp)):
            take(node.value, "")
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update"
                and isinstance(node.func.value, ast.Name) and node.func.value.id in prefixes):
            take(node.args[0], prefixes[node.func.value.id])
    return found


def _whole():
    return inspect.getsource(restart._restart_payload), restart


def _tiles():
    return inspect.getsource(restart_stream.prepare_streamed_restart), restart_stream


def _undeclared(whole, tiles):
    return {key: "whole" if key in whole else "tiles" for key in whole ^ tiles if key not in checkpoint_records.ONE_SIDED}


def test_a_header_key_of_one_writer_alone_is_declared():
    """THE BREAKAGE THIS PREVENTS: a record added to one writer, and lost by every run carried on the other way."""
    whole, tiles = _keys(*_whole()), _keys(*_tiles())
    # The scan sees both headers, their branches and their helpers.
    for key in ("format_version", "strict_feedback_base", "root_external_lbc_clock", "strict_theta", "ensemble_stochastic",
                "driver.call_counts", "driver.carriers", "driver.fire", "driver.wrf_rthraten_coupled"):
        assert key in whole and key in tiles, key
    assert _undeclared(whole, tiles) == {}, (
        "one checkpoint writer sets a header key that the other does not: give it to both (a record of the domain belongs "
        "in gpuwm.io.checkpoint_records.DOMAIN_RECORDS), or say in ONE_SIDED what a run carried on the other way loses")


@pytest.mark.parametrize("side", ["whole", "tiles"])
@pytest.mark.parametrize("line, key", [
    ('header["a_new_record"] = 1', "a_new_record"), ('header.update({"a_new_record": 1})', "a_new_record"),
    ('driver_header = {"a_new_record": 1}', "driver.a_new_record"),
    ('header["driver"]["a_new_record"] = 1', "driver.a_new_record")])
def test_the_scan_finds_a_key_added_to_one_side(side, line, key):
    texts = {"whole": _whole(), "tiles": _tiles()}
    source, module = texts[side]
    texts[side] = source.rstrip() + "\n    " + line + "\n", module
    assert _undeclared(_keys(*texts["whole"]), _keys(*texts["tiles"])) == {key: side}


def _moves():
    return [{"serial": "d02-g1-t300000000", "child_grid_id": 2, "parent_grid_id": 1, "elapsed_us": 300000000,
             "placement_generation": 1, "i_parent_start": 3, "j_parent_start": 2, "feedback_window": [1, 3, 1, 2],
             "previous_feedback_window": [0, 2, 1, 2], "fields": ["RAINNC"], "j": np.array([1, 2], np.int32),
             "i": np.array([3, 3], np.int32), "replaced_mm": np.array([1.25, -0.1], np.float32)}]


#: One filled value for every record of the list: a new record has to bring its own.
SAMPLES = {rain.HEADER_KEY: lambda state: setattr(state, rain.LEDGER_ATTR, _moves()),
           checkpoint_records.SIGNED_MOISTURE_KEY: lambda state: setattr(state, checkpoint_records.SIGNED_MOISTURE_ATTR, True)}


def _state(monkeypatch):
    cfg = _cfg(moist=True, cu_physics=3, bldt=2.0)
    state, _ = _shim_driver_state(cfg, monkeypatch)
    _fill_setup(state)
    return cfg, state


def _write(way, path, cfg, state):
    if way == "whole":
        return restart.write_restart(path, state, cfg)
    store = {key: value.copy() for key, value in physics_inventory.carrier_manifest(state).items()}
    return restart_stream.write_streamed_restart(
        path, store, cfg, scalars=physics_inventory.carrier_scalars(state), setup=restart_stream.capture_domain_setup(state),
        template_state=state, feedback_state=state, check_pinned=False).path


def _read(way, path, cfg, state):
    if way == "whole":
        return restart.restore_restart(path, state, cfg)
    store = {key: np.zeros_like(value) for key, value in physics_inventory.carrier_manifest(state).items()}
    return restart_stream.validate_streamed_restart(
        path, store, cfg, setup=restart_stream.capture_domain_setup(state), template_state=state, feedback_state=state,
        scalars={"elapsed_seconds": 0.0}).apply()


@pytest.mark.parametrize("wrote", ["whole", "tiles"])
@pytest.mark.parametrize("reads", ["whole", "tiles"])
def test_every_record_comes_back_all_four_ways(tmp_path, monkeypatch, wrote, reads):
    assert set(SAMPLES) == {record.key for record in checkpoint_records.DOMAIN_RECORDS}
    cfg, before = _state(monkeypatch)
    plain = _write(wrote, tmp_path / "plain.npz", cfg, before)
    assert not set(SAMPLES) & set(restart.read_restart_header(plain))    # a run without them writes no key
    for fill in SAMPLES.values():
        fill(before)
    path = _write(wrote, tmp_path / "filled.npz", cfg, before)
    _, after = _state(monkeypatch)
    _read(reads, path, cfg, after)
    for record in checkpoint_records.DOMAIN_RECORDS:
        assert record.write(before) and record.write(after) == record.write(before), record.key
    assert rain.carry_attributes(after, (cfg.ny, cfg.nx)) == rain.carry_attributes(before, (cfg.ny, cfg.nx))


@pytest.mark.parametrize("reads", ["whole", "tiles"])
def test_an_older_checkpoint_keeps_the_rule_of_the_wrf_start(tmp_path, monkeypatch, reads):
    """THE BREAKAGE THIS PREVENTS: a run begun from a WRF restart file and stopped in tiles went on whole with the rule
    of an ordinary start, under which the small negative moisture of the WRF file stops the forecast."""
    from gpuwm.core.health import collect_state_fields
    cfg, before = _state(monkeypatch)
    path = _write("tiles", tmp_path / "older.npz", cfg, before)
    _, after = _state(monkeypatch)
    lower = {}
    for signed in (False, True):
        setattr(after, checkpoint_records.SIGNED_MOISTURE_ATTR, signed)
        _read(reads, path, cfg, after)
        assert getattr(after, checkpoint_records.SIGNED_MOISTURE_ATTR) is signed
        lower[signed] = {field.name: field.rule.lower for field in collect_state_fields(after)}["qv"]
    assert lower[False] is not None and lower[True] is None


def test_the_buffers_of_a_tiled_domain_get_the_rule_and_not_the_moves():
    header = {rain.HEADER_KEY: [{"j": [1], "i": [1], "replaced_mm": [1.0]}], checkpoint_records.SIGNED_MOISTURE_KEY: True}
    buffer = SimpleNamespace()
    checkpoint_records.restore_buffers(header, (None, buffer))
    assert vars(buffer) == {checkpoint_records.SIGNED_MOISTURE_ATTR: True}


def _tree(feedback=1, **header):
    nest = SimpleNamespace(cfg=SimpleNamespace(grid_id=2), coupler=SimpleNamespace(feedback=feedback), children=[])
    root = SimpleNamespace(cfg=SimpleNamespace(grid_id=1), coupler=None, children=[nest])
    header = {"producer": {"version": "3.1.2"}, "relocation": {"moved_grid_ids": [2]}, **header}
    return root, nest, {1: header, 2: dict(header)}


def test_an_older_checkpoint_after_a_move_says_where_its_rain_record_begins(capsys):
    root, nest, headers = _tree()
    line = checkpoint_records.rain_record_begins_here(root, headers)
    assert line.startswith("note: this checkpoint of gpuwm 3.1.2 ") and "when d02 moved" in line and "\n" not in line
    assert "begins at this restart" in line and "The forecast is not affected." in line
    assert checkpoint_records.rain_record_begins_here(nest, headers) is None        # it has no nest of its own
    checkpoint_records.say_where_records_begin([root, nest], headers)
    assert capsys.readouterr().err == line + "\n"


@pytest.mark.parametrize("case", [dict(feedback=0), {rain.HEADER_KEY: [{"serial": "d02"}]}, dict(relocation=None),
                                  dict(relocation={"moved_grid_ids": []}), dict(relocation={"moved_grid_ids": [3]})])
def test_nothing_is_said_where_nothing_is_missing(case):
    root, _, headers = _tree(**case)
    assert checkpoint_records.rain_record_begins_here(root, headers) is None


def _cam(ny, nx, nz, count):
    """(the file of a whole run, the store of a tiled one, the planes that store must get) for one CAM component."""
    from gpuwm.core.cam3 import Cam3Radiation
    sizes = {"abstot_3d": (nz + 1) ** 2, "absnxt_3d": nz * 4, "emstot_3d": nz + 1}
    whole = object.__new__(Cam3Radiation)
    whole._abs_time, whole.update_count = (1800.0, count) if count else (None, 0)
    whole._retained = {name: np.random.default_rng(size).random((size, ny, nx), np.float32) for name, size in sizes.items()} if count else {}
    prefix = "radiation/owned/0/"
    stored = {prefix + name: value for name, value in whole.checkpoint_manifest().items()}
    store = {prefix + name: np.zeros((size, ny, nx), np.float32) for name, size in sizes.items()}
    store[prefix + "absorption_clock"] = np.zeros((2, ny, nx), np.float64)
    want = {prefix + name: whole._retained.get(name, store[prefix + name]) for name in sizes}
    want[prefix + "absorption_clock"] = np.stack([np.full((ny, nx), 1800.0 if count else -1.0), np.full((ny, nx), float(count))])
    return stored, store, want


@pytest.mark.parametrize("count", [0, 3])
def test_a_whole_run_with_cam_radiation_goes_on_in_tiles(count):
    from gpuwm.core.cam3 import laid_as_planes
    stored, store, want = _cam(3, 5, 4, count)
    assert laid_as_planes(stored, store) == {"0": {"abs_time": 1800.0 if count else None, "update_count": count}}
    assert set(stored) == set(store)
    for key, value in want.items():
        assert stored[key].shape == store[key].shape and stored[key].dtype == store[key].dtype
        np.testing.assert_array_equal(stored[key], value)
    held = dict(stored)
    assert laid_as_planes(stored, store) == {} and all(stored[key] is held[key] for key in held)   # a tiled file stays


def test_a_whole_file_without_its_tables_is_still_refused():
    from gpuwm.core.cam3 import laid_as_planes
    stored, store, _ = _cam(3, 5, 4, 3)
    del stored["radiation/owned/0/emstot_3d"]
    laid_as_planes(stored, store)
    assert "radiation/owned/0/emstot_3d" not in stored        # validate_streamed_restart names it as missing


@pytest.mark.gpu
@pytest.mark.parametrize("windows_know", [False, True])
def test_windows_are_checked_by_the_moisture_rule_of_their_domain(monkeypatch, windows_know):
    """A window without the rule fails on the card for water a little below zero, and the water is read again in the store."""
    import cupy as cp

    from gpuwm.core import health, streaming
    from test_store_health_gate import NX, NY, NZ, ROWS, _state as _slab, _store

    template, carriers = _slab(ROWS)
    setattr(template, checkpoint_records.SIGNED_MOISTURE_ATTR, True)
    monkeypatch.setattr(streaming, "streamed_store_inventory", lambda: lambda state, names: getattr(state, "carriers", carriers))
    store = _store()
    store["state/qv"][1, 1, 2] = -1.1e-9
    run = SimpleNamespace(window_health=None, ranked=False)
    bundle = SimpleNamespace(template=template, store=store, _owner=SimpleNamespace(tiled_run=run), base=SimpleNamespace(
        thb=np.full((NZ, NY, NX), 296., np.float32), mub=np.full((NY, NX), 90000., np.float32), p_top=10000.))
    check = health.StoreHealthValidator(bundle, SimpleNamespace(ny=NY, nx=NX))
    check.expect_in_step()
    for itile in range(NY // ROWS):
        tile, named = _slab(ROWS)
        tile.carriers = {key: cp.asarray(np.ascontiguousarray(store[key][..., itile * ROWS:itile * ROWS + array.shape[-2], :]))
                         for key, array in named.items()}
        for holder in (vars(tile), tile.physics.fields, tile._scratch):
            for name, value in list(holder.items()):
                key = next((k for k, v in named.items() if v is value), None)
                if key is not None:
                    holder[name] = tile.carriers[key]
        tile.thb, tile.mub2d = cp.asarray(tile.thb), cp.asarray(tile.mub2d)
        if windows_know:
            checkpoint_records.restore_buffers(checkpoint_records.written(template), (tile,))
        with cp.cuda.Stream() as stream:
            run.window_health.window(tile, itile, NY // ROWS, stream)
    assert check.validate(phase="step 4").ok
    assert check.coverage["road"] == "each window was scanned on the card"
    assert ("qv" in check.coverage["read_again_in_the_store"]) is not windows_know
