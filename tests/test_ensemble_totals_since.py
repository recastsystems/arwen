"""Ensemble run totals carry the start they count from (`totals_since`), so their maps name the period.

The breakages this prevents (12 Dec 2026): (1) a pooled storm-scale ensemble's run-total rain maps read "Ensemble
probability-matched mean forecast precipitation (in)" at every hour, with no period; gpuwm now writes the aggregate's
`totals_since` (the pooled collector from the product's start, the run's collector and its resume from the run's start)
and the renderer (rw-wrfbatch ensemble_products) titles the totals from it. (2) When only the spool's constructor knew
`totals_since`, the isolated product worker, which builds its spool with ``NativeDiagnosticSpool.__new__`` and sets each
attribute itself, raised "'NativeDiagnosticSpool' object has no attribute 'totals_since'" in ``_finish`` and every
member forecast's in-forecast product step failed.
"""
import ast
import datetime as dt
import inspect
from pathlib import Path

import pytest

from gpuwm.ensemble import batch_product_output
from gpuwm.ensemble.batch_product_output import NativeDiagnosticSpool

ROOT = Path(__file__).resolve().parents[1] / "gpuwm" / "ensemble"


def _self_reads(tree, cls, method):
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == cls)
    fn = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == method)
    return {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
            and n.value.id == "self" and isinstance(n.ctx, ast.Load)}


def test_every_attribute_finish_reads_plainly_is_set_by_the_isolated_worker():
    out = ast.parse((ROOT / "batch_product_output.py").read_text(encoding="utf-8"))
    reads = _self_reads(out, "NativeDiagnosticSpool", "_finish")
    sets = {n.attr for n in ast.walk(ast.parse((ROOT / "product_worker.py").read_text(encoding="utf-8")))
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "spool"
            and isinstance(n.ctx, ast.Store)}
    methods = {n.name for n in ast.walk(out) if isinstance(n, ast.FunctionDef)}
    assert "totals_since" in sets
    missing = sorted(a for a in reads - sets - methods if not a.startswith("__"))
    assert missing == [], f"_finish reads self.{missing} which the isolated worker's spool never sets"


def test_the_parent_names_the_start_in_the_workers_request_and_the_worker_takes_it():
    out = (ROOT / "batch_product_output.py").read_text(encoding="utf-8")
    worker = (ROOT / "product_worker.py").read_text(encoding="utf-8")
    assert 'request["totals_since"] = self.totals_since' in out
    assert "spool.totals_since = totals_since" in worker
    assert 'getattr(self, "totals_since", None)' in out


def test_the_spool_and_every_collector_carry_the_start():
    assert "totals_since" in inspect.signature(NativeDiagnosticSpool.__init__).parameters
    assert "totals_since=self.start_time" in inspect.getsource(batch_product_output.HeadlineDiagnosticCollector)
    assert 'totals_since=getattr(collector, "start_time", None)' in (ROOT / "collector_resume.py").read_text(
        encoding="utf-8")
    assert "totals_since=origin" in (ROOT / "pool.py").read_text(encoding="utf-8")


def test_the_stamp_is_spelled_as_an_aggregates_valid_time():
    from gpuwm.ensemble.batch_product_output import totals_stamp
    assert totals_stamp(dt.datetime(2026, 12, 12, 0)) == "2026-12-12_00:00:00"
    assert totals_stamp("2026-12-12T06:00:00") == "2026-12-12_06:00:00"
    assert totals_stamp("2026-12-12_06:00:00") == "2026-12-12_06:00:00"


def test_a_branched_member_counts_its_rain_from_the_branch_not_from_its_first_frame(tmp_path):
    """THE BREAKAGE THIS PREVENTS: a branched set's rain maps named no period. The count starts at the checkpoint, one
    history interval before the first frame, so a start read off the frames would be one interval late."""
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace as N

    import numpy as np

    from gpuwm.ensemble.mass_launcher import BranchInitialization, ThinCapture

    with ThreadPoolExecutor(1) as pool:
        capture = ThinCapture(tmp_path, {"member_id": 0}, pool)
        member = {"member_id": 0, "seed": 1, "provenance": {}}
        micro = N(rainnc=np.full((2, 2), 7.0))
        node = N(cfg=N(grid_id=1), state=N(elapsed_seconds=6 * 3600.0, physics=N(microphysics=micro, fields={})))
        BranchInitialization(None, member, 0.0, capture).after_restore(
            model=N(walk_parent_first=lambda: [node]), start_time=dt.datetime(2026, 12, 12, 0))
    assert capture.rain_since == {1: dt.datetime(2026, 12, 12, 6)}
    assert float(capture.initial_rain[1][0, 0]) == 7.0


def _host_cupy(monkeypatch):
    """NumPy under the few names a branched member's frame asks CuPy for."""
    import sys

    import numpy as np

    class Host:
        asnumpy = staticmethod(np.asarray)

        def __getattr__(self, name):
            return getattr(np, name)

    monkeypatch.setitem(sys.modules, "cupy", Host())


def _branched_member(root, member_id, births, *, trigger="uh"):
    """The frames of one branch at 06:15, 06:30 and 06:45 of a parent that has d01 and a nest waiting in d02."""
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace as N

    import numpy as np

    from gpuwm.ensemble import mass_launcher

    def state(rain):
        shape = (12, 12)
        fields = {name: np.ones(shape, np.float32) for name in ("u10", "v10", "t2")}
        return N(elapsed_seconds=6 * 3600.0, physics=N(microphysics=N(rainnc=np.full(shape, rain, np.float32)), fields=fields))

    waiting = N(grid_id=2, spawn=N(trigger=trigger), retire=None)
    metadata = {name: np.ones((12, 12), np.float32) for name in ("XLAT", "XLONG")}
    with ThreadPoolExecutor(1) as pool:
        capture = mass_launcher.ThinCapture(root, {"member_id": member_id}, pool)
        capture.columns = False
        if hasattr(mass_launcher, "own_nest_grids"):
            capture.own_nests = mass_launcher.own_nest_grids(N(domains=(N(grid_id=1, spawn=None, retire=None), waiting)))
        mass_launcher.BranchInitialization(None, {"member_id": member_id, "seed": 1, "provenance": {}}, 0.0, capture).after_restore(
            model=N(walk_parent_first=lambda: [N(cfg=N(grid_id=1), state=state(7.0))]), start_time=dt.datetime(2026, 12, 12))
        for quarter in (1, 2, 3):
            for grid in (1, 2):
                if grid == 2 and quarter not in births:
                    continue
                capture(state=state(7.0 + quarter), streamed=None, metadata=metadata, refl_field=np.zeros((12, 12), np.float32),
                        valid_time=dt.datetime(2026, 12, 12, 6, 15 * quarter), grid_id=grid, episode=0, member_id=member_id)
        return {"member_id": member_id, "frames": capture.finish()}


def test_a_storm_nest_born_in_one_branch_does_not_stop_the_branched_set(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (29 Dec 2026): `gpuwm ensemble --branch-from` a parent whose nest waits for a storm: each
    member whose storm came stopped with "rain product missing its restored-parent baseline", and the set failed."""
    import numpy as np

    _host_cupy(monkeypatch)
    members = [_branched_member(tmp_path / "a", 0, (2, 3)), _branched_member(tmp_path / "b", 1, ())]
    nest = [row for row in members[0]["frames"] if row["grid_id"] == 2]
    assert [row["totals_since"] for row in nest] == ["2026-12-12T06:30:00"] * 2
    assert [float(np.load(row["path"])["rain_total"][0, 0]) for row in nest] == [0.0, 1.0]
    outer = [row for row in members[0]["frames"] if row["grid_id"] == 1]
    assert [float(np.load(row["path"])["rain_total"][0, 0]) for row in outer] == [1.0, 2.0, 3.0]

    from gpuwm.ensemble.mass_products import own_nest_frames, set_apart
    frames = {}
    for member in members:
        for row in member["frames"]:
            frames.setdefault((row["grid_id"], row["episode"], row["valid_time"]), {})[member["member_id"]] = row["path"]
    whole, apart = set_apart(frames, [0, 1], own_nest_frames(members))
    assert {key[0] for key in whole} == {1} and len(whole) == 3
    assert [(row["grid_id"], row["valid_time"][11:16]) for row in apart] == [(2, "06:30"), (2, "06:45")]
    assert "1 of 2 members" in apart[0]["reason"]


def test_a_missing_frame_of_a_nest_every_branch_has_is_still_an_error(tmp_path, monkeypatch):
    from gpuwm.ensemble.mass_products import own_nest_frames, set_apart

    _host_cupy(monkeypatch)
    members = [_branched_member(tmp_path / "a", 0, (2, 3), trigger="time"), _branched_member(tmp_path / "b", 1, (3,), trigger="time")]
    assert own_nest_frames(members) == set()
    frames = {(2, 0, "06:30"): {0: "a"}, (2, 0, "06:45"): {0: "a", 1: "b"}}
    with pytest.raises(ValueError, match="every requested member"):
        set_apart(frames, [0, 1], own_nest_frames(members))


def test_both_product_doors_draw_what_every_branch_has_and_list_the_rest(tmp_path, monkeypatch):
    """The drawing loops themselves, renderer and reducers stood in for: d01 at all three times, the storm nest only at the
    time both members have it at one place; the receipt of ``gpuwm ensemble-products`` names the hours after the last
    drawn one too."""
    import json
    import sys
    from types import SimpleNamespace as N

    import numpy as np

    from gpuwm import rustwx
    from gpuwm.ensemble import batch_products, family_products, mass_products
    from gpuwm.obs import mrms_fetch

    _host_cupy(monkeypatch)
    monkeypatch.setattr(type(sys.modules["cupy"]), "cuda", N(runtime=N(memGetInfo=lambda: (8 << 30, 8 << 30))), raising=False)
    written = []
    monkeypatch.setattr(batch_products, "prepare_product_frame", lambda *args, **kwargs: lambda: None)
    monkeypatch.setattr(batch_products, "apply_member_weights", lambda *args: None)

    def write(path, products, *, valid_time, **kwargs):
        written.append((Path(path).relative_to(tmp_path).parts[1:3], valid_time[11:13]))
    monkeypatch.setattr(batch_products, "write_product_frame", write)
    monkeypatch.setattr(rustwx, "find_ensemble_product_renderer", lambda *args: "renderer")
    monkeypatch.setattr(rustwx, "require_matched_renderer_pair", lambda *args: None)
    monkeypatch.setattr(rustwx, "run_ensemble_product_renderer", lambda *args, **kwargs: ([], None))
    monkeypatch.setattr(family_products, "write_product_frame", lambda *args, **kwargs: None)
    reduced = N(outputs={"refl:mean": np.zeros((12, 12)), "refl:pmm": np.zeros((12, 12))})
    monkeypatch.setattr(family_products, "reduce_family_frame", lambda *args, **kwargs: [("combined", reduced, {})])

    class NoRadar:
        def __init__(self, *args, **kwargs):
            pass

        def ensure(self, valid):
            raise mrms_fetch.MrmsFrameAbsent("none in this test")
    monkeypatch.setattr(mrms_fetch, "MrmsCompositeCache", NoRadar)

    def member(identity, nest):
        frames = []
        for hour in (6, 7, 8):
            for grid in (1, 2):
                if grid == 2 and hour not in nest:
                    continue
                path = tmp_path / f"m{identity}-d{grid}-{hour}.npz"
                y, x = np.mgrid[0:12, 0:12].astype(np.float32)
                np.savez(path, refl=y * 0, latitude=35 + y * .1 + (nest[hour] if grid == 2 else 0), longitude=-97 + x * .1)
                frames.append({"grid_id": grid, "episode": 0, "valid_time": f"2026-12-12T{hour:02d}:00:00", "path": str(path),
                               "track": {"ci": 3., "cj": 3.}, **({"own_nest": True} if grid == 2 else {})})
        return {"member_id": identity, "weight": .5, "frames": frames,
                "provenance": {"label": f"m{identity}", "parent_family": "gfs", "family_weight": 1.}}

    receipt = {"completed": [member(0, {6: 0, 7: 0, 8: 1}), member(1, {7: 0, 8: 2})]}
    products = mass_products.reduce_set(tmp_path, receipt)
    assert [row for row in written if row[0][1] == "refl"] == [(("d01", "refl"), "06"), (("d01", "refl"), "07"),
                                                              (("d01", "refl"), "08"), (("d02", "refl"), "07")]
    # Centroids of a nest that is not one grid for all are not laid on one map.
    assert [row for row in written if row[0][1] == "echo-centroid-plume"] == [(("d01", "echo-centroid-plume"), "08")]
    apart = ["1 of 2 members had this nest at this time", "the members hold this nest at different places"]
    assert [(row["valid_time"][11:13], row["reason"]) for row in products["unavailable"]] == list(zip(("06", "08"), apart))

    (tmp_path / "ensemble-set.json").write_text(json.dumps(receipt))
    family_products.run_products(tmp_path, tmp_path / "family", all_frames=True)
    kept = json.loads((tmp_path / "family" / "family-products.json").read_text())
    assert [row["domain"][:3] for row in kept["frames"]] == ["d01"] * 3 + ["d02"]
    assert [row["reason"] for row in kept["unavailable"]] == apart
