"""gpuwm les-batch: plan door, refusals by name, and (on a card) member identity."""
import datetime as dt
import threading

import numpy as np
import pytest

from gpuwm.ensemble import les_batch as lb


def _plan(tmp_path, text):
    path = tmp_path / "plan.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_plan_rows_and_defaults(tmp_path):
    plan = lb.load_plan(_plan(tmp_path, """
[les]
nx = 117
nz = 118
minutes = 1.2
[member_defaults]
lat = 40.0
start = 2012-06-02T18:00:00
[[member]]
seed = 3
[[member]]
seed = 4
tsk = 305.0
start = 2012-06-03T12:00:00
"""))
    assert plan.shape.ny == 117 and plan.shape.total_steps() == 120
    assert [m.member_id for m in plan.members] == [0, 1]
    assert plan.members[0].lat == 40.0 and plan.members[1].tsk == 305.0
    assert plan.members[1].start == dt.datetime(2012, 6, 3, 12)


def test_plan_repeats_defaults_with_seeds(tmp_path):
    plan = lb.load_plan(_plan(tmp_path, "[les]\nminutes = 0.6\n[les_batch]\nmembers = 5\n"))
    assert [m.seed for m in plan.members] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("text, words", [
    ("[les]\nkm_opt = 4\n[les_batch]\nmembers = 2\n", "km_opt 2"),
    ("[les]\nphysics = 'ysu'\n[les_batch]\nmembers = 2\n", "physics"),
    ("[les]\nlateral = 'open'\n[les_batch]\nmembers = 2\n", "lateral"),
    ("[les]\nbogus = 1\n[les_batch]\nmembers = 2\n", "unknown keys"),
    ("[les]\nminutes = 0.505\n[les_batch]\nmembers = 2\n", "whole number"),
    ("[les]\n[[member]]\nterrain_m = 50.0\n", "flat"),
    ("[les]\n[[member]]\nid = 1\n[[member]]\nid = 1\n", "repeat"),
    ("[les]\n", "no [[member]] rows"),
])
def test_refused_by_name(tmp_path, text, words):
    with pytest.raises(lb.LesBatchRefused, match=words.replace("[", r"\[").replace("]", r"\]")):
        lb.load_plan(_plan(tmp_path, text))


def test_cli_refusal_exits_2(tmp_path, capsys):
    path = _plan(tmp_path, "[les]\nkm_opt = 1\n[les_batch]\nmembers = 2\n")
    assert lb.main(["run", str(path), "--out", str(tmp_path / "out")]) == 2
    assert "les-batch refused" in capsys.readouterr().err


def test_member_config_keeps_les_closure():
    shape = lb.LesShape(nx=32, nz=40, minutes=0.6, km_opt=3, lateral="specified", physics="thompson")
    cfg = lb.member_config(shape, lb.LesMember(0, heat_flux=0.1))
    assert (cfg.km_opt, cfg.diff_opt, cfg.bl_pbl_physics, cfg.mp_physics) == (3, 2, 0, 8)
    assert cfg.specified and cfg.tke_heat_flux == 0.1


def test_start_gate_opens_when_every_member_arrives():
    gate = lb.StartGate(3)
    released = []

    def member():
        gate.arrive()
        gate.wait()
        released.append(1)

    threads = [threading.Thread(target=member) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=0.2)
    assert not released  # the third member (a failed build also arrives) has not arrived
    gate.arrive()
    for thread in threads:
        thread.join(timeout=5)
    assert len(released) == 2 and gate.opened_at is not None


def test_compare_names_the_differing_array(tmp_path):
    for name, value in (("a", 1.0), ("b", 1.0), ("c", 2.0)):
        member = tmp_path / name / "member0000"
        member.mkdir(parents=True)
        np.savez(member / "gpuwmrst_final.npz", u=np.full(3, value, np.float32), w=np.zeros(2, np.float32))
    assert lb.compare_member_dirs(tmp_path / "a" / "member0000", tmp_path / "b" / "member0000")["identical"]
    row = lb.compare_member_dirs(tmp_path / "a" / "member0000", tmp_path / "c" / "member0000")
    assert not row["identical"] and row["files"]["gpuwmrst_final.npz"]["differing"] == ["u"]


def _card():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _card(), reason="needs a CUDA card")
@pytest.mark.parametrize("scheduler", lb.SCHEDULERS)
def test_batch_members_match_alone_and_a_dead_member_is_written_off_alone(tmp_path, scheduler):
    """Three members in one process: member 2 is poisoned at step 8 and written
    off; members 0 and 1 complete and equal their runs alone, word for word."""
    path = _plan(tmp_path, """
[les]
nx = 24
nz = 24
minutes = 0.12
physics = "thompson"
history_interval_s = 3.6
warm_steps = 2
check_interval_steps = 4
[[member]]
seed = 1
[[member]]
seed = 2
heat_flux = 0.1
[[member]]
seed = 3
""")
    plan = lb.load_plan(path)
    manifest = lb.run_batch(plan, tmp_path / "batch", fail_member=2, fail_at_step=8, log=lambda _: None,
                            scheduler=scheduler)
    assert manifest["scheduler"] == scheduler
    status = {m["member_id"]: m["status"] for m in manifest["members"]}
    assert status == {0: "completed", 1: "completed", 2: "written_off"}
    for member_id in (0, 1):
        lb.run_alone(plan, member_id, tmp_path / "alone", log=lambda _: None)
        name = f"member{member_id:04d}"
        row = lb.compare_member_dirs(tmp_path / "batch" / name, tmp_path / "alone" / name)
        assert row["identical"], row
