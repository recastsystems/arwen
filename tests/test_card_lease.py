"""A run under a memory lease of the card queue plans on the lease and keeps its memory pool inside it."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from gpuwm.core import device_probe, streaming
from gpuwm.tile_budget_scope import TILE_BUDGET_ENV, tile_budget_scope
from tilestream import autoplan
from tilestream.test_ledger_gate import _exp

MIB, GIB = 1024 ** 2, 1024 ** 3


@pytest.fixture
def lease(tmp_path, monkeypatch):
    """Gives this process a lease of so many bytes on physical card 3, as a card queue does."""
    monkeypatch.delenv(TILE_BUDGET_ENV, raising=False)
    monkeypatch.setenv("CARD_QUEUE_DIR", str(tmp_path))
    monkeypatch.setenv("CARD_QUEUE_CARDS", "3")
    if not sys.platform.startswith("linux"):
        pytest.skip("the queue's owners are known by /proc")

    def give(size):
        birth = Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()[19]
        row = dict(pid=os.getpid(), birth=birth, mode="pool", budget_bytes=int(size))
        (tmp_path / "OWNER-3.json").write_text(json.dumps(dict(schema="card-queue.owner.v1", owners=[row])))
        return int(size)
    return give


def _args(*words):
    from gpuwm.cli import build_parser
    return build_parser().parse_args([*words])


def test_the_lease_reaches_the_forecast_as_a_declared_limit(lease, capsys):
    """THE BREAKAGE THIS PREVENTS: a run stayed whole on the empty card, 10.4 GiB under a lease of 9,000 MiB."""
    size = lease(9000 * MIB)
    card = autoplan.Machine(44 * GIB, 256 * GIB)
    assert not streaming.cold_single_domain_decision(_exp(704, "auto"), machine=card).stream
    with tile_budget_scope(_args("run", "forecast.toml")):
        assert os.environ[TILE_BUDGET_ENV] == str(size)
        exp = _exp(704, "auto")
        assert exp.tiles.vram_budget_bytes == size and _exp(704, "off").tiles.vram_budget_bytes is None
        decision = streaming.cold_single_domain_decision(exp, machine=card)
        assert decision.stream and decision.budget_bytes <= size
        with tile_budget_scope(_args("run", "forecast.toml")):      # a stage of the same run
            assert os.environ[TILE_BUDGET_ENV] == str(size)
    assert TILE_BUDGET_ENV not in os.environ
    assert capsys.readouterr().err.count("leased this command 9,000 MiB") == 1


@pytest.mark.parametrize("leased, asked, bound", [(9000 * MIB, "30", 9000 * MIB), (40 * GIB, "4", None)])
def test_the_smaller_of_lease_and_flag_binds(lease, leased, asked, bound):
    from gpuwm.domain_wizard import resolve_sizing_budget

    lease(leased)
    want = bound or resolve_sizing_budget(None, float(asked)).free_bytes
    assert want < leased or bound
    with tile_budget_scope(_args("run", "forecast.toml", "--vram-gib", asked)):
        assert int(os.environ[TILE_BUDGET_ENV]) == want


def test_a_run_that_names_no_road_is_cut_for_its_lease(lease):
    size = lease(9000 * MIB)
    plain = _exp(704, "off")
    from dataclasses import replace
    plain = replace(plain, tiles=streaming.StreamingOptions(declared=False))
    card = autoplan.Machine(device_probe.leased_free_bytes(44 * GIB), 256 * GIB)
    assert card.vram_bytes == size
    with tile_budget_scope(_args("run", "forecast.toml")):
        cut = streaming.streams_when_the_card_cannot_hold_it(plain, machine=card, log=lambda line: None)
        assert cut.tiles.mode == "auto" and cut.tiles.vram_budget_bytes == size


def test_what_the_run_holds_already_comes_off_the_lease_and_not_off_the_card(lease):
    size = lease(6 * GIB)
    assert device_probe.leased_free_bytes(15 * GIB, held=GIB) == size - GIB
    assert device_probe.leased_free_bytes(2 * GIB, held=GIB) == 2 * GIB       # another program holds the rest
    assert device_probe.leased_free_bytes(15 * GIB, held=7 * GIB) == 0


def test_without_a_lease_nothing_changes(monkeypatch, capsys):
    monkeypatch.delenv(TILE_BUDGET_ENV, raising=False)
    monkeypatch.delenv("CARD_QUEUE_CARDS", raising=False)
    monkeypatch.delenv("CARD_QUEUE_DIR", raising=False)
    monkeypatch.setenv("GPUWM_CARD_QUEUE_PREFIX", "")
    assert device_probe.leased_free_bytes(15 * GIB, held=7 * GIB) == 15 * GIB
    with tile_budget_scope(_args("run", "forecast.toml")):
        assert TILE_BUDGET_ENV not in os.environ
    assert not capsys.readouterr().err


class _Pool:
    def __init__(self, used, limit=0):
        self.used, self.limit = used, limit

    def used_bytes(self):
        return self.used

    def get_limit(self):
        return self.limit

    def set_limit(self, size):
        self.limit = size

    def free_all_blocks(self):
        pass


@pytest.mark.parametrize("before, after", [(0, 5 * GIB), (4 * GIB, 4 * GIB), (8 * GIB, 5 * GIB)])
def test_the_pool_keeps_to_the_lease_and_goes_back(lease, monkeypatch, before, after):
    from gpuwm.core import card_room, kernel_stack, preflight

    lease(6 * GIB)
    pool, ends = _Pool(GIB, before), []
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        cuda=SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0)), get_default_memory_pool=lambda: pool))
    monkeypatch.setattr(kernel_stack, "held_bytes", lambda: GIB // 2)
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: SimpleNamespace(cuda_context_bytes=GIB // 2))
    assert card_room.keep_to_lease(ends.append) == after == pool.limit
    for end in ends:
        end()
    assert pool.limit == before


@pytest.mark.parametrize("cumulus, shallow, version, heap", [
    (3, 0, "gfl_873b414", 264), (0, 3, "gfl_873b414", 264), (3, 0, "wrf_461", 0), (1, 0, "gfl_873b414", 0), (0, 0, "gfl_873b414", 0)])
def test_the_heap_of_grell_freitas_is_inside_the_lease(lease, monkeypatch, cumulus, shallow, version, heap):
    """THE BREAKAGE THIS PREVENTS: a whole domain under a lease of 14,000 MiB held 14,236."""
    from gpuwm.core import card_room, kernel_stack, preflight

    lease(6 * GIB)
    pool = _Pool(GIB)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        cuda=SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0)), get_default_memory_pool=lambda: pool))
    monkeypatch.setattr(kernel_stack, "held_bytes", lambda: GIB // 2)
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: SimpleNamespace(cuda_context_bytes=GIB // 2))
    plain = SimpleNamespace(cu_physics=0, shcu_physics=0, cu_gf_version="gfl_873b414")
    cfg = SimpleNamespace(cu_physics=cumulus, shcu_physics=shallow, cu_gf_version=version)
    assert card_room.keep_to_lease(lambda end: None, (plain, cfg)) == pool.limit == 5 * GIB - (heap << 20)


def test_the_run_tells_the_lease_which_domains_it_has(monkeypatch):
    """The limit is set where the kernels' stack is placed, for a run on one card and on several."""
    from contextlib import ExitStack
    from gpuwm.core import card_room, kernel_stack

    told, cfgs = [], (SimpleNamespace(cu_physics=3), SimpleNamespace(cu_physics=0))
    monkeypatch.setattr(kernel_stack, "place", lambda cfgs, at_exit=None: 0)
    monkeypatch.setattr(card_room, "keep_to_lease", lambda at_exit, cfgs=(): told.append(cfgs))
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(Device=lambda card: ExitStack())))
    with ExitStack() as scope:
        token = streaming._pool_scope.set(scope)
        try:
            streaming.place_kernel_stack(cfgs)
            streaming.place_kernel_stack(cfgs, cards=(0, 1))
        finally:
            streaming._pool_scope.reset(token)
    assert told == [cfgs] * 3


def test_a_lease_below_what_the_start_took_ends_in_one_line(lease, monkeypatch):
    from gpuwm.core import card_room, kernel_stack, preflight

    lease(2 * GIB)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        cuda=SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0)), get_default_memory_pool=lambda: _Pool(2 * GIB)))
    monkeypatch.setattr(kernel_stack, "held_bytes", lambda: GIB // 2)
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: SimpleNamespace(cuda_context_bytes=GIB // 2))
    with pytest.raises(streaming.StreamingRefused, match="leased this run 2.00 GiB.*larger lease"):
        card_room.keep_to_lease(lambda end: None)


def test_no_run_waits_for_its_lease_to_grow(lease, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: --allow-shared-gpu asked five times over a minute and was refused each time."""
    from gpuwm.core import resident_admission as admission

    size, slept = lease(4 * GIB), []
    monkeypatch.setenv(admission.SHARED_GPU_ENV, "1")

    def refuse(need):
        def admit(machine):
            raise admission.ResidentMemoryRefused("no", need_bytes=need, free_bytes=2 * GIB, terms={}, what="this run")
        return admit
    with pytest.raises(admission.ResidentMemoryRefused) as stopped:
        admission.admit_resident_retrying(refuse(6 * GIB), None, lambda: None, what="run", sleep=slept.append)
    assert not slept and len(stopped.value.admission_tries) == 1
    line, _receipt = admission.resident_fallback_receipt(stopped.value, road="in tiles", tile_budget_bytes=size)
    assert "memory lease from the card queue 4.00 GiB" in line and "Free the card" not in line
    # Within the lease it is the other program that is waited for, as before.
    with pytest.raises(admission.ResidentMemoryRefused):
        admission.admit_resident_retrying(refuse(3 * GIB), None, lambda: None, what="run", sleep=slept.append,
                                          log=lambda line: None)
    assert slept == list(admission.RESIDENT_RETRY_WAITS_S)


def test_without_a_lease_nobody_asks_the_card(monkeypatch):
    """THE BREAKAGE THIS PREVENTS: every start asked the driver for its card, also a program that has none."""
    from gpuwm.core import card_room

    monkeypatch.delenv("CARD_QUEUE_CARDS", raising=False)

    def asked():
        raise AssertionError("asked the card")
    assert device_probe.leased_free_bytes(15 * GIB, device=asked, held=asked) == 15 * GIB
    monkeypatch.setitem(sys.modules, "cupy", None)          # an import of it raises
    assert card_room.keep_to_lease(asked) is None


def test_of_two_cards_the_smaller_lease_counts(lease, tmp_path, monkeypatch):
    lease(9 * GIB)
    row = json.loads((tmp_path / "OWNER-3.json").read_text())
    row["owners"][0]["budget_bytes"] = 6 * GIB
    (tmp_path / "OWNER-5.json").write_text(json.dumps(row))
    monkeypatch.setenv("CARD_QUEUE_CARDS", "3,5")
    assert [device_probe.leased_free_bytes(15 * GIB, device=card) for card in (0, 1)] == [9 * GIB, 6 * GIB]
    with tile_budget_scope(_args("run", "forecast.toml")):
        assert os.environ[TILE_BUDGET_ENV] == str(6 * GIB)
