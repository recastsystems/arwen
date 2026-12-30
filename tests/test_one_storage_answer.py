"""The start of a run, ``gpuwm check`` and ``gpuwm domain`` give one answer on the storage of a main domain."""
import pytest

from gpuwm import domain_wizard
from gpuwm.core import arwen_plus, preflight as pf, resident_main as main, streaming
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from test_child_workspace import DEVICE
from test_resident_main import door, dry_root   # noqa: F401 - door is that module's fixture for every test

TOTAL = 16652042240


def machine(free):
    return streaming.planner_machine(vram_bytes=int(free), name="test card", device_profile=DEVICE)


def prices(e):
    """Peak bytes of the domain without the plan, its history frame left out, and with it."""
    with mynn_pricing_memory(total_bytes=TOTAL, free_bytes=15 * 2**30), arwen_plus.priced_for(e):
        plan = pf.admission_estimate(e, machine=machine(15 * 2**30))
        token = main._PLAIN.set(True)
        try:
            whole = pf.admission_estimate(e, machine=machine(15 * 2**30))
        finally:
            main._PLAIN.reset(token)
    assert isinstance(plan, main.MainEstimate) and not isinstance(whole, main.MainEstimate)
    return whole.peak_envelope_bytes - whole.history_snapshot_bytes, plan.peak_envelope_bytes


def doors(e, free, capsys):
    """What each door says on a card with ``free`` bytes: run, check, wizard."""
    capsys.readouterr()
    with mynn_pricing_memory(total_bytes=TOTAL, free_bytes=int(free)), arwen_plus.priced_for(e):
        plan = main.admitted(e, machine(free), None, None)
        run = capsys.readouterr().out.strip()
        check = main.said(e, machine(free), None)
    wizard = domain_wizard.storage_line(e, free_bytes=int(free), machine=None, vram_gib=TOTAL / 2**30,
                                        profile=DEVICE, source=None)
    return plan, run, check, wizard


@pytest.mark.parametrize("mp", [8, 28])
def test_three_doors_one_answer_on_both_sides_of_the_border(mp, capsys):
    e = dry_root(mp, nx=354, ny=284, dx=3000., dy=3000., dt=15.)
    whole, shared = prices(e)
    assert shared < whole
    border = whole + pf.EXTERNAL_MARGIN_BYTES
    plan, run, check, wizard = doors(e, border, capsys)
    assert plan is None and run.startswith("main domain: fits without sharing memory")
    assert run == check == wizard
    plan, run, check, wizard = doors(e, border - 1, capsys)
    assert isinstance(plan, main.MainEstimate) and run.startswith("main domain: arrays share memory")
    assert run == check == wizard
    assert f"{shared / 2**30:.1f} instead of {whole / 2**30:.1f} GiB" in run


def test_nothing_is_said_where_no_run_would_fit(capsys):
    e = dry_root(28, nx=354, ny=284, dx=3000., dy=3000., dt=15.)
    _, shared = prices(e)
    assert doors(e, shared + pf.EXTERNAL_MARGIN_BYTES, capsys)[2] is not None
    assert main.said(e, machine(shared // 2), None) is None
    assert main.said(e, None, None) is None
    assert not main._WEIGHED


@pytest.mark.parametrize("mp", [8, 28])
def test_the_page_describes_no_windows_where_the_run_takes_a_narrower_walk(mp):
    """No ``[tiles]`` table, "off" and "auto", on a card a little too small for the widest walk of MYNN."""
    from dataclasses import replace
    base = dry_root(mp, nx=354, ny=284, dx=3000., dy=3000., dt=15.)
    _, shared = prices(base)
    free = shared + pf.EXTERNAL_MARGIN_BYTES - (32 << 20)
    budget = free - pf.EXTERNAL_MARGIN_BYTES
    for tiles in (None, streaming.StreamingOptions(mode="off"), streaming.StreamingOptions(mode="auto")):
        e = base if tiles is None else replace(base, tiles=tiles)
        with mynn_pricing_memory(total_bytes=TOTAL, free_bytes=int(free)), arwen_plus.priced_for(e):
            page = pf.estimate_phases(e, source=None, machine=machine(free), profile=DEVICE, vram_gib=TOTAL / 2**30)
            assert not streaming.cold_single_domain_decision(e, machine=machine(free), source=None).stream
            assert page.streamed is None
            if tiles is not None and tiles.mode == "auto":
                assert page.peak_envelope_bytes <= budget < shared
                assert main.said(e, machine(free), None).startswith("main domain: arrays share memory")
