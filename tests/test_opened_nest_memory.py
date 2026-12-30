"""A downscale nest whose joined steps have no room on the card runs its ordinary ones.

THE BREAKAGE THIS PREVENTS: a nest that ran whole on the ordinary steps was refused, or went to tiles, for the 30 MiB of
work array that the joined ones hold beside them.  Both write the same words, so the card decides.
"""
import pytest

from gpuwm import downscale_pricing as dp
from gpuwm.core import arwen_plus as ap, preflight as pf, streaming
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from gpuwm.core.resident_admission import ResidentMemoryRefused
from gpuwm.offline_child_run import admit_child_memory
from tilestream.autoplan import Machine
from test_aerosol_child_price import numerics_choice_given_back  # noqa: F401
from test_child_workspace import DEVICE, door, mapped  # noqa: F401
from test_whole_nssl_pricing import measured_mode  # noqa: F401


@pytest.fixture(autouse=True)
def nothing_said(monkeypatch):
    monkeypatch.setattr(ap, "_SAID", set())


def price(cfg, free, mode, ask=dp.price_child):
    """Settled and priced as the run does it: ``(the answer, the card)``."""
    machine = Machine(int(free), 62 * 2**30, device_profile=DEVICE)
    ap._SAID.clear()
    ap.settle_child(cfg)
    with mynn_pricing_memory(total_bytes=16_611_278_848, free_bytes=int(free)):
        answer = ask(cfg, streaming.StreamingOptions(mode=mode), machine=machine, basis=dp.MEASURED_BASIS,
                     profile=DEVICE, parent_top_pa=6000., forcing_intervals=1)
    assert answer.pricing_error is None
    return answer, machine


def peaks(monkeypatch, make):
    with ap.offline_child_scope():
        joined = price(make(), 40 * 2**30, "off")[0].peak_envelope_bytes
    with monkeypatch.context() as patch, ap.offline_child_scope():
        patch.setenv(ap.ENV, "0")
        ordinary = price(make(), 40 * 2**30, "off")[0].peak_envelope_bytes
    assert 0 < joined - ordinary < 200 * 2**20
    return joined, ordinary


@pytest.mark.parametrize("mp", [6, 10])
@pytest.mark.parametrize("mode, margin", [("off", 0), ("auto", pf.EXTERNAL_MARGIN_BYTES)])
def test_the_card_decides_between_the_two_steps(monkeypatch, capsys, mp, mode, margin):
    def make():
        return mapped(nx=450, ny=420, mp_physics=mp, use_theta_m=1)

    joined, ordinary = peaks(monkeypatch, make)
    for room, parts in ((joined, True), (joined - 2**20, False), (ordinary, False)):
        with ap.offline_child_scope():
            cfg = make()
            capsys.readouterr()
            answer, machine = price(cfg, room + margin, mode)
            said = capsys.readouterr().err
            assert not answer.decision.stream and answer.peak_envelope_bytes == (joined if parts else ordinary)
            assert ap.opened_nest(cfg) == parts == ap.on("ARWEN_PLUS_ADVECTION", cfg) == bool(ap.scratch_slots(cfg))
            assert ("no room for their work array" in said) == (not parts)
            assert parts or room != joined - 2**20 or ", 1 MiB are missing" in said
            # The nest is still the only one of its run, so a question without a configuration has an answer.
            assert ap.requested() == parts
            admit_child_memory(cfg, answer, machine)


def test_a_nest_too_big_for_both_keeps_the_joined_steps_in_tiles_and_its_refusal_whole(monkeypatch, capsys):
    def make():
        return mapped(nx=450, ny=420, mp_physics=10, use_theta_m=1)

    _, ordinary = peaks(monkeypatch, make)
    for mode, free in (("auto", ordinary + pf.EXTERNAL_MARGIN_BYTES - 2**20), ("off", ordinary - 2**20)):
        with ap.offline_child_scope():
            cfg = make()
            capsys.readouterr()
            answer, machine = price(cfg, free, mode)
            assert ap.opened_nest(cfg) and ap.on("ARWEN_PLUS_ADVECTION", cfg) and ap.requested()
            assert "no room" not in capsys.readouterr().err and answer.decision.stream == (mode == "auto")
            if mode == "off":
                with pytest.raises(ResidentMemoryRefused):
                    admit_child_memory(cfg, answer, machine)


def test_a_nest_that_changes_its_mind_beside_another_leaves_no_answer_for_both():
    with ap.offline_child_scope():
        one, two = (mapped(nx=nx, ny=420, mp_physics=10, use_theta_m=1) for nx in (450, 460))
        ap.settle_child(one), ap.settle_child(two)
        assert ap.requested()
        ap.settle_child(two, ordinary=True)
        assert ap.on("ARWEN_PLUS_ADVECTION", one) and not ap.on("ARWEN_PLUS_ADVECTION", two)
        with pytest.raises(ap.NestNotSettled):
            ap.requested()
