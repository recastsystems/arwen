"""Fast or ordinary large-eddy steps: decided once, from the size of the whole nest.

On some cards the fast large-eddy parts differ from the ordinary ones by rounding. There a nest whose windows, slabs or
restart answer otherwise than the nest itself gets another forecast from another way of cutting it.  The size of the nest
goes with the configuration of the nest and of its pieces, so nests of several sizes in one process keep their own.
"""
import ast
import copy
import pickle
import threading
from dataclasses import asdict, fields, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm.config import NestSizeNotSaid, RunConfig, nest_size_of, piece_of
from gpuwm.core import arwen_plus as ap, les_fast, les_mixing, preflight
from test_les_gate_reason import _storm, automatic  # noqa: F401
from test_windows_ask_alike import windows
from tilestream import harness

ROOT = Path(__file__).resolve().parents[1]
PLATFORMS = [("120", "13.4.92"), ("120", "12.9.86"), ("89", "13.4.92"), ("89", "12.9.86"), ("86", "13.4.92"), ("86", "12.9.86")]
#: One size on each side of every limit: (scheme, longer side, shorter side).
SIZES = [(18, 460, 300), (18, 461, 300), (18, 500, 300), (18, 640, 640), (18, 641, 641), (18, 700, 700), (18, 2880, 640),
         (18, 2881, 640), (18, 2880, 641), (18, 48, 48), (18, 47, 260), (18, 260, 260),
         (8, 460, 300), (8, 461, 300), (8, 500, 500), (8, 501, 300), (8, 700, 630), (8, 48, 48), (8, 47, 260)]
OWN = {"moist theta": dict(), "dry theta": dict(use_theta_m=0), "slope taper": dict(diff_6th_slopeopt=1),
       "factor 0.25": dict(diff_6th_factor=.25), "predicted droplets": dict(nssl_ccn_on=-1)}
#: Two nests of one process, each on another side of a limit: (scheme, the fast one, the ordinary one).
PAIRS = [(18, (500, 300), (2881, 640)), (18, (640, 640), (641, 641)), (18, (48, 48), (47, 260)), (8, (500, 500), (501, 300))]


def answer(cfg):
    """Every large-eddy part that changes the last digit where fast and ordinary are not equal word for word."""
    said = {part for part in ("MOMENTUM", "SCALAR_STRESS", "SCALAR_TILE", "THERMAL") if les_fast.selected(part, cfg)}
    said |= {name for name in ("TKE_DIFFUSION", "BRICK", "HEAD", "WIND", "MARCH", "STREAM_COLUMNS")
             if les_fast.storm_operator(cfg, name)}
    if les_mixing.supported(cfg):
        said.add("supported")
    return frozenset(said)


def pieces(cfg):
    return [harness.tile_config(cfg, *size) for size in windows(cfg)]


def on(monkeypatch, platform):
    monkeypatch.setattr(preflight, "live_device_local_memory_profile",
                        lambda: SimpleNamespace(backend="cuda", compile_platform=platform))


@pytest.mark.parametrize("own", OWN)
@pytest.mark.parametrize("size", SIZES, ids=lambda s: "mp%d-%dx%d" % s)
@pytest.mark.parametrize("platform", PLATFORMS, ids="-".join)
def test_a_piece_answers_like_its_nest(automatic, monkeypatch, platform, size, own):  # noqa: F811
    """The windows of a nest on one card and its slabs over several are asked alike."""
    on(monkeypatch, platform)
    scheme, nx, ny = size
    with ap.offline_child_scope():
        cfg = _storm(mp_physics=scheme, nx=nx, ny=ny, **OWN[own])
        ap.settle_child(cfg)
        whole = answer(cfg)
        other = [(piece.nx, piece.ny) for piece in pieces(cfg) if answer(piece) != whole]
    assert not other, f"whole nest {'fast' if whole else 'ordinary'}; others: {other}"


@pytest.mark.parametrize("scheme,fast,ordinary", PAIRS)
@pytest.mark.parametrize("platform", PLATFORMS, ids="-".join)
def test_two_nests_of_one_process_in_turn(automatic, monkeypatch, platform, scheme, fast, ordinary):  # noqa: F811
    on(monkeypatch, platform)
    with ap.offline_child_scope():
        nests = [_storm(mp_physics=scheme, nx=nx, ny=ny) for nx, ny in (fast, ordinary)]
        one, two = nests
        here = answer(one)
        assert answer(two) < here or not here       # a compiler with no part open that needs the size
        for first, second in ((one, two), (two, one)):
            for cfg in (first, second, first):
                for piece in (cfg, *pieces(cfg)):
                    assert answer(piece) == (here if cfg is one else answer(two)), (cfg.nx, piece.nx, piece.ny)


@pytest.mark.parametrize("scheme,fast,ordinary", PAIRS)
@pytest.mark.parametrize("platform", PLATFORMS, ids="-".join)
def test_two_nests_of_one_process_in_two_threads(automatic, monkeypatch, platform, scheme, fast, ordinary):  # noqa: F811
    on(monkeypatch, platform)
    with ap.offline_child_scope():
        nests = [_storm(mp_physics=scheme, nx=nx, ny=ny) for nx, ny in (fast, ordinary)]
        alone = [answer(cfg) for cfg in nests]
        asked = [(cfg, *pieces(cfg)) for cfg in nests]
        count = min(map(len, asked))
        together, said = threading.Barrier(2, timeout=60), [[], []]

        def ask(n):
            for _ in range(4):
                for piece in asked[n][:count]:
                    together.wait()
                    # an equal configuration of its own, so that no kept answer is given again
                    said[n].append(answer(replace(piece)))

        threads = [threading.Thread(target=ask, args=(n,)) for n in (0, 1)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert [len(row) for row in said] == [4 * count] * 2
    assert [set(row) for row in said] == [{alone[0]}, {alone[1]}]


def test_a_size_without_a_word_about_the_nest_is_refused_where_it_matters(automatic):  # noqa: F811
    with ap.offline_child_scope():
        cfg = _storm(nx=500, ny=300)
        for unsaid in (replace(cfg, nx=286), replace(cfg, ny=200, dt=.4), replace(replace(cfg, nx=286), dt=.4),
                       harness.tile_config(replace(cfg, nx=400), 286, 186),
                       replace(harness.tile_config(cfg, 286, 186), nx=500, ny=300)):
            for ask in (nest_size_of, les_fast.within_reach, les_fast._storm_nest, les_fast._storm_filter, answer, ap.les_child):
                with pytest.raises(NestSizeNotSaid, match=f"{unsaid.nx} x {unsaid.ny} cells does not say which nest"):
                    ask(unsaid)
        assert not les_fast._storm_nest(replace(cfg, nx=286, bl_pbl_physics=5, km_opt=4))    # nobody asks for the size here
        assert nest_size_of(replace(cfg, nx=286, whole_nest=None)) == (286, 300)


def test_the_size_of_the_nest_goes_with_every_copy_and_is_no_setting():
    cfg = _storm(nx=500, ny=300)
    slab = harness.tile_config(cfg, 286, 300)
    window = harness.tile_config(slab, 100, 90)
    assert [nest_size_of(one) for one in (cfg, slab, window)] == [(500, 300)] * 3 and (window.nx, window.ny) == (100, 90)
    for again in (replace(window, dt=.4, time_step_sound=6), copy.copy(window), copy.deepcopy(window),
                  pickle.loads(pickle.dumps(window)), piece_of(window, ny=90)):
        assert nest_size_of(again) == (500, 300)
    alone = RunConfig(**asdict(window))
    assert nest_size_of(alone) == (100, 90)
    assert alone == window and hash(alone) == hash(window) and repr(alone) == repr(window) and asdict(alone) == asdict(window)
    assert "whole_nest" not in {field.name for field in fields(RunConfig)}


#: Where a configuration gets another size and the nest is not named: idealised cases and gates, none with a storm nest in pieces.
FREE = ("gpuwm/verify/", "tilestream/test_")


def test_whoever_changes_a_size_says_the_nest():
    """``piece_of`` for a window or slab, ``whole_nest=None`` for another nest."""
    silent = []
    for path in sorted([*(ROOT / "gpuwm").rglob("*.py"), *(ROOT / "tilestream").rglob("*.py")]):
        name, text = path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8")
        if "replace" not in text or name.startswith(FREE):
            continue
        for node in ast.walk(ast.parse(text)):
            called = getattr(node, "func", None)
            if isinstance(node, ast.Call) and getattr(called, "attr", getattr(called, "id", "")).endswith("replace"):
                given = {word.arg for word in node.keywords}
                if given & {"nx", "ny"} and "whole_nest" not in given:
                    silent.append(f"{name}:{node.lineno}")
    assert not silent
