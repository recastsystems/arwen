"""Every switch that is asked with a window's own size, held against what the whole domain answers.

A domain in tiles or over several cards steps windows, and a fast part is asked with the size of the window. A part
that adds its terms in the order of the ordinary steps may be on in one and off in the other. A part with an order of
its own may not: a 260 x 260 x 64 nest in six tiles differed from the whole nest in 462 of 734 arrays that way.
"""
import ast
import pathlib
from dataclasses import replace

import pytest

from gpuwm.core import arwen_plus as ap
from test_les_gate_reason import _storm, automatic  # noqa: F401
from tilestream import harness

ROOT = pathlib.Path(__file__).resolve().parents[1]

SUITES = {
    "eddies, mp 18": dict(), "eddies, mp 8": dict(mp_physics=8), "eddies, mp 28": dict(mp_physics=28),
    "eddies, km 3": dict(km_opt=3),
    "mynn, mp 18": dict(bl_pbl_physics=5, km_opt=4, diff_opt=1),
    "mynn, mp 8": dict(mp_physics=8, bl_pbl_physics=5, km_opt=4, diff_opt=1),
    "mynn, mp 28": dict(mp_physics=28, bl_pbl_physics=5, km_opt=4, diff_opt=1),
    "shin-hong, mp 18": dict(bl_pbl_physics=11, km_opt=4, diff_opt=1),
}
VERTICAL = {"3/3": dict(v_mom_adv_order=3, v_sca_adv_order=3, zadvect_implicit=0),
            "5/5 implicit": dict(v_mom_adv_order=5, v_sca_adv_order=5, zadvect_implicit=1),
            "5/3": dict(v_mom_adv_order=5, v_sca_adv_order=3, zadvect_implicit=0)}
NESTS = [(260, 260), (405, 405), (480, 480), (700, 630), (3000, 700)]


def windows(cfg):
    """The window sizes of the plans for this domain: 2 to 16 tiles, the narrowest ones, slabs of 2 to 4 cards.

    Every window of a plan has one size, the tile with its halo. At the edge of the domain it moves inward."""
    halo = harness.halo_radius(cfg)
    cuts = [(x, y) for x in (1, 2, 3, 4) for y in (1, 2, 3, 4) if x * y > 1]
    tiles = [(-(-cfg.nx // x), -(-cfg.ny // y)) for x, y in cuts] + [(8, 64), (16, 16), (40, 40)]
    return sorted({(min(cfg.nx, tx + 2 * halo), min(cfg.ny, ty + 2 * halo)) for tx, ty in tiles})


def order(part, cfg):
    """True if ``part`` runs and adds its terms in an order of its own, not that of the ordinary steps."""
    ordered = ap.moist_part(part, cfg)
    if part != "ARWEN_PLUS_SCALARS":
        return bool(ap.on(part, cfg)) and not (ordered and cfg.use_theta_m)
    if not (ordered or ap.on(part, cfg)):
        return False
    if (cfg.v_mom_adv_order, cfg.v_sca_adv_order, cfg.zadvect_implicit) == (5, 5, 1):
        return not (ap.les_child(cfg) or ap.settled_aerosol_child(cfg))
    return not (ordered and cfg.v_sca_adv_order == 3 and not cfg.zadvect_implicit)


@pytest.mark.parametrize("asked", ["", "1"])
@pytest.mark.parametrize("theta", [0, 1])
@pytest.mark.parametrize("vertical", VERTICAL)
@pytest.mark.parametrize("suite", SUITES)
def test_no_window_adds_in_another_order_than_the_whole_nest(automatic, monkeypatch, suite, vertical, theta, asked):  # noqa: F811
    for nx, ny in NESTS:
        for own in (dict(), dict(diff_6th_slopeopt=1), dict(relax_zone=20, spec_bdy_width=21)):
            monkeypatch.setenv("ARWEN_PLUS", asked)
            with ap.offline_child_scope():
                cfg = _storm(nx=nx, ny=ny, use_theta_m=theta, **VERTICAL[vertical], **SUITES[suite], **own)
                try:
                    ap.settle_child(cfg)
                except ValueError:
                    assert asked                 # asked for by name, and refused by name
                    continue
                whole = {part: order(part, cfg) for part in ap.PARTS}
                other = {}
                for size in windows(cfg):
                    piece = harness.tile_config(cfg, *size)
                    for part in ap.PARTS:
                        if order(part, piece) != whole[part]:
                            other.setdefault(part, []).append(size)
                assert not other, ((nx, ny), own, whole, other)


#: Where the engine compares a horizontal size with a fixed number, and what hangs on the answer.
#: "order": a fast part goes on or off (the test above asks it).  "text": the whole domain and its windows run
#: different kernels, written to give the same words, which only a run on a card can show (tools/battery/release_proof.py).
#: "cut": only how one kernel is launched.  "price": memory estimates.  "whole": such a domain never runs in windows.
ASKED = {
    "gpuwm/core/les_fast.py:_storm_nest": "order",
    "gpuwm/core/les_fast.py:within_reach": "order",
    "gpuwm/core/les_fast.py:_diff6_candidate": "order",
    "gpuwm/core/les_child_memory.py:_diagnostic_storm": "price",
    "gpuwm/core/acoustic_columns.py:_mapped": "text",
    "gpuwm/core/acoustic_fusion.py:_mapped_uv.launch": "text",
    "gpuwm/core/acoustic_fusion.py:_mapped_uv.with_means": "text",
    "gpuwm/core/rk_stage_fused.py:_level_strips": "cut",
    "gpuwm/core/arwen_plus_mixing.py:_can_share_metrics": "cut",
    "gpuwm/core/lightning.py:launch_lightning": "whole",
    "gpuwm/core/gfs_v17_ocean_coupler.py:GfsV17OceanCoupler.__init__": "whole",
}
_PLAIN = (ast.Constant, ast.BinOp, ast.UnaryOp, ast.operator, ast.unaryop, ast.Name, ast.Load)


def _fixed(node, names):
    """The number a side of a comparison stands for, or None."""
    if not all(isinstance(part, _PLAIN) for part in ast.walk(node)):
        return None
    try:
        value = eval(compile(ast.Expression(node), "", "eval"), {"__builtins__": {}}, names)
    except NameError:
        return None
    return value if isinstance(value, (int, float)) else None


def _compared():
    """``file:function`` of every comparison of nx, ny, a product of them or the size of the nest with a fixed number.

    Eight cells or less is a stencil.  From 65535 rows and 2**30 cells on it is the reach of an index."""
    from gpuwm.core import les_fast
    limits = {name: getattr(les_fast, name) for name in ("LEAST_SIDE", "MOST_SIDE", "MOST_SHORT_SIDE", "MOST_SIDE_THOMPSON")}
    found = set()

    def walk(node, name, path):
        for child in ast.iter_child_nodes(node):
            own = f"{name}.{child.name}".lstrip(".") if isinstance(child, (ast.FunctionDef, ast.ClassDef)) else name
            if isinstance(child, ast.Compare):
                sides = [child.left, *child.comparators]
                values = [_fixed(side, limits) for side in sides]
                sized = any(getattr(part, "attr", getattr(part, "id", "")) in ("nx", "ny", "nest_size_of")
                            for side, value in zip(sides, values) if value is None for part in ast.walk(side))
                if sized and any(value is not None and 8 < value < 2**30 - 1 and value not in (65535, 65536)
                                 for value in values):
                    found.add(f"{path}:{own}")
            walk(child, own, path)

    for file in sorted((ROOT / "gpuwm" / "core").glob("*.py")):
        walk(ast.parse(file.read_text(encoding="utf-8")), "", f"gpuwm/core/{file.name}")
    return found


def test_the_streamed_sound_step_of_a_deep_nest_follows_the_window(automatic):  # noqa: F811
    """From 64 levels on the whole nest and every window take it alike."""
    from gpuwm.core import les_fast
    for nz in (64, 80, 128):
        with ap.offline_child_scope():
            cfg = _storm(nx=260, ny=260, nz=nz)
            ap.settle_child(cfg)
            asked = {size: les_fast.storm_operator(harness.tile_config(cfg, *size), "STREAM_COLUMNS")
                     for size in [(260, 260), *windows(cfg)]}
        assert min(min(size) for size in asked) < 48 and all(asked.values())


def test_every_fixed_size_is_on_the_list():
    """A new one says here what hangs on it, before a window can answer it differently."""
    assert _compared() == set(ASKED)
