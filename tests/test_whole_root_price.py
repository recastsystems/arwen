"""The price of an ordinary fast main domain kept whole against what the card held (root_tile_price.whole_estimate)."""
from __future__ import annotations

import pytest

from gpuwm.core import preflight as pf
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from tests.test_root_tile_price import CARDS, HRRR, MIB, RTE, _experiment, fast  # noqa: F401

DOMAIN = {**RTE, "num_soil_layers": 9}
SEVERE = {**HRRR, **DOMAIN, "mp_physics": 18, "aer_init_opt": 0, "wif_input_opt": 0, "aer_opt": 0}
THOMPSON = {**HRRR, **DOMAIN, "mp_physics": 8, "aer_init_opt": 0, "wif_input_opt": 0, "aer_opt": 0,
            "thompson_version": "wrf_461", "thompson_fork_snow_fall": "blend"}
MEMORY = {"RTX 5070 Ti": (16302, 15608), "RTX 5090": (32607, 30500)}

#: ``(name, card, suite, grid, card held)``, MiB, 29 Dec 2026, whole forecasts of the packed engine over radiation, a
#: frame and a checkpoint: the card's own reading less what it showed before the run (232 MiB on the RTX 5070 Ti), and on
#: the RTX 5090, which other programs used too, the pool's own 12,953 and 20,518 MiB with the priced part outside it.
READINGS = (
    ("HRRR suite", "RTX 5070 Ti", HRRR, (480, 416, 49), 11534),
    ("Thompson", "RTX 5070 Ti", THOMPSON, (598, 480, 49), 14251),
    ("Thompson, 450 x 369", "RTX 5070 Ti", THOMPSON, (450, 369, 49), 8258),
    ("severe suite", "RTX 5090", SEVERE, (480, 416, 49), 12953 + 1770),
    ("severe suite, 80 levels", "RTX 5090", SEVERE, (480, 416, 80), 20518 + 4611),
)


def _levels(suite, nz):
    return {**suite, "nz": nz, "eta_levels": [round(1.0 - (k / nz) ** 1.3, 5) for k in range(nz + 1)]}


def _price(tmp_path, card, suite, grid, **domain):
    nx, ny, nz = grid
    exp = _experiment(tmp_path, _levels(suite, nz), domain, (nx, ny, 3000.0))
    profile = pf.DeviceLocalMemoryProfile(*CARDS[card], compile_platform=("120", "13.4.92"))
    total, free = MEMORY[card]
    with mynn_pricing_memory(total_bytes=total * MIB, free_bytes=free * MIB):
        return pf.estimate_experiment(exp, profile=profile, allow_main_workspace=True)


@pytest.mark.parametrize("name, card, suite, grid, held", READINGS, ids=[f"{row[0]}, {row[1]}" for row in READINGS])
def test_a_whole_domain_is_priced_above_its_reading_and_not_far(tmp_path, fast, name, card, suite, grid, held):  # noqa: F811
    # Breakage: the general envelope counted every slot beside the others, 16,932 MiB for the severe suite at 480 x 416
    # x 49 on a 16 GB card and 21,254 for Thompson at 598 x 480, and cut domains that fit into tiles.
    priced = _price(tmp_path, card, suite, grid)
    assert type(priced).__name__ == "WholeRootEstimate"
    without_frame = priced.peak_envelope_bytes - priced.history_snapshot_bytes
    assert held <= priced.peak_envelope_bytes / MIB
    assert without_frame / MIB <= 1.13 * held
    assert str(priced.peak_envelope_bytes) in priced.peak_envelope_terms()


def test_a_domain_of_ordinary_size_stays_whole_on_a_16_gb_card(tmp_path, fast):  # noqa: F811
    for suite, grid in ((SEVERE, (480, 416, 49)), (THOMPSON, (598, 480, 49)), (HRRR, (480, 416, 49))):
        priced = _price(tmp_path, "RTX 5070 Ti", suite, grid)
        assert priced.peak_envelope_bytes - priced.history_snapshot_bytes < 15096 * MIB


def test_a_wider_walk_is_in_the_price(tmp_path, fast):  # noqa: F811
    profile = pf.DeviceLocalMemoryProfile(*CARDS["RTX 5070 Ti"], compile_platform=("120", "13.4.92"))
    exp = _experiment(tmp_path, _levels(HRRR, 49), {}, (480, 416, 3000.0))
    prices = []
    for width in (15360, 32768, 65536):
        with pf.required_mynn_pricing(exp, width):
            prices.append(pf.estimate_experiment(exp, profile=profile, allow_main_workspace=True).peak_envelope_bytes)
    assert prices == sorted(prices) and len(set(prices)) == 3


def test_other_domains_keep_the_general_estimate(tmp_path, fast, monkeypatch):  # noqa: F811
    assert type(_price(tmp_path, "RTX 5070 Ti", {**THOMPSON, "mp_physics": 10}, (480, 416, 49))).__name__ != "WholeRootEstimate"
    monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    assert type(_price(tmp_path, "RTX 5070 Ti", HRRR, (480, 416, 49))).__name__ != "WholeRootEstimate"
