"""The HRRR index subset selects what the configuration's preparation reads.

The native bridge reads HRRR's analyzed aerosol numbers (QNWFA/QNIFA,
indexed PMTF/PMTC) when a file carries them, and an mp=28 domain asking
for the analyzed aerosol needs them.  The subset selection was a fixed
561-record list without them, so a subset fetch for that configuration
handed the preparation a file that refused "missing QNIFA, QNWFA".
"""
from __future__ import annotations

from pathlib import Path

import pytest

from gpuwm.experiment import load_experiment
from gpuwm.fetch_bars import CERTIFIED_RECORD_BARS
from gpuwm.preparation_assets import (analyzed_aerosol_domains,
                                      analyzed_aerosol_fetch_hints)
from tools import download_hrrr_native_subset as subset

ROOT = Path(__file__).resolve().parents[1]


def _rows(*, aerosol: bool):
    rows = []
    names = subset.HYBRID_FIELDS + (subset.ANALYZED_AEROSOL_FIELDS if aerosol else ())
    for level in range(1, 51):
        for name in names:
            rows.append((name, f"{level} hybrid level"))
    rows += list(subset.SURFACE_FIELDS)
    return tuple(subset.IndexRow(sequence=index + 1, offset=index * 10,
                                 variable=variable, level=level,
                                 raw=f"{index + 1}:{index * 10}:d=2026100221:{variable}:{level}:anl:")
                 for index, (variable, level) in enumerate(rows))


def test_the_counts_and_the_certified_bars_agree():
    assert subset.atmosphere_record_count() == 561 == subset.ATMOSPHERE_RECORD_COUNT
    assert subset.atmosphere_record_count(analyzed_aerosol=True) == 661
    assert CERTIFIED_RECORD_BARS["hrrr-atmosphere-aerosol"] == 661
    plain = subset.atmosphere_selectors()
    aerosol = subset.atmosphere_selectors(analyzed_aerosol=True)
    assert len(plain) == 561 and len(aerosol) == 661
    assert "PMTF:1 hybrid level" in aerosol and "PMTC:50 hybrid level" in aerosol
    assert not any(selector.startswith("PMT") for selector in plain)


def test_the_selection_follows_the_preparation():
    rows = _rows(aerosol=True)
    assert len(subset._atmosphere_selection(rows)) == 561
    assert len(subset._atmosphere_selection(rows, analyzed_aerosol=True)) == 661
    with pytest.raises(subset.IndexInventoryError, match="PMTF"):
        subset._atmosphere_selection(_rows(aerosol=False), analyzed_aerosol=True)


def test_the_analyzed_aerosol_is_derived_from_the_configuration():
    gsd41 = load_experiment(ROOT / "configs/recipes/hrrr_v4_gsd41.toml")
    assert analyzed_aerosol_domains(gsd41) == (1,)
    assert analyzed_aerosol_fetch_hints(gsd41, {"source": "hrrr"}) == {
        "source": "hrrr", "analyzed_aerosol": True}
    # Another source's acquisition is not the HRRR subset.
    assert analyzed_aerosol_fetch_hints(gsd41, {"source": "gfs"}) == {"source": "gfs"}
    from dataclasses import replace

    plain = load_experiment(ROOT / "configs/recipes/hrrr_configuration_clock.toml")
    off = replace(plain, domains=tuple(
        replace(domain, run=replace(domain.run, use_rap_aero_icbc=False,
                                    mp28_aerosol_source="auto"))
        for domain in plain.domains))
    assert analyzed_aerosol_domains(off) == ()
    assert analyzed_aerosol_fetch_hints(off, {"source": "hrrr"}) == {"source": "hrrr"}


@pytest.mark.parametrize("asked", [{"mp28_aerosol_source": "analysis"},
                                   {"use_rap_aero_icbc": True}])
@pytest.mark.parametrize("scheme", (28, 29, 38))
def test_every_aerosol_aware_thompson_reads_the_source_aerosol(scheme, asked):
    """Schemes 29 and 38 were left out: HRRR came down without the pair and
    the preparation stopped with "missing QNIFA, QNWFA" after the download."""
    from dataclasses import replace

    from gpuwm.config import RunConfig, validate_aerosol_source_options
    from gpuwm.ingest.analyzed_numbers import (AEROSOL_NUMBER_FIELDS,
                                               metgrid_number_targets)
    from gpuwm.preparation_assets import experiment_aerosol_refusal

    base = load_experiment(ROOT / "configs/recipes/hrrr_configuration_clock.toml")
    run = RunConfig(nx=8, ny=8, nz=8, dx=3000.0, dy=3000.0, dt=6.0, ztop=10000.0, run_seconds=60.0,
                    moist=True, mp_physics=scheme, specified=True, **asked)
    validate_aerosol_source_options(run)
    assert set(AEROSOL_NUMBER_FIELDS) <= set(metgrid_number_targets(run))
    exp = replace(base, domains=tuple(replace(domain, run=run) for domain in base.domains))
    assert analyzed_aerosol_domains(exp) == tuple(d.grid_id for d in exp.domains)
    assert analyzed_aerosol_fetch_hints(exp, {"source": "hrrr"})["analyzed_aerosol"] is True
    assert "gfs has none" in experiment_aerosol_refusal(exp, "gfs")


def test_gpuwm_fetch_takes_the_flag():
    from gpuwm.cli import build_parser

    args = build_parser().parse_args(
        ["fetch", "--source", "hrrr", "--cycle", "2026-10-02T21",
         "--hours", "1", "--analyzed-aerosol", "--out", "x"])
    assert args.analyzed_aerosol is True
