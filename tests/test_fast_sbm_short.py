"""Collisions, condensation and activation of the spectral bins in 32 bit, the default (kernels/fast_sbm_*_short.cuh)."""
import re

import numpy as np
import pytest

from gpuwm import fp32
from gpuwm.core import fast_sbm_cuda as sbm
from gpuwm.core.fast_sbm_condense import bin_numbers
from tests.fast_form_columns import faults, nudge
from tests.test_fast_sbm_cells import DIMS, NX, NY, NZ, storm


@pytest.fixture(autouse=True)
def a_default_run(monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    for name in (fp32.ENV, fp32.KEEP_ENV): monkeypatch.delenv(name, raising=False)


def forget():
    for kept in (sbm.module, sbm.fixed_numbers, sbm.short_numbers, bin_numbers): kept.cache_clear()


def test_a_default_run_takes_them_and_each_way_back_to_64_bits(monkeypatch):
    monkeypatch.setattr(sbm, "by_cells", lambda: True)
    monkeypatch.setattr("gpuwm.fp32.active", lambda: True)
    assert sbm.in_32_bits()
    monkeypatch.setenv(fp32.KEEP_ENV, "fast_sbm")
    assert not sbm.in_32_bits()
    monkeypatch.delenv(fp32.KEEP_ENV)
    monkeypatch.setattr("gpuwm.fp32.active", lambda: False)
    assert not sbm.in_32_bits()
    monkeypatch.setattr("gpuwm.fp32.active", lambda: True)
    monkeypatch.setattr(sbm, "by_cells", lambda: False)          # strict numerics
    assert not sbm.in_32_bits()


def test_the_64_bit_form_is_the_text_it_was_before(monkeypatch):
    monkeypatch.setattr(sbm, "by_cells", lambda: True)
    monkeypatch.setattr("gpuwm.fp32.active", lambda: True)
    monkeypatch.setenv(fp32.KEEP_ENV, "fast_sbm")
    plain, oracle = sbm.module_source(), sbm.module_source(oracle=True)
    assert "short" not in "".join(re.findall(r"\w*(?:cond|nucl|collide)_short\w*|\w*SHORT\w*", plain)).lower()      # tools/kernel_pack_sources.json holds its digest
    monkeypatch.delenv(fp32.KEEP_ENV)
    short = sbm.module_source()
    assert sbm.module_source(oracle=True) == oracle and "cond_short_build" in short
    entries = lambda text: set(re.findall(r'^extern "C" __global__ void (\w+)\(', text, re.MULTILINE))
    assert entries(short) - entries(plain) == {"fsbm_short_fill_f32", "fsbm_collide_short_f32", "fsbm_collide_left_f32"}


#: The bins of one kind of water, by their place in ``chem`` (0 is the vapour).
KINDS = {"drops": (1, 34), "snow": (34, 67), "graupel": (67, 100), "nuclei": (100, 143)}


def colder(fields, by):
    """The same columns ``by`` K colder, as close to saturation as before: cloud base and activation below the melting point."""
    vapour = lambda t: .622 * (es := 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))) / (fields["p"] - es)
    warm = fields["th"] * fields["pii"]
    for name in ("qv", "qv_old"): fields[name][:] *= vapour(warm - by) / vapour(warm)
    for name in ("th", "th_old"): fields[name][:] -= by / fields["pii"]
    fields["rho"][:] = fields["p"] / (287. * (warm - by))
    return fields


@pytest.mark.parametrize("seed, by", [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 30), (8, 40)])
def test_the_32_bit_forms_do_what_one_bit_in_the_start_does(monkeypatch, seed, by):
    """Collisions, condensation and activation in 32 bits against 64 on storm columns, beside the 64-bit form with one bit of each
    temperature moved; and the water of a column stays."""
    cp = pytest.importorskip("cupy")
    from gpuwm.local_gpu import no_local_gpu
    from gpuwm.numerics import is_strict
    if no_local_gpu(): pytest.skip("needs a card")
    if is_strict(): pytest.skip("strict numerics keep 64 bit")
    start, results = colder(storm(seed), by), {}
    for form, word in (("64", "fast_sbm"), ("nudged", "fast_sbm"), ("32", "")):
        monkeypatch.setenv(fp32.KEEP_ENV, word); forget()
        assert sbm.in_32_bits() is (word == "")
        fields = {name: cp.array(start[name], order="F") for name in sbm.STATE_FIELDS}
        if form == "nudged": nudge(fields["th"], np.random.default_rng(seed))
        kept = {}

        def scratch(shape, name, dtype):
            kept[name] = cp.empty(shape, dtype)
            return kept[name]

        try: sbm.launch(5, 10., 1000., 1000., DIMS, fields, scratch, masses=False)
        except RuntimeError: pass      # some of these made-up columns heat by more than the scheme allows
        results[form] = {name: cp.asnumpy(a) for name, a in fields.items()}, cp.asnumpy(kept["fsbm_status"])
    monkeypatch.undo(); forget()
    stops = {form: stop for form, (_, stop) in results.items()}
    fine = np.logical_and.reduce([stop == 0 for stop in stops.values()]).reshape(NY, NX)
    assert ((stops["64"] == 0) != (stops["32"] == 0)).sum() <= 2 + 2 * ((stops["64"] == 0) != (stops["nudged"] == 0)).sum()
    if fine.mean() < .2: pytest.skip("the scheme refuses most of these columns in 64 bits too")
    column = lambda v: np.ascontiguousarray(v.transpose({2: (1, 0), 3: (2, 0, 1), 4: (2, 0, 1, 3)}[v.ndim])[1:NY + 1, 1:NX + 1][fine]).astype(np.float64)
    fields = {}
    for form, (v, _) in results.items():
        chem = column(v["chem"])[:, :NZ]
        fields[form] = {"th": column(v["th"])[:, :NZ].T[..., None], "qv": column(v["qv"])[:, :NZ].T[..., None], "rain": column(v["rainnc"])[None, :, None],
                        **{kind: chem[..., a:b].sum(-1).T[..., None] for kind, (a, b) in KINDS.items()}}
    said = faults(fields["64"], fields["32"], fields["nudged"], size=2e-5, shift=2e-6)
    assert not said, "\n".join(said)
    weight = column(start["rho"])[:, :NZ] * column(start["dz8w"])[:, :NZ]
    water = lambda v: (weight * (column(v["qv"])[:, :NZ] + column(v["chem"])[:, :NZ, 1:100].sum(-1))).sum(1) + column(v["rainnc"])
    before, after = water(results["64"][0]), water(results["32"][0])
    assert abs(after - before).max() / before.max() < 1e-6
