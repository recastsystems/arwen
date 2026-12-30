"""NTU as WRF 4.8.1 has it, word for word against module_mp_ntu.F's own Fortran.

tests/data/oracles/ntu481: three column batches (40 levels, 8 columns, 3 or
fewer steps) and what WRF 4.8.1's module, unmodified, gives for them, with
REFL_10CM and the effective radii beside (tools/ntu_wrf471_oracle/
build_columns_481.sh: GNU 15.2, -O2 -fno-fast-math -ffp-contract=off
-fno-tree-vectorize).  The batches A and B are not kept: A agrees in every
word, B in all but 57 of 267,968, from one last bit that 4.8.0 has too.
"""
import gzip
from pathlib import Path

import pytest
from conftest import requires_gpu
from gpuwm.wrf_exact import ENABLED as WRF_EXACT

DATA = Path(__file__).resolve().parent / "data/oracles/ntu481"


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("batch", "CDE")
def test_ntu_481_is_wrf_481_and_480_has_no_echo(tmp_path, batch):
    """The echo and the radii are what v4.8.1 adds: in these columns the forecast's own words are v4.8.0's."""
    if not WRF_EXACT:   # NTU is compiled without contraction in that process only (gpuwm.core.ntu.compile_options)
        pytest.skip("the word comparison needs GPUWM_WRF_EXACT=1")
    from tools.ntu_wrf471_oracle import columns
    for name in (f"ntu_batch_{batch}.bin", f"{batch}.bin", f"{batch}.bin.echo"):
        (tmp_path / name).write_bytes(gzip.decompress((DATA / f"{name}.gz").read_bytes()))

    got = columns.forecast(tmp_path / f"ntu_batch_{batch}.bin", "wrf_481")
    want = columns.reference(tmp_path / f"{batch}.bin", list(got), got, "wrf_481")
    rows = columns.compare(got, want)
    assert sum(r["words"] for r in rows.values()) == 22864
    assert {k: r["different"] for k, r in rows.items() if r["different"]} == {}
    assert any(k.endswith("REFL_10CM") and r["largest_value"] > 20 for k, r in rows.items())
    older = columns.forecast(tmp_path / f"ntu_batch_{batch}.bin", "wrf_480")
    assert not any(r["different"] for r in columns.compare(older, want).values())
    assert not any(k.split(".")[1] in columns.ECHO for k in older)


@pytest.mark.gpu
@requires_gpu
def test_the_older_generation_refuses_an_echo(tmp_path, monkeypatch):
    from tools.ntu_wrf471_oracle import columns
    path = tmp_path / "ntu_batch_C.bin"
    path.write_bytes(gzip.decompress((DATA / "ntu_batch_C.bin.gz").read_bytes()))
    from gpuwm.core import ntu
    launch = ntu.launch
    monkeypatch.setattr(ntu, "launch", lambda fields, *a, **kw: launch(fields, *a, **kw | {"refl": fields["w"][:-1]}))
    with pytest.raises(ValueError, match="from wrf_481 on"):
        columns.forecast(path, "wrf_480")
