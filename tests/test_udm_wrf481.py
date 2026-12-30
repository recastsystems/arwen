"""UDM as WRF 4.8.1 has it, word for word against module_mp_udm.F's own Fortran.

tests/data/oracles/udm481: 128 columns of 40 levels, three steps
(tools/udm_wrf471_oracle/columns.py make) and what WRF 4.8.1's module,
unmodified, gives for them (build_columns.sh: GNU 15.2, -O2 -fno-fast-math
-ffp-contract=off -fno-tree-vectorize).
"""
import gzip
import json
from pathlib import Path

import pytest
from conftest import requires_gpu

DATA = Path(__file__).resolve().parent / "data/oracles/udm481"


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("version, different", (("wrf_481", 0), ("wrf_480", 240)))
def test_udm_481_is_wrf_481_and_480_is_not(tmp_path, version, different):
    """The words that move are rain and its number, in traces under 1e-15 kg/kg."""
    from gpuwm.numerics import is_strict
    if not is_strict():
        pytest.skip("the word comparison needs GPUWM_NUMERICS=strict")
    from tools.udm_wrf471_oracle import columns
    for name in ("columns.bin", "ref-4.8.1.bin"):
        (tmp_path / name).write_bytes(gzip.decompress((DATA / f"{name}.gz").read_bytes()))
    columns.compare(tmp_path / "columns.bin", tmp_path / "ref-4.8.1.bin", tmp_path / "receipt.json", version)
    got = json.loads((tmp_path / "receipt.json").read_text())
    assert (got["words"], got["different"]) == (187776, different)
