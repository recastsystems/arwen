"""A run reads the URBPARM tables its urban_table_dir names."""
import pytest

from gpuwm import tables
from gpuwm.core.urban_tables import (load_urban_params, ucm_canopy_heights,
                                     urban_table_path)


@pytest.mark.parametrize("lcz", [0, 1])
def test_an_edited_urban_table_is_admitted(tmp_path, lcz):
    """BREAKAGE PREVENTED.  `gpuwm run` with urban_table_dir naming an edited
    URBPARM table stopped before the run with "corrupt physics table,
    identity mismatch": the table check held the user's file to the bundled
    file's SHA-256, so only a copy of the bundled table was ever accepted."""
    bundled = urban_table_path(lcz)
    lines = bundled.read_text().splitlines()
    row = next(n for n, line in enumerate(lines) if line.startswith("FRC_URB:"))
    values = lines[row].split(":", 1)[1].split("#")[0].split(",")
    lines[row] = "FRC_URB: " + ",".join(["0.5"] * len(values))
    (tmp_path / bundled.name).write_text("\n".join(lines) + "\n")
    cfg = {"sf_urban_physics": 1, "use_wudapt_lcz": lcz,
           "urban_table_dir": str(tmp_path)}
    report = tables.ensure(cfg, fetch=False)
    assert tmp_path / bundled.name in [item.path for item in report.present]
    params = load_urban_params(1, lcz, tbl_dir=tmp_path, verify_sha256=False)
    assert set(params.FRC_URB_TBL.tolist()) == {0.5}
    # The plan's first-level height check reads the same table, earlier.
    assert (ucm_canopy_heights(lcz, tbl_dir=str(tmp_path))
            == ucm_canopy_heights(lcz))


def test_a_missing_urban_table_is_still_named(tmp_path):
    with pytest.raises(tables.MissingTableAssets, match="URBPARM.TBL"):
        tables.ensure({"sf_urban_physics": 1, "urban_table_dir": str(tmp_path)},
                      fetch=False)
