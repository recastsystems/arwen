"""3.0.11: the NCEP suite doors stop by name: their programs are not in this release."""
import pytest


@pytest.mark.parametrize("module", ["hiresw", "sref"])
def test_the_ncep_suite_door_stops_with_its_reason(module, capsys):
    import importlib

    door = importlib.import_module(f"gpuwm.ncep_suite.{module}")
    assert door.main(["post", "--run", "x"]) == 2
    said = capsys.readouterr().err
    assert "not in gpuwm 3.0.11" in said
    assert "rw_href" in said and "rw_ncep_products" in said


def test_no_ncep_suite_program_is_bundled():
    from gpuwm.bridge_assets import BUNDLED_ARTIFACTS

    names = {artifact.name for artifact in BUNDLED_ARTIFACTS}
    assert not names & {"rw_rrfs_upp", "rw_ncep_products", "rw_href"}
