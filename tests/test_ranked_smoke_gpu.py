"""The release gate uses real per-rank kernels, source decode and disk I/O."""
import pytest


def test_two_thread_ranks_smoke_seam_radiation_history_restart(tmp_path):
    cp = pytest.importorskip('cupy')
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip('requires one CUDA card; two ranks share it')
    from tilestream.ranks_smoke_gate import run
    result = run(nsteps=20, devices=[0], directory=tmp_path)
    assert result['completed_steps'] == 20
    assert result['resident_fires']['radiation'] >= 2
    assert result['state_differing'] == result['history_differing'] == []
    assert result['restart_roundtrip'] and result['smoke_processes']['history_disk_roundtrip']
    assert all(v > 0 for v in result['smoke_processes']['seam_emission_ug_m2'])
    assert all(result['source_receipts'])
    prepared = result['prepared_store']
    assert prepared['status'] == 'LOADED' and prepared['slabs'] > 1
    assert prepared['initial_carriers_word_identical']
    assert not prepared['missing']
    assert 'chemdiag_fire_ebu' in prepared['chem_carriers']
    assert 'chem_smoke' in prepared['chem_carriers']


@pytest.mark.parametrize("name", ["dust", "dust-cumulus", "gocart", "cams-aq", "sulfur"])
def test_two_thread_ranks_run_the_sets_on_both_sides_of_the_seam(tmp_path, name):
    cp = pytest.importorskip('cupy')
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip('requires one CUDA card; two ranks share it')
    from tilestream.ranks_chem_gate import run
    result = run(name, nsteps=20, devices=[0], directory=tmp_path)
    assert result['completed_steps'] == 20
    assert result['resident_fires']['radiation'] >= 2
    assert result['state_differing'] == result['history_differing'] == []
    assert result['restart_roundtrip'] and result['smoke_processes']['history_disk_roundtrip']
    rows = result['smoke_processes']['ledger']['rows']
    if name == "cams-aq":
        assert rows["o3"]["deposited_kg"] < 0 and rows["so2"]["emitted_kg"] > 0
    else:
        assert all(v > 0 for v in result['smoke_processes']['seam_emission_kg_m2'])
    if name == "sulfur":
        assert rows["dms"]["chemistry_kg"] < 0 < rows["sulf"]["chemistry_kg"]
    if name == "gocart":
        assert rows["bc1"]["chemistry_kg"] < 0 < rows["bc2"]["chemistry_kg"]
    assert result['prepared_store']['initial_carriers_word_identical']
    if name == "dust-cumulus":      # with nothing rained out the storms would have moved no dust
        assert all(row['scavenged_kg'] < 0 for row in rows.values())
