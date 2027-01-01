"""The source referee must preserve every row and use its declared regimes."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases
from run_oracle import read_oracle_csv, OUTPUT_FIELDS, SURFACE_FIELDS


def test_warm_rain_column_stays_above_freezing():
    state, env = cases.build_case(cases.MODE_BY_LABEL['mp18-default'], regimes=('warm',))
    assert np.min(state['theta'] * env['exner']) > np.float32(273.15)
    for name in ('qi', 'qs', 'qg', 'qh'):
        assert not state[name].any()


def csv_row(step, ix, k):
    return f'wrf,{step},{ix},{k},' + ','.join(['3F800001'] * 33) + '\n'


def write_csv(path, rows):
    path.write_text('engine,step,ix,k,' + ','.join((*OUTPUT_FIELDS, *SURFACE_FIELDS)) + '\n' + rows)


def test_hex_images_and_each_step_are_preserved(tmp_path):
    path = tmp_path / 'oracle.csv'
    write_csv(path, csv_row(1, 1, 1) + csv_row(2, 1, 1))
    result = read_oracle_csv(path, 1, 1, 2)
    assert result['qzh'].shape == (2, 1, 1)
    assert result['qzh'].view(np.uint32).tolist() == [[[0x3F800001]], [[0x3F800001]]]
    assert result['hailnc'].shape == (2, 1)


@pytest.mark.parametrize('rows, message', [
    ('', 'incomplete'),
    (csv_row(1, 1, 1) + csv_row(1, 1, 1), 'duplicate'),
    (csv_row(1, 2, 1), 'invalid'),
])
def test_bad_oracle_rows_refuse(tmp_path, rows, message):
    path = tmp_path / 'oracle.csv'
    write_csv(path, rows)
    with pytest.raises(ValueError, match=message):
        read_oracle_csv(path, 1, 1, 1)


def test_stock_referee_requires_matching_source_and_executable(tmp_path):
    import hashlib
    import run_oracle

    exe = tmp_path / "nssl2_variant_column"
    exe.write_bytes(b"build of stock 4.7.1")
    digest = hashlib.sha256(exe.read_bytes()).hexdigest()
    source = "29f42e76fbeca027a3ffb2ac805b148aaa1425c7f99ed1d8f19a90ebc1d015f8"
    manifest = exe.with_suffix(".stock")
    assert run_oracle.stock_receipt(exe) == {}
    manifest.write_text(f"4.7.1 {source} {digest}\n")
    assert run_oracle.stock_receipt(exe) == {
        "wrf_version": "4.7.1", "source_sha256": source, "executable_sha256": digest}
    manifest.write_text(f"4.6.1 {source} {digest}\n")
    with pytest.raises(ValueError, match="source"):
        run_oracle.stock_receipt(exe)
    manifest.write_text(f"4.7.1 {source} {digest}\n")
    exe.write_bytes(b"a different build")
    with pytest.raises(ValueError, match="executable"):
        run_oracle.stock_receipt(exe)


def test_stock_columns_refuse_overrides_left_in_a_work_directory(tmp_path):
    import run_oracle

    work = tmp_path / "columns" / "work"
    work.mkdir(parents=True)
    overrides = work / "namelist.input"
    content = "&nssl_mp_params iqvsopt=0 /\n"
    overrides.write_text(content)
    with pytest.raises(ValueError, match="nonempty namelist"):
        run_oracle.run_mode(tmp_path / "exe", work.parent,
                            cases.MODE_BY_LABEL["mp18-default"], 1, 6.0, 2)
    assert overrides.read_text() == content
