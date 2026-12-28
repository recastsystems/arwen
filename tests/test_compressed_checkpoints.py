"""Checkpoints are written compressed, on every core, and read back bit for bit."""

import io
import zipfile

import numpy as np
import pytest

from gpuwm.io import parallel_npz, restart


def _payload():
    rng = np.random.default_rng(7)
    condensate = np.zeros((40, 64, 64), dtype=np.float32)
    condensate[3:9, 10:20, 10:20] = rng.random((6, 10, 10), dtype=np.float32)
    wind = rng.standard_normal((41, 64, 64)).astype(np.float32)
    return {
        "header": np.array('{"t": 1}'), "qv/zero": np.zeros((40, 64, 64), dtype=np.float32), "qr": condensate,
        "w": wind, "part": np.concatenate([np.zeros((30, 64, 64), np.float32), wind[:20]]), "noise": np.frombuffer(rng.bytes(300_000), dtype=np.uint8),
        "nan": np.array([np.nan, -0.0, np.inf, 1e-42], dtype=np.float32), "empty": np.zeros((0, 3), dtype=np.float32),
        "fortran": np.asfortranarray(rng.random((30, 20))), "scalar": np.float64(3.5), "flags": np.array([True, False]),
    }


@pytest.mark.parametrize("workers", (1, 8))
def test_the_arrays_read_back_bit_for_bit(tmp_path, workers):
    payload = _payload()
    payload["long"] = np.zeros((9, 512, 512), dtype=np.float32)           # packed in several pieces
    path = tmp_path / "c.npz"
    size = parallel_npz.write_compressed_npz(path, payload, workers=workers)
    assert size == path.stat().st_size
    with np.load(path, allow_pickle=False) as back:
        assert list(back.files) == list(payload)
        for name, value in payload.items():
            got, want = back[name], np.asarray(value)
            assert got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes(), name
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        method = {info.filename: info.compress_type for info in archive.infolist()}
    # Zeros and condensate go; a member that would hardly shrink is stored and reads back at full speed.
    assert method["qv/zero.npy"] == method["qr.npy"] == method["part.npy"] == zipfile.ZIP_DEFLATED
    assert method["noise.npy"] == method["w.npy"] == zipfile.ZIP_STORED
    stored = io.BytesIO()
    np.savez(stored, **payload)
    assert size < 0.65 * stored.getbuffer().nbytes


def test_only_the_pieces_that_shrink_are_packed(tmp_path):
    """Winds keep nine tenths of their size and took most of the 43 processor seconds a 2.55 GB checkpoint cost."""
    rng = np.random.default_rng(5)
    wind = rng.standard_normal((4, 1024, 1024)).astype(np.float32)
    payload = {"w": wind, "part": np.concatenate([np.zeros((8, 1024, 1024), np.float32), wind])}
    size = parallel_npz.write_compressed_npz(tmp_path / "c.npz", payload, workers=4)
    # The zero two thirds of "part" are gone; the winds, there and in "w", are stored as they are.
    assert 2 * wind.nbytes < size < 2.05 * wind.nbytes
    with np.load(tmp_path / "c.npz") as back:
        assert all(back[name].tobytes() == value.tobytes() for name, value in payload.items())


def test_a_checkpoint_is_compressed_unless_its_bytes_are_compared(tmp_path, monkeypatch):
    for name in ("GPUWM_RESTART_ZIP_TOOL", "GPUWM_RESTART_COMPRESS"):
        monkeypatch.delenv(name, raising=False)
    from gpuwm import correct_mode

    monkeypatch.setattr(correct_mode, "STRICT", False)
    field = {"qc": np.zeros((50, 100, 100), dtype=np.float32)}
    path = restart._publish_restart_payload(tmp_path / "gpuwmrst_d01.npz", field)
    assert path.stat().st_size < 50_000
    assert not np.load(path)["qc"].any()
    monkeypatch.setattr(correct_mode, "STRICT", True)
    exact = restart._publish_restart_payload(tmp_path / "exact.npz", field)
    assert exact.stat().st_size > 2_000_000
    monkeypatch.setattr(correct_mode, "STRICT", False)
    monkeypatch.setenv("GPUWM_RESTART_COMPRESS", "0")
    assert not restart.compresses_checkpoints()


def test_a_write_that_fails_says_so(tmp_path):
    with pytest.raises(OSError):
        parallel_npz.write_compressed_npz(tmp_path / "no such folder" / "c.npz", {"a": np.zeros(1000)}, workers=2)
