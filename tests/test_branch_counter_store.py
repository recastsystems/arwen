"""The branch counter (tests/fast_form_branches.py) never writes into a kernel store that runs use.

THE BREAKAGE THIS PREVENTS (30 Dec 2026): a kernel with counters is stored under the hash of the text without them, so a
count into the usual store leaves slower kernels there, and every later run of that store loads them without a word.
"""
import pytest

import fast_form_branches as branches


@pytest.mark.parametrize("cupy, xdg, driver", [
    (None, None, None), (None, "xdg", "driver"), ("cupy", None, "driver"), ("cupy", "xdg", None),
    ("../usual/cupy", "xdg", "driver"), ("cupy", "../usual/xdg", "driver"), ("cupy", "xdg", "../usual/driver")])
def test_a_count_into_another_store_is_refused_before_anything_is_written(monkeypatch, tmp_path, cupy, xdg, driver):
    for name, value in (("CUPY_CACHE_DIR", cupy), ("XDG_CACHE_HOME", xdg), ("CUDA_CACHE_PATH", driver)):
        monkeypatch.delenv(name, raising=False)
        if value is not None:
            monkeypatch.setenv(name, str(tmp_path / "count" / value))
    with pytest.raises(SystemExit, match="store of their own"):
        branches.install(str(tmp_path / "count" / "sites"))
    assert not (tmp_path / "count").exists()


def test_a_count_with_its_own_store_is_let_in(monkeypatch, tmp_path):
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path / "cupy"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("CUDA_CACHE_PATH", str(tmp_path / "driver"))
    assert branches.own_store(str(tmp_path / "sites")) is None


def test_the_tools_own_count_passes_its_own_guard(monkeypatch, tmp_path):
    """The command without arguments starts pytest in children: each must get the three stores beside the site lists."""
    seen = []

    def child(command, env, **_):
        for name in ("CUPY_CACHE_DIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "GPUWM_BRANCHES_ROOT"):
            monkeypatch.setenv(name, env[name])
        seen.append(branches.own_store(env["GPUWM_BRANCHES_ROOT"]))
        raise KeyboardInterrupt     # the first child is enough: nothing is counted and no receipt is written

    for name in ("CUPY_CACHE_DIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH"):
        monkeypatch.setenv(name, str(tmp_path / "usual" / name))
    monkeypatch.setattr(branches, "RECEIPT", tmp_path / "receipt.json")
    monkeypatch.setattr("subprocess.run", child)
    with pytest.raises(KeyboardInterrupt):
        branches.main([])
    assert seen == [None] and not (tmp_path / "receipt.json").exists()
