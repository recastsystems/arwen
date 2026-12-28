"""Cross-process source reuse has to be byte- and report-exact."""
from gpuwm import fp32_source as src, fp32_source_cache as cache

SOURCE = 'extern "C" __global__ void f(double x, double *a) { a[0] = x + 1.0; }'


def test_cache_hit_has_the_complete_report(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_directory", lambda: tmp_path)
    expected = src.rewrite_report(SOURCE)
    assert cache.rewrite(SOURCE, ()) == expected

    def must_hit(*args):
        raise AssertionError("repeated the source pass")

    monkeypatch.setattr(src, "rewrite_report", must_hit)
    assert cache.rewrite(SOURCE, ()) == expected


def test_cache_rechecks_nested_headers_and_implementation(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_directory", lambda: tmp_path)
    source = '#include "a.h"\n' + SOURCE
    (tmp_path / "a.h").write_text('#include "b.h"\n')
    header = tmp_path / "b.h"
    options = ("-I", str(tmp_path))
    header.write_text("#define INNER 1\n")
    first = cache.rewrite(source, options)
    header.write_text("#define INNER 2\n")
    second = cache.rewrite(source, options)
    assert first != second == src.rewrite_report(source, options)
    monkeypatch.setattr(src, "__file__", str(header))
    assert second == cache.rewrite(source, options)
    assert len(list(tmp_path.glob("*.source"))) == 3


def test_damaged_source_and_report_are_rebuilt(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_directory", lambda: tmp_path)
    expected = cache.rewrite(SOURCE, ())
    entry, = tmp_path.glob("*.source")
    original = entry.read_bytes()
    for damage in (original[:-3], original[:-5] + b"aaaaa", b""):
        entry.write_bytes(damage)
        assert cache.rewrite(SOURCE, ()) == expected
        assert entry.read_bytes() == original


def test_in_memory_mode_and_unchanged_sources(tmp_path, monkeypatch):
    monkeypatch.setenv("CUPY_CACHE_IN_MEMORY", "1")
    assert cache._directory() is None
    assert cache.rewrite(SOURCE, ()) == src.rewrite_report(SOURCE)
    monkeypatch.setattr(cache, "_directory", lambda: tmp_path)
    text = "// no code"
    assert cache.rewrite(text, ())[0] is text
    assert not list(tmp_path.iterdir())


def test_failed_storage_is_not_a_compilation_failure(tmp_path, monkeypatch):
    wrong = tmp_path / "file"
    wrong.write_text("not a folder")
    monkeypatch.setattr(cache, "_directory", lambda: wrong)
    assert cache.rewrite(SOURCE, ()) == src.rewrite_report(SOURCE)
    assert wrong.read_text() == "not a folder"


def test_process_specific_diagnostic_order_stays_local(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_directory", lambda: tmp_path)
    source = """
    struct P { double x; };
    struct Q { double x; };
    extern "C" __global__ void f(P p, Q q, double *a) { a[0] = p.x + q.x; }
    """
    result = cache.rewrite(source, ())
    assert set(result[1]["w64_structs"]) == {"P", "Q"}
    assert not list(tmp_path.iterdir())
