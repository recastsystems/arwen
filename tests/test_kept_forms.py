"""A kernel's text is formed once in a process and once on a machine, and is the text it was."""
import hashlib
import threading

import pytest

from gpuwm import cold_saturation, fp32, fp32_source, fp32_source_cache as cache, kernel_plan

UNIT = 'extern "C" __global__ void f(double x, double *a) { a[0] = x + 1.0; }'


@pytest.fixture
def forms(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_directory", lambda: tmp_path)
    monkeypatch.setattr(fp32, "active", lambda: True)
    monkeypatch.setattr(fp32, "_plain", lambda: True)
    monkeypatch.setenv(fp32.ENV, fp32.EVERY_UNIT)

    def fresh():
        for name in ("_CACHE", "_GIVEN", "_REPORT", "_FORMED"):
            monkeypatch.setattr(fp32, name, {})
    fresh()
    fresh.folder = tmp_path
    return fresh


def _records():
    return dict(fp32._REPORT), dict(fp32._GIVEN)


def test_a_later_process_has_the_same_text_report_and_way_back(forms, monkeypatch):
    text, records = fp32.source_for(UNIT, ("-DA=1",)), _records()
    assert text != UNIT and records[0] and records[1]
    forms()
    monkeypatch.setattr(fp32, "_passed", lambda *a: pytest.fail("the text was formed again"))
    assert fp32.source_for(UNIT, ("-DA=1",)) == text and _records() == records
    assert fp32.source_for(UNIT, ("-DA=1",)) is fp32.source_for(UNIT, ("-DA=1",))


def test_another_state_option_or_pass_is_another_text(forms, monkeypatch, tmp_path):
    fp32.source_for(UNIT)
    asked = []
    passed = fp32._passed
    monkeypatch.setattr(fp32, "_passed", lambda *a: asked.append(a) or passed(*a))
    fp32.source_for(UNIT)
    assert not asked
    fp32.source_for(UNIT, ("-DB=2",))
    monkeypatch.setattr(fp32, "active", lambda: False)
    assert fp32.source_for(UNIT) == UNIT
    assert len(asked) == 2
    monkeypatch.setattr(fp32, "active", lambda: True)
    forms()
    changed = tmp_path / "loop_exits.py"
    changed.write_text("# another pass\n")
    monkeypatch.setattr(cache, "_passes", lambda: {"loop_exits.py": hashlib.sha256(changed.read_bytes()).hexdigest()})
    fp32.source_for(UNIT)
    assert len(asked) == 3


def test_a_damaged_entry_is_formed_again(forms):
    text = fp32.source_for(UNIT)
    entry, = forms.folder.glob("*.formed")
    whole = entry.read_bytes()
    for damage in (b"", whole[:-4], whole[:-6] + b"zzzzzz"):
        entry.write_bytes(damage)
        forms()
        assert fp32.source_for(UNIT) == text and entry.read_bytes() == whole


def test_a_text_left_as_written_is_given_back_itself(forms):
    plain = "// no kernel here, and long enough to be a text of its own"
    for _run in (1, 2):
        forms()
        for _call in (1, 2):
            again = "".join(list(plain))                    # equal, and another object
            assert again is not plain and fp32.source_for(again) is again


def test_a_text_with_a_header_from_a_folder_is_not_kept(forms):
    header = forms.folder / "a.h"
    source, options = '#include "a.h"\n' + UNIT, ("-I", str(forms.folder))
    header.write_text("#define INNER 1\n")
    first = fp32.source_for(source, options)
    assert not list(forms.folder.glob("*.formed"))
    header.write_text("#define INNER 2\n")
    forms()
    assert fp32.source_for(source, options) != first


def test_a_text_left_as_written_says_so_in_every_run(forms, monkeypatch):
    said = []
    from gpuwm.core import regional_speed
    monkeypatch.setattr(regional_speed, "note_slow_path", lambda *a: said.append(a))

    def refuse(*_):
        raise ValueError("cannot be read")
    monkeypatch.setattr(cache, "rewrite", refuse)
    for run in (1, 2):
        forms()
        assert fp32.source_for(UNIT) == UNIT and len(said) == run
    assert not list(forms.folder.glob("*.formed"))


def test_a_refused_text_goes_back_to_its_source_here_and_in_the_next_run(forms):
    error = type("CompileException", (Exception,), {})("x: error: no such thing")
    for _run in (1, 2):
        forms()
        text = fp32.source_for(UNIT)
        assert text != UNIT
        assert fp32.as_written(text, error) == UNIT
        assert fp32.source_for(UNIT) == UNIT           # not the refused text again
        assert [row.get("tricks_left") for row in fp32._REPORT.values()] == [["f"]]


def test_a_lowered_text_is_kept_and_a_refusal_is_raised_every_time(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_directory", lambda: tmp_path)
    made = []

    def form(text):
        made.append(text)
        if "bad" in text:
            raise ValueError("bad text")
        return text.upper()
    assert [cache.lowered("k", "abc", (cache,), form) for _ in range(2)] == ["ABC"] * 2 and made == ["abc"]
    assert cache.lowered("other", "abc", (cache,), str.title) == "Abc"
    assert cache.lowered("k", "abc", (cache, fp32_source), form) == "ABC" and len(made) == 2
    for _ in range(2):
        with pytest.raises(ValueError, match="bad text"):
            cache.lowered("k", "bad", (cache,), form)
    monkeypatch.setattr(cache, "_directory", lambda: None)
    assert cache.lowered("k", "abc", (cache,), form) == "ABC" and len(made) == 5


def test_a_constant_is_found_by_its_digits_as_by_its_value():
    from fractions import Fraction
    values, digits = cold_saturation._constants()
    for value in values:
        for spelled in (repr(float(value)), "%.17e" % float(value)):
            if Fraction(spelled) == value:
                assert cold_saturation._digits(spelled) in digits, spelled


def test_the_helpers_of_a_start_take_turns_where_python_has_one_lock():
    turns, inside, most, lock = kernel_plan._Turns(2), 0, 0, threading.Lock()
    turns._slots = threading.BoundedSemaphore(2)

    def job():
        nonlocal inside, most
        with turns, turns:                              # one thread may take its turn twice
            with lock:
                inside += 1
                most = max(most, inside)
            threading.Event().wait(0.01)
            with lock:
                inside -= 1
    threads = [threading.Thread(target=job) for _ in range(12)]
    [t.start() for t in threads]
    [t.join(20) for t in threads]
    assert most == 2 and inside == 0 and not any(t.is_alive() for t in threads)
