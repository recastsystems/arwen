"""`--products quick` starts the renderer's quick lane, one command for each domain, and leaves a store whole."""

import argparse
import os
import signal
import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace

import pytest

from gpuwm import render_quick
from gpuwm.render_compare import expand_inputs


def _args(tmp_path, *paths, **more):
    return SimpleNamespace(wrfout=list(paths), out=tmp_path / "maps", **more)


def test_one_command_for_each_domain(tmp_path):
    for name in ("wrfout_d01_2026-01-02_03_05_00", "wrfout_d02_2026-01-02_03_05_00", "wrfout_d02_2026-01-02_03_10_00"):
        (tmp_path / name).write_bytes(b"")
    found = render_quick.commands("rw", _args(tmp_path, *expand_inputs([tmp_path])))
    assert [c[c.index("--out") + 1] for c in found] == [str(tmp_path / "maps/quick" / d) for d in ("d01", "d02")]
    assert [c.index("--out") for c in found] == [3, 4]


def test_a_store_is_one_input_and_takes_its_net(tmp_path):
    store = tmp_path / "2026010200" / "subh.zarr"
    store.mkdir(parents=True)
    (store / "zarr.json").write_text("{}")
    assert expand_inputs([store.parent]) == [store.parent]
    (command,) = render_quick.commands("rw", _args(tmp_path, store.parent, net="pacific", watch=True))
    assert command[1:] == ["--quick", str(store.parent), "--out", str(tmp_path / "maps/quick/pacific"),
                           "--net", "pacific", "--watch"]


def test_the_group_stands_alone():
    assert render_quick.asked("quick") and not render_quick.asked("standard,sbcape")
    with pytest.raises(ValueError, match="stands alone"):
        render_quick.asked("quick,sbcape")


def _render(*words):
    from gpuwm.render import register_cli

    parser = argparse.ArgumentParser(prog="gpuwm")
    register_cli(parser.add_subparsers(dest="command"))
    return parser.parse_args(["render", "a", "--products", "quick", *words])


def test_the_words_of_the_command_reach_the_renderer(tmp_path):
    args = _render("--source-label", "MYMODEL", "--size", "2400", "--again", "--watch", "--until", "180")
    args.out = tmp_path
    (command,) = render_quick.commands("rw", args)
    assert command[5:] == ["--width", "2400", "--label", "MYMODEL", "--again", "--until", "180", "--watch"]
    assert render_quick.refusal(args) is None
    assert render_quick.options(_render()) == []


@pytest.mark.parametrize("words, name", [(["--units", "metric"], "--units"), (["--timeidx", "7"], "--timeidx"),
                                         (["--layout", "flat"], "--layout"), (["--barbs"], "--barbs"),
                                         (["--curved-quivers"], "--curved-quivers"), (["--dpi", "90"], "--dpi")])
def test_an_option_the_quick_set_lacks_is_refused_by_name(words, name, capsys):
    assert f"has no {name}:" in render_quick.refusal(_render(*words))
    assert render_quick.quick_main(_render(*words)) == 2
    assert name in capsys.readouterr().err


def test_no_option_and_the_same_as_none_are_taken():
    assert render_quick.refusal(_render()) is None
    assert render_quick.refusal(_render("--units", "us", "--engine", "rust", "--look", "next", "--run-stamp", "off")) is None
    with pytest.raises(ValueError, match="width alone"):
        render_quick.options(_render("--size", "1200x900"))
    with pytest.raises(ValueError, match="--watch"):
        render_quick.options(_render("--until", "60"))


@pytest.mark.skipif(os.name != "posix", reason="signals")
def test_the_renderer_ends_with_the_command(tmp_path):
    note = tmp_path / "pid"
    child = f"import os, time; open({str(note)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    program = textwrap.dedent(f"""
        import os, sys
        from gpuwm import render_quick
        sys.exit(render_quick.run([[sys.executable, "-c", {child!r}]], dict(os.environ), together=True))
    """)
    door = subprocess.Popen([sys.executable, "-c", program])
    for _ in range(300):
        if note.is_file() and note.read_text():
            break
        time.sleep(0.1)
    renderer = int(note.read_text())
    door.send_signal(signal.SIGTERM)
    assert door.wait(timeout=20) == 128 + signal.SIGTERM
    with pytest.raises(ProcessLookupError):
        os.kill(renderer, 0)
