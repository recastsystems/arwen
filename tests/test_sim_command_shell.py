"""``gpuwm sim --print-command`` prints a line the reader's shell can run.

The line was always ``shlex.join``, which is POSIX quoting.  On Windows
it is pasted into PowerShell, where a quoted interpreter path followed
by ``-m`` is "Unexpected token '-m'", and a folder with an apostrophe
came out as POSIX quote concatenation.  The line is now quoted for the
shell it is printed in, and the Windows spelling is checked by
PowerShell itself, running it where one is installed.
"""

from __future__ import annotations

import json
import sys

import pytest

from gpuwm import prep_output, stage_cli
from gpuwm.cli import main as cli_main
from host_shell_words import (host_shell_words, powershell, powershell_words,
                              run_powershell)
from test_stage_seams import _authority, _single_domain_bundle, _tree_bundle


needs_powershell = pytest.mark.skipif(
    powershell() is None, reason="PowerShell is not installed on this machine")

# Words a PowerShell line has to carry through unchanged: each one is
# something PowerShell would otherwise read as syntax, a number, or a
# quote that ends the string.  The one word left out is a lone "--%":
# PowerShell takes it as its stop-parsing marker even quoted, and no
# spelling passes it to a native program, so no command gpuwm prints
# carries it.
_AWKWARD = [
    "plain", "with space", "owner's case", "Kai\u2019s case",
    "\u2018single\u2019 \u201adouble\u201b", "a,b", "$HOME", "`tick",
    "semi;colon", "x--%", "--", "@splat", "#hash", "(paren)", "{brace}",
    "100%", "0x10", "1.10", "5kb", "1e5", "-5", "-.5", "-name:value",
    "a|b", "a&b", "<in", "~", "\u00fcn\u00efcode", "C:\\cases\\x y\\case.toml",
    "--outdir", "-m",
]


@needs_powershell
def test_powershell_runs_the_line_with_every_word_intact(tmp_path):
    """Executed, not only parsed: the words the program receives."""

    echo = tmp_path / "echo_words.py"
    echo.write_text("import json, sys\n"
                    "print(json.dumps(sys.argv[1:], ensure_ascii=True))\n",
                    encoding="utf-8")
    line = prep_output.shell_command([sys.executable, str(echo), *_AWKWARD],
                                     shell="powershell")
    result = run_powershell(line)
    assert result.returncode == 0, (line, result.stderr)
    assert json.loads(result.stdout.strip().splitlines()[-1]) == _AWKWARD


def test_a_quoted_program_is_called_with_the_call_operator():
    line = prep_output.shell_command(
        ["C:\\Program Files\\Python\\python.exe", "-m", "gpuwm.cli"],
        shell="powershell")
    assert line == "& 'C:\\Program Files\\Python\\python.exe' -m gpuwm.cli"
    assert prep_output.shell_command(
        ["C:\\Python\\python.exe", "-m", "gpuwm.cli"], shell="powershell"
    ) == "C:\\Python\\python.exe -m gpuwm.cli"


def test_the_posix_line_is_unchanged():
    words = ["/opt/my python/bin/python", "-m", "gpuwm.cli", "owner's case"]
    import shlex

    assert prep_output.shell_command(words, shell="posix") == shlex.join(words)


def _printed(monkeypatch, capsys, argv):
    assert cli_main(argv) == 0
    return capsys.readouterr().out.strip().splitlines()[-1]


@needs_powershell
@pytest.mark.parametrize("layout", ["single", "tree"])
def test_the_windows_sim_line_parses_to_the_runner_argv(tmp_path, monkeypatch,
                                                        capsys, layout):
    """The finding's own case: an interpreter path that needs quoting,
    and folders with an apostrophe and a curly apostrophe."""

    monkeypatch.setattr(prep_output, "host_shell", lambda: "powershell")
    interpreter = str(tmp_path / "Python 3.12" / "python.exe")
    monkeypatch.setattr(sys, "executable", interpreter)
    if layout == "single":
        root = _single_domain_bundle(tmp_path / "bundle's folder")
    else:
        root = _tree_bundle(tmp_path / "bundle's folder")
    config, wps = _authority(tmp_path / "Kai\u2019s authority")
    output = tmp_path / "run folder"
    argv = ["sim", str(root), "--experiment-config", str(config),
            "--outdir", str(output), "--print-command"]
    if layout == "single":
        argv[4:4] = ["--wps-namelist", str(wps)]
    line = _printed(monkeypatch, capsys, argv)
    assert line.startswith("& ")
    words = powershell_words(line)
    runner = (stage_cli.SINGLE_DOMAIN_RUNNER if layout == "single"
              else stage_cli.TREE_RUNNER)
    assert words[:3] == [interpreter, "-m", runner]
    assert words[words.index("--prepared-root") + 1] == str(root)
    assert words[words.index("--experiment-config") + 1] == str(config)
    if layout == "single":
        assert words[words.index("--wps-namelist") + 1] == str(wps)
    assert words[words.index("--outdir") + 1].startswith(str(output))
    assert not output.exists()


# A synced folder with a space, a second download of one file, a name with a hash.
_FOLDER = "Meine F\u00e4lle #1 (alt)"


def _command_in(text: str, start: str, *, end: str) -> list[str]:
    """The words the reader's shell finds in the printed command that begins with ``start``."""

    return host_shell_words(text[text.index(start):].split(end, 1)[0])


def test_the_named_table_command_takes_the_configuration_as_one_word(monkeypatch, capsys):
    from types import SimpleNamespace

    from gpuwm import tables
    from gpuwm.core import preflight

    monkeypatch.setattr(tables, "not_yet_here", lambda schemes: [
        SimpleNamespace(path=SimpleNamespace(name="freezeH2O.dat"), bytes=1, scheme="thompson-fork")])
    config = f"{_FOLDER}/case(1).toml"
    preflight._note_unstaged_tables(SimpleNamespace(domains=()), config)
    assert _command_in(capsys.readouterr().err, "gpuwm fetch-tables", end="`") == [
        "gpuwm", "fetch-tables", config]


def test_a_refusal_and_its_explain_line_name_a_folder_as_one_word(tmp_path):
    from types import SimpleNamespace

    from gpuwm import explain
    from gpuwm.static.external_source import fetch_command

    root = tmp_path / _FOLDER
    assert _command_in(fetch_command(SimpleNamespace(id="x"), root), "gpuwm", end="\n") == [
        "gpuwm", "fetch-geog", "--static-source", "x", "--root", str(root)]
    typed = ["check", "case(1).toml", "--free-gib", "20"]
    with explain.explain_scope(False):
        explain.set_invocation(typed)
        assert _command_in(explain.reinvocation(), "gpuwm", end="\n") == ["gpuwm", *typed]


def test_a_config_without_a_source_gets_a_go_line_that_runs():
    from gpuwm import go_cli

    config = f"{_FOLDER}/case(1).toml"
    with pytest.raises(go_cli.GoRefusal) as refused:
        go_cli._prepare_only_launch(None, config=config, payload={})
    assert _command_in(str(refused.value), "gpuwm go", end=" (or") == [
        "gpuwm", "go", config, "--source", "gfs"]


def test_a_recipe_domain_prints_next_commands_that_run(tmp_path, capsys):
    out = tmp_path / _FOLDER / "case(1).toml"
    assert cli_main(["domain", "--recipe", "hrrr", "--cycle", "2026-07-14T00", "--hours", "6", "--out", str(out)]) == 0
    line = capsys.readouterr().out
    assert _command_in(line, "gpuwm check", end=";") == ["gpuwm", "check", str(out)]


def test_one_word_is_spelled_for_the_shell_it_is_printed_in(monkeypatch):
    monkeypatch.setattr(prep_output, "host_shell", lambda: "powershell")
    assert prep_output.shell_word("C:\\cases\\a.toml") == "C:\\cases\\a.toml"
    assert prep_output.shell_word("C:\\my cases\\case(1).toml") == '"C:\\my cases\\case(1).toml"'
    # What double quotes would change keeps the single ones.
    assert prep_output.shell_word("C:\\my $HOME\\a.toml") == "'C:\\my $HOME\\a.toml'"
    assert prep_output.shell_word("C:\\my cases\\") == "'C:\\my cases\\'"
    monkeypatch.setattr(prep_output, "host_shell", lambda: "posix")
    assert prep_output.shell_word("cases/a.toml") == "cases/a.toml"
    assert prep_output.shell_word("cases/case(1).toml") == "'cases/case(1).toml'"
