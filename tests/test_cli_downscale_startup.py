"""The downscale-only parser uses exactly the public command's options."""
import argparse

import pytest

from gpuwm import cli


def test_downscale_options_and_help():
    full, focused = cli.build_parser(), cli.build_parser(downscale_only=True)

    def command(parser):
        return next(a for a in parser._actions
                    if isinstance(a, argparse._SubParsersAction)).choices["downscale"]

    assert command(full).format_help() == command(focused).format_help()
    for tail in (["--restart", "latest"], ["--dry-run", "--explain"]):
        argv = ["downscale", "parent", "--parent-restart", "parent.npz",
                "--child-config", "child.toml", "--out", "child", "--ratio", "3",
                "--i-parent-start", "1", "--j-parent-start", "1", *tail]
        expected = vars(full.parse_args(argv))
        expected.pop("ingest_preflight_handler", None)
        assert expected == vars(focused.parse_args(argv))


def test_downscale_errors(capsys):
    messages = []
    for parser in (cli.build_parser(), cli.build_parser(downscale_only=True)):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["downscale", "parent", "--ratio", "bad"])
        assert exc.value.code == 2
        messages.append(capsys.readouterr().err)
    assert messages[0] == messages[1]


def test_downscale_help_dispatch(monkeypatch, capsys):
    def unexpected(*args):
        pytest.fail("registered an unrelated command")
    monkeypatch.setattr(cli, "race_register_cli", unexpected)
    with pytest.raises(SystemExit) as exc:
        cli.main(["downscale", "--help"])
    assert exc.value.code == 0
    assert "--parent-strip" in capsys.readouterr().out
