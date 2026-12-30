"""A path the reader typed that is not there is one sentence, whichever door opened it.

Most doors open their input paths where the work needs them, not at the
parser, and a missing one left as a FileNotFoundError (or, for a folder
where a file belongs, IsADirectoryError / PermissionError) traceback:
`gpuwm spectral cross-box`, `gpuwm spectral check`, `gpuwm spectral-op
check` and `calibrate --input`, `gpuwm domain --vtable`, among others.
The refusal boundary now names the option and the path at exit 2 --
and only for a path the reader supplied: a file the program chose for
itself keeps its traceback, because that is a defect, not a typo.
"""

from __future__ import annotations

import argparse
import errno
import json
import os

import pytest

from gpuwm.cli import main
from gpuwm.cli_paths import storage_refusal, supplied_path_refusal, unwritable_folder


def _commands(tmp_path, target):
    return {
        "spectral cross-box": (["spectral", "cross-box", target, target], "RECEIPT.json"),
        "spectral check": (["spectral", "check", target], "RECEIPT.json"),
        "spectral-op check": (["spectral-op", "check", target], "RECEIPT"),
        "spectral-op calibrate": (["spectral-op", "calibrate", "--input", target,
                                   "--output", str(tmp_path / "p.json"), "--dt-s", "60"],
                                  "--input"),
    }


@pytest.mark.parametrize("door", ["spectral cross-box", "spectral check",
                                  "spectral-op check", "spectral-op calibrate"])
@pytest.mark.parametrize("kind", ["missing", "folder"])
def test_a_supplied_path_that_is_not_a_file_is_named(tmp_path, capsys, door, kind):
    target = tmp_path / "input.json"
    if kind == "folder":
        target.mkdir()
    argv, named = _commands(tmp_path, str(target))[door]
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert named in err and str(target) in err
    assert ("is a folder" if kind == "folder" else "no such file or folder") in err


def test_a_relative_path_says_where_it_was_looked_for(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["spectral-op", "check", "absent.json"]) == 2
    err = capsys.readouterr().err
    assert "absent.json (the RECEIPT argument): no such file or folder" in err
    assert str(tmp_path) in err


@pytest.mark.parametrize("linked", [False, True])
def test_a_missing_sounding_run_is_named(tmp_path, capsys, monkeypatch, linked):
    """``raise FileNotFoundError(path)`` carries no ``filename``, and the
    sounding door resolves links before it looks."""
    # The renderer is looked for first; none is started.
    from gpuwm import soundings
    monkeypatch.setattr(soundings, "binary", lambda: tmp_path / "rw_soundings")
    folder = tmp_path / "runs"
    folder.mkdir()
    if linked:
        try:
            (tmp_path / "link").symlink_to(folder, target_is_directory=True)
        except OSError:
            pytest.skip("this account may not make links")
        folder = tmp_path / "link"
    target = str(folder / "mistyped")
    assert main(["soundings", target, "--point", "KOUN"]) == 2
    err = capsys.readouterr().err
    assert f"{target} (the RUN argument): no such file or folder" in err


@pytest.mark.parametrize("kind, error, words", [
    ("folder", FileNotFoundError, "is a folder; a file is needed here"),
    ("file", NotADirectoryError, "is a file; a folder is needed here"),
    ("missing", NotADirectoryError, "no such file or folder"),
    ("file", FileNotFoundError, None),
])
def test_an_error_that_holds_only_the_path_says_what_stands_there(tmp_path, kind, error, words):
    """``if not path.is_file(): raise FileNotFoundError(path)`` also meets a folder."""
    target = tmp_path / "input"
    if kind == "folder":
        target.mkdir()
    elif kind == "file":
        target.write_bytes(b"")
    said = supplied_path_refusal(error(target), argparse.Namespace(mapping=str(target)))
    assert said is None if words is None else words in said


def test_a_path_the_program_chose_keeps_its_traceback(tmp_path, monkeypatch):
    """The negative control: an internal missing file is a defect, not a typo."""
    from gpuwm.spectral_ops import cli as spectral_op_cli

    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({}), encoding="utf-8")

    def broken(_args):
        raise FileNotFoundError(2, "No such file or directory",
                                str(tmp_path / "internal" / "state.npz"))

    monkeypatch.setattr(spectral_op_cli, "_check", broken)
    with pytest.raises(FileNotFoundError):
        main(["spectral-op", "check", str(receipt)])


def test_the_refusal_matches_an_extended_length_spelling_and_names_the_typed_option(tmp_path):
    """deep_io_path hands Windows an extended-length spelling of a long path;
    it is still the path the reader typed."""
    import argparse

    from gpuwm.cli_paths import supplied_path_refusal

    # The four characters backslash, backslash, question mark, backslash.
    EXTENDED = chr(92) * 2 + "?" + chr(92)
    typed = str(tmp_path / "forcing.grib")
    parser = argparse.ArgumentParser(prog="gpuwm")
    sub = parser.add_subparsers(dest="command")
    door = sub.add_parser("door")
    door.add_argument("--forcing", nargs="+")
    args = parser.parse_args(["door", "--forcing", typed])
    error = FileNotFoundError(2, "No such file or directory", EXTENDED + typed)
    refusal = supplied_path_refusal(error, args, parser=parser,
                                    tokens=["door", "--forcing", typed])
    assert refusal == f"--forcing {typed}: no such file or folder"
    internal = FileNotFoundError(2, "No such file or directory", str(tmp_path / "other"))
    assert supplied_path_refusal(internal, args, parser=parser, tokens=[]) is None
    assert supplied_path_refusal(ValueError("x"), args, parser=parser) is None


def test_a_path_whose_folder_is_missing_names_the_folder(tmp_path):
    import argparse

    from gpuwm.cli_paths import supplied_path_refusal

    typed = str(tmp_path / "no-such-folder" / "out.json")
    parser = argparse.ArgumentParser(prog="gpuwm")
    parser.add_argument("--output")
    args = parser.parse_args(["--output", typed])
    error = FileNotFoundError(2, "No such file or directory", typed)
    refusal = supplied_path_refusal(error, args, parser=parser, tokens=["--output", typed])
    assert refusal == (f"--output {typed}: the folder "
                       f"{tmp_path / 'no-such-folder'} does not exist")


def _locked(folder):
    """``folder`` as this account may read and not write it."""
    folder.mkdir()
    folder.chmod(0o555)
    if os.name == "nt" or os.access(folder, os.W_OK):
        pytest.skip("this account writes every folder")
    return folder


_DOMAIN = ["domain", "--point", "41.5,-94", "--point-extent-km", "720", "--root-dx", "12", "--source", "gfs",
           "--cycle", "2024-05-21T18", "--hours", "3", "--card", "24gb", "--out"]


def test_domain_in_a_folder_that_cannot_be_written_names_the_folder_and_the_option(tmp_path, capsys):
    folder = _locked(tmp_path / "locked")
    assert main([*_DOMAIN, str(folder / "forecast.toml")]) == 2
    err = capsys.readouterr().err
    assert f"cannot write in {folder}: this account has no permission to write there" in err
    assert "name one with --out PATH" in err


def test_a_full_disk_is_one_sentence_and_leaves_no_part_file(tmp_path, capsys, monkeypatch):
    from gpuwm import domain_wizard

    def full(_source, _target):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(domain_wizard.os, "replace", full)
    out = tmp_path / "forecast.toml"
    with pytest.raises(OSError) as raised:
        domain_wizard._write_atomic(out, "text")
    assert not list(tmp_path.iterdir())
    said = storage_refusal(raised.value)
    assert f"cannot write in {tmp_path}: its disk is full" in said and "free some space there" in said


@pytest.mark.parametrize("code, rc", [(errno.ENOSPC, 2), (errno.EIO, None)])
def test_a_nest_whose_checkpoint_finds_the_disk_full_says_so(monkeypatch, capsys, code, rc):
    """The writer beside the steps hands the full disk on as a RuntimeError: a still nest ended in its traceback."""
    from gpuwm import downscale

    def run(args):
        raise RuntimeError("the checkpoint writer failed: OSError") from OSError(code, "refused")

    monkeypatch.setattr(downscale, "downscale_main", run)
    argv = ["downscale", "frames", "--point", "40,-90", "--out", "x"]
    if rc is None:
        with pytest.raises(RuntimeError, match="the checkpoint writer failed"):
            main(argv)
        return
    assert main(argv) == rc
    assert "gpuwm downscale: the disk is full, so a file could not be written" in capsys.readouterr().err


@pytest.mark.parametrize("code, why", [(errno.EROFS, "its disk is read-only"), (errno.ENOSPC, "its disk is full")])
def test_a_folder_gpuwm_chose_in_the_home_names_what_moves_it(tmp_path, monkeypatch, code, why):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    said = storage_refusal(OSError(code, "refused", str(tmp_path / ".gpuwm" / "tables")))
    assert f"cannot write in {tmp_path}: {why}" in said
    assert ("USERPROFILE=DIR" if os.name == "nt" else "HOME=DIR") in said
    # a case folder in the home is the reader's own: another home would not move it
    said = storage_refusal(OSError(code, "refused", str(tmp_path / "cases" / "forecast.toml")))
    assert "HOME" not in said and "a folder you can write" in said


def test_an_unreadable_file_in_a_writable_folder_is_not_called_a_full_or_locked_disk(tmp_path):
    assert storage_refusal(PermissionError(errno.EACCES, "denied", str(tmp_path / "x"))) is None
    assert storage_refusal(FileNotFoundError(errno.ENOENT, "missing", str(tmp_path / "x"))) is None


def test_an_unreadable_input_in_a_folder_of_another_account_is_called_unreadable(tmp_path):
    """It was called a folder that cannot be written, with the advice to name another output folder."""
    folder = tmp_path / "shared"
    folder.mkdir()
    held = folder / "era5.grib"
    held.write_bytes(b"GRIB")
    held.chmod(0)
    folder.chmod(0o555)
    if os.name == "nt" or os.access(held, os.R_OK):
        pytest.skip("this account reads every file")
    said = storage_refusal(PermissionError(errno.EACCES, "Permission denied", str(held)))
    assert f"cannot read {held}: this account has no permission to open it" in said
    assert "write" not in said and "--out" not in said


def test_a_folder_that_may_not_be_listed_is_called_unreadable_and_a_write_in_it_is_not(tmp_path):
    """Listing it was reported as a folder that cannot be written, with the advice to work in another folder."""
    folder = tmp_path / "shared"
    folder.mkdir()
    folder.chmod(0o111)
    try:
        if os.name == "nt" or os.access(folder, os.R_OK):
            pytest.skip("this account reads every folder")
        with pytest.raises(PermissionError) as refused:
            os.listdir(folder)
        said = storage_refusal(refused.value)
        assert f"cannot read {folder}: this account has no permission to open it" in said and "write" not in said
        with pytest.raises(PermissionError) as refused:
            (folder / "new").write_text("")
        assert f"cannot write in {folder}:" in storage_refusal(refused.value)
        # asked before a run writes there, the same folder is one that cannot be written
        assert f"cannot write in {folder}:" in unwritable_folder(folder)
    finally:
        folder.chmod(0o755)
