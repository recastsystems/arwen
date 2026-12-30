"""Lossless TOML emission shared by preparation and forecast branching."""
from __future__ import annotations

import datetime as _datetime
import json
import re
import shlex
import tomllib
from pathlib import Path
from typing import Any, Mapping
from gpuwm.config_authority import ConfigEncodingError, read_config_text


_BARE_KEY = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")


def _key(name: str) -> str:
    if name and set(name) <= _BARE_KEY:
        return name
    return json.dumps(name)


def _scalar(value: Any, where: str) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(
                f"{where} is {value!r}, which a branched configuration "
                "cannot carry: write a finite number")
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, _datetime.datetime):
        return value.isoformat()
    if isinstance(value, _datetime.date):
        return value.isoformat()
    if isinstance(value, _datetime.time):
        return value.isoformat()
    if isinstance(value, list):
        return "[" + ", ".join(
            _scalar(item, f"{where}[{index}]")
            for index, item in enumerate(value)) + "]"
    if isinstance(value, dict):
        # Mixed scalar/table arrays need inline tables; homogeneous table
        # arrays still use the ordinary array-of-tables emission below.
        return "{ " + ", ".join(
            f"{_key(key)} = {_scalar(item, f'{where}.{key}')}"
            for key, item in value.items()) + " }"
    raise ValueError(
        f"{where} holds {type(value).__name__}, which is not a TOML "
        "value; a branched configuration is written from the parsed "
        "document, so every value must be one this emitter knows")


def _emit_table(raw: Mapping[str, Any], prefix: str,
                lines: list[str]) -> None:
    scalars = [(k, v) for k, v in raw.items()
               if not isinstance(v, dict)
               and not _is_table_array(v)]
    tables = [(k, v) for k, v in raw.items() if isinstance(v, dict)]
    arrays = [(k, v) for k, v in raw.items() if _is_table_array(v)]
    for key, value in scalars:
        where = f"{prefix}.{key}" if prefix else key
        lines.append(f"{_key(key)} = {_scalar(value, where)}")
    for key, value in tables:
        name = f"{prefix}.{_key(key)}" if prefix else _key(key)
        lines.append("")
        lines.append(f"[{name}]")
        _emit_table(value, name, lines)
    for key, value in arrays:
        name = f"{prefix}.{_key(key)}" if prefix else _key(key)
        for element in value:
            lines.append("")
            lines.append(f"[[{name}]]")
            _emit_table(element, name, lines)


def _is_table_array(value: Any) -> bool:
    return (isinstance(value, list) and bool(value)
            and all(isinstance(item, dict) for item in value))


def emit_experiment_toml(raw: Mapping[str, Any]) -> str:
    """``raw`` as TOML text that parses back to ``raw``, exactly.

    Round-tripped here rather than trusted: this emitter writes the
    configuration a branch will INTEGRATE, and a value it silently
    mangled would be a physics change nobody asked for.  The check is
    the cheapest possible proof that it did not.
    """

    lines: list[str] = []
    _emit_table(raw, "", lines)
    text = "\n".join(line for line in lines).lstrip("\n") + "\n"
    reparsed = tomllib.loads(text)
    if reparsed != dict(raw):
        raise RuntimeError(
            "the branched configuration did not survive its own "
            "round-trip; refusing to write a config whose bytes and "
            "meaning disagree")
    return text


def iter_toml_statements(text: str):
    """Yield complete TOML statements with decoded keys and original lines.

    Validate the complete document before rewriting it. Parsing one statement
    at a time lets TOML itself recognize quoted/escaped table and key names,
    while keeping arrays and multiline strings together during rewriting.
    """
    tomllib.loads(text)
    key_token = r'''(?:[A-Za-z0-9_-]+|'[^'\r\n]*'|"(?:[^"\\\r\n]|\\.)*")'''
    assignment = re.compile(
        rf"^\s*({key_token}(?:\s*\.\s*{key_token})*)\s*=")

    def key_path(parsed):
        path = []
        while isinstance(parsed, dict) and len(parsed) == 1:
            key, parsed = next(iter(parsed.items()))
            path.append(key)
        return tuple(path)

    pending = []
    # str.splitlines also splits valid string/key characters such as U+2028.
    # TOML physical lines are LF or CRLF only.
    for physical_line in text.removesuffix("\n").split("\n"):
        line = physical_line.removesuffix("\r")
        if not pending and (not line.strip() or line.lstrip().startswith("#")):
            yield "trivia", (), [line]
            continue
        pending.append(line)
        try:
            parsed = tomllib.loads("\n".join(pending) + "\n")
        except tomllib.TOMLDecodeError:
            # A valid document can contain an incomplete multiline value.
            continue
        first = pending[0].lstrip()
        if first.startswith("["):
            kind = "array" if first.startswith("[[") else "table"
            path = key_path(parsed)
        else:
            match = assignment.match(pending[0])
            if match is None:
                raise ValueError("Cannot identify a validated TOML assignment")
            kind = "assignment"
            path = key_path(tomllib.loads(f"{match.group(1)} = 0"))
        yield kind, path, pending
        pending = []
    if pending:
        raise ValueError("Cannot identify a complete validated TOML statement")


def wrf_run_folder(path) -> Path | None:
    """The folder of a ``namelist.input`` that ``gpuwm go`` starts as it is: real.exe's or metgrid.exe's files
    stand beside it.  The folder was taken; its namelist by name was read as TOML and refused."""
    path = Path(path)
    if path.name != "namelist.input" or not path.is_file():
        return None
    held = (path.parent / "wrfinput_d01").is_file() or any(path.parent.glob("met_em.d01.*.nc"))
    return path.parent if held else None


def _typed(path: Path) -> str:
    """``path`` as a shell takes it; with forward slashes a Windows path needs no quotes."""
    return shlex.quote(path.as_posix())


def why_a_namelist(path, command="go") -> str | None:
    """What to type when a WRF namelist stands where a configuration belongs; ``None`` when it is no namelist.

    The parser alone said "Invalid statement (at line 1, column 2)", to everybody whose first command was
    ``gpuwm go namelist.input``.  ``command`` is the one that takes the folder or the new configuration."""
    path = Path(path)
    if not path.is_file():              # opening a named pipe waits for its writer
        return None
    try:
        with open(path, "rb") as stream:
            head = stream.read(65536).decode("utf-8-sig", errors="replace")
    except OSError:
        return None
    first = next((line.strip() for line in head.splitlines()
                  if line.strip() and not line.strip().startswith("!")), "")
    if not first.startswith("&"):
        return None
    groups = {name.lower() for name in re.findall(r"(?m)^\s*&([A-Za-z_]\w*)", head)}
    preprocessor = bool(groups & {"share", "geogrid"})
    if not preprocessor and not groups & {"time_control", "domains"}:
        return None
    folder = wrf_run_folder(path)
    if folder is not None:
        return (f"{path} is a WRF namelist, not a gpuwm configuration. Its folder holds the files real.exe or "
                f"metgrid.exe wrote, which run as they are: gpuwm {command} {_typed(folder)}")
    wps = path if preprocessor else path.with_name("namelist.wps")
    wrf = path.with_name("namelist.input") if preprocessor else path
    return (f"{path} is a WRF namelist, not a gpuwm configuration. Make the configuration from both namelists, "
            "naming the model whose files start the run (gpuwm sources lists them):\n"
            f"  gpuwm import-namelist {_typed(wps)} {_typed(wrf)} --source gfs "
            "--output storm.toml\n"
            f"  gpuwm {command} storm.toml")


def why_unreadable(path) -> str | None:
    """Why the file at ``path`` is no TOML document, with its line; ``None`` when it is one.

    The parser alone says "Cannot overwrite a value (at line 62, column 20)": no file and no key, which is what
    everybody met who added a setting to a table that already had it."""
    try:
        text = read_config_text(path)
        tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        found = re.search(r"at line (\d+)", str(error))
        if found is None:
            return f"{path} is not a TOML file: {error}"
        number = int(found.group(1))
        lines = text.splitlines()
        line = lines[number - 1].strip() if number <= len(lines) else ""
        key = line.split("=")[0].strip()
        if "overwrite a value" in str(error) and key:
            for earlier in range(number - 2, -1, -1):
                before = lines[earlier].strip()
                if before.startswith("["):
                    break
                if before.split("=")[0].strip() == key:
                    return (f"{path}: {key} stands twice in one table, in line {earlier + 1} ({before}) and in line "
                            f"{number} ({line}). Keep one of the two lines.")
        return f"{path} is not a TOML file: {error}: {line}"
    except ConfigEncodingError as error:
        return str(error)
    except OSError:
        return None
    return None
