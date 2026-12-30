"""What a preparation reads beside its arguments, stated cheaply.

A reuse decision compares a stage's arguments, and an argument that is a
file is its digest there. These inputs are named and not carried: the
geography folder, the monthly aerosol climatology, and the files a
``ROLE=PATH``, an analysis inventory or ``[case_data]`` names. THE BREAKAGE THIS
PREVENTS: ``--geog-root`` was bound by its folder's name and
``wif_climatology_path`` by its text (``$GPUWM_WIF_CLIMATOLOGY`` not at all),
so a run repeated in its folder after the geography was replaced, repaired or
named elsewhere under the same folder name, or after another aerosol file was
put in place, took the old terrain, land use, soil or aerosol without a word;
so it was with a supplement, a separate start analysis or a sea surface
temperature file written anew at its path (a daily one, say).

Tiles are stated by name, size and time stamp: 30 GB is not read to decide a
rebuild of seconds to minutes. A folder copied elsewhere without its time
stamps is therefore prepared again; one that was moved is not. Single files
are stated by their digest.
"""
from __future__ import annotations

import hashlib
import json
import os
import tomllib
from pathlib import Path
from typing import Any, Mapping, Sequence


def option_values(arguments: Sequence[Any], flag: str) -> list[str]:
    """Every value ``flag`` is given in an argv, as ``--flag V`` or ``--flag=V``."""
    tokens = [str(token) for token in arguments]
    values = [tokens[index + 1] for index, token in enumerate(tokens[:-1]) if token == flag]
    return values + [token.partition("=")[2] for token in tokens if token.startswith(flag + "=")]


def _config_tables(config: str | None) -> tuple[Mapping[str, Any], Path | None]:
    if config is None:
        return {}, None
    from gpuwm.config_authority import read_config_authority
    try:
        authority = read_config_authority(Path(config))
        return tomllib.loads(authority.payload.decode("utf-8-sig")), authority.base_dir
    except (OSError, ValueError):
        return {}, None     # the preparer's own refusal names what is wrong with it


def geography_stamps(root) -> dict[str, str]:
    """``{data set folder: digest of its tiles' names, sizes and time stamps}``.

    A data set is a folder with an ``index`` file, at any depth and through
    links. Loose files, download staging and receipts beside them are not
    geography and change on their own. A folder that cannot be read is stated
    as that, and stops nothing.
    """
    stamps: dict[str, str] = {}
    seen: dict[str, str] = {}

    def walk(folder: str, name: str) -> None:
        real = os.path.realpath(folder)
        if real in seen:
            if name:
                stamps[name] = "the folder " + seen[real]     # a second name; a link into itself ends here
            return
        seen[real] = name or "."
        files, folders = [], []
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.name.startswith("."):
                        continue
                    if os.path.isdir(entry.path):       # a link into itself is no folder and no file
                        folders.append(entry.name)
                    elif os.path.isfile(entry.path):
                        files.append(entry)
            if any(entry.name == "index" for entry in files):
                rows = sorted((entry.name, *_size_and_time(entry)) for entry in files)
                stamps[name or "."] = hashlib.sha256(repr(rows).encode("utf-8")).hexdigest()
        except OSError as error:        # lost+found of a disk of its own: a preparation cannot read it either
            stamps[name or "."] = f"not readable (error {error.errno})"
        for child in sorted(folders):
            walk(os.path.join(folder, child), f"{name}/{child}" if name else child)

    walk(str(root), "")
    return stamps


def _size_and_time(entry) -> tuple[int, int]:
    info = entry.stat()
    return info.st_size, info.st_mtime_ns


def _domain_settings(config: str | None) -> dict[str, Any]:
    """``{d01: RunConfig, ...}`` of the configuration, empty where it does not load."""
    tables, base_dir = _config_tables(config)
    if not tables:
        return {}
    from gpuwm.experiment import build_experiment_from_config_tables
    try:
        experiment = build_experiment_from_config_tables(tables, source=str(config), base_dir=base_dir)
    except (OSError, ValueError):
        return {}
    return {f"d{domain.grid_id:02d}": domain.run for domain in experiment.domains}


def aerosol_climatology_stamps(runs: Mapping[str, Any]) -> dict[str, str]:
    """``{domain: digest}`` of the monthly aerosol file each domain's preparation starts from."""
    from gpuwm.config import THOMPSON_AEROSOL_FAMILY
    from gpuwm.ingest.wif_climatology import (
        MissingWifClimatologyDataset, _file_sha256, resolve_wif_climatology)

    stamps = {}
    for name, run in runs.items():
        source = str(run.mp28_aerosol_source)
        if (run.mp_physics not in THOMPSON_AEROSOL_FAMILY or source == "synthetic"
                or (source == "analysis" and not run.use_rap_aero_icbc)):
            continue
        try:
            found = resolve_wif_climatology(run.wif_climatology_path or None)
        except MissingWifClimatologyDataset:
            continue
        if found.resolved:
            stamps[name] = _file_sha256(found.path)
    return stamps


def _named_files(arguments: Sequence[Any], tables: Mapping[str, Any], base_dir: Path | None
                 ) -> list[tuple[str, Path]]:
    """``(what names it, file)`` for each single file the argv or the configuration's [case_data] names."""
    files = []
    for binding in option_values(arguments, "--supplement"):
        role, _, path = binding.partition("=")
        files.append((f"--supplement {role}", Path(path)))
    for inventory in map(Path, option_values(arguments, "--initial-inputs")):
        try:
            document = json.loads(inventory.read_text(encoding="utf-8"))
            listed = [*document["input_files"],
                      *(name for names in document["supplements"].values() for name in names)]
        except (ValueError, KeyError, TypeError, AttributeError, FileNotFoundError):
            continue        # the preparer refuses it by name
        files += [("--initial-inputs", inventory.parent / name) for name in listed]
    case = tables.get("case_data") or {}
    orography = case.get("source_orography")
    for key, value in (("water_temperature_overlay", case.get("water_temperature_overlay")),
                       *(orography.items() if isinstance(orography, Mapping)
                         else (("source_orography", orography),))):
        if isinstance(value, str) and value:
            files.append((f"[case_data] {key}", _beside(base_dir, value)))
    return files


def _beside(base_dir: Path | None, value) -> Path:
    return Path(base_dir or ".") / Path(os.path.expandvars(str(value))).expanduser()


def named_file_stamps(files: Sequence[tuple[str, Path]]) -> dict[str, str]:
    """``{what names it and its name: digest}``; files of one name are told apart by their order."""
    from gpuwm.ingest.wif_climatology import _file_sha256

    stamps: dict[str, str] = {}
    for what, path in files:
        if not path.is_file():
            continue
        name, count = f"{what} {path.name}", 1
        while name in stamps:
            count += 1
            name = f"{what} {path.name} ({count})"
        stamps[name] = _file_sha256(path)
    return stamps


def named_inputs(arguments: Sequence[Any], *, runs: Mapping[str, Any] | None = None
                 ) -> dict[str, dict[str, Any]]:
    """``{kind: {name: stamp}}`` of what the preparation this argv starts reads by name.

    A kind the preparation does not read, or that is not on this machine, is
    absent. ``runs`` gives the domains' settings where a caller holds them and
    names no configuration. Raises ``OSError`` where an input cannot be looked
    at: that is never agreement.
    """
    configs = option_values(arguments, "--experiment-config")
    tables, base_dir = _config_tables(configs[-1] if configs else None)
    found: dict[str, dict[str, Any]] = {}

    roots = option_values(arguments, "--geog-root")
    if not roots and (tables.get("case_data") or {}).get("geog_root"):
        roots = [str(_beside(base_dir, tables["case_data"]["geog_root"]))]
    if roots and Path(roots[-1]).is_dir():
        found["geography data set"] = geography_stamps(roots[-1])
    found["file of"] = named_file_stamps(_named_files(arguments, tables, base_dir))
    if runs is None:
        runs = _domain_settings(configs[-1] if configs else None)
    if runs:
        found["aerosol climatology of"] = aerosol_climatology_stamps(runs)
    return {kind: rows for kind, rows in found.items() if rows}


def changed_inputs(recorded: Any, now: Mapping[str, Mapping[str, Any]]) -> list[tuple[str, Any, Any]]:
    """``(what, recorded, now)`` for each named input that is not the recorded one.

    A kind that is not on this machine now is not a changed one: what was
    prepared from it holds what was read.
    """
    recorded = recorded if isinstance(recorded, Mapping) else {}
    changed = []
    for kind in sorted(now):
        before, after = recorded.get(kind) or {}, now[kind]
        for name in sorted(set(before) | set(after)):
            if before.get(name) != after.get(name):
                changed.append((f"{kind} {name}", before.get(name), after.get(name)))
    return changed
