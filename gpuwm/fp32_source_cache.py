"""Reuse the exact CUDA source transformation across fresh Python processes.

This is upstream of compilation. The precision gates, fallback path, kernel
packs and compiler options are unchanged. No PTX or device code is stored.
"""

import functools
import hashlib
import json
import os
from pathlib import Path
import sys

from gpuwm import fp32_source
from gpuwm import nvrtc_ptx_cache as storage


def _directory():
    if os.environ.get("CUPY_CACHE_IN_MEMORY") == "1":
        return None
    override = os.environ.get("GPUWM_SOURCE_CACHE_DIR")
    if override is not None:
        return Path(override) if override else None
    compiler = sys.modules.get("cupy.cuda.compiler")
    if compiler is None:
        return None
    try:
        return storage._cache_directory(compiler) / "gpuwm-source"
    except (MemoryError, AttributeError, OSError, TypeError, ValueError):
        return None


def _identity(expanded):
    # Options affect this pass only through expand_includes. Hash exactly
    # the input it saw, including the contents of nested local headers.
    return {
        "schema": "gpuwm.binary32-source.v1",
        "python": sys.version,
        "transform": hashlib.sha256(Path(fp32_source.__file__).read_bytes()).hexdigest(),
        "expanded": hashlib.sha256(expanded.encode()).hexdigest(),
    }


def rewrite(source, options):
    directory = _directory()
    if directory is None:
        return fp32_source.rewrite_report(source, options)
    expanded = fp32_source.expand_includes(source, options)
    if not fp32_source.needs_rewrite(expanded):
        return source, {}
    try:
        key = _identity(expanded)
        path = directory / (storage._entry_key(key) + ".source")
    except (MemoryError, OSError, ValueError, TypeError):
        return fp32_source.rewrite_report(expanded)
    # The existing atomic cache reader compares the full identity and
    # SHA-256 of the body. Store the report inside that checksum as well.
    try:
        hit = storage._read_entry(path, key)
        if hit is not None:
            text, report = json.loads(hit[0])
            if (isinstance(report, dict) and isinstance(text, str)
                    and text.startswith(fp32_source.PRELUDE)
                    and len(report.get("w64_structs", ())) <= 1):
                if "w64_params" in report:
                    report["w64_params"] = [tuple(row) for row in report["w64_params"]]
                return text, report
    except (MemoryError, TypeError, ValueError, RecursionError):
        pass
    text, report = fp32_source.rewrite_report(expanded)
    # Multiple host structures are reported in set iteration order, which
    # can differ with the process hash seed. Preserve that diagnostic too.
    if len(report.get("w64_structs", ())) > 1:
        return text, report
    try:
        storage._write_entry(path, key, json.dumps([text, report]), None)
    except (MemoryError, OSError, ValueError):
        pass
    return text, report


@functools.lru_cache(maxsize=None)
def _code(*modules):
    """The modules that make a text, by their bytes."""
    return {Path(module.__file__).name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in modules}


def _passes():
    from gpuwm import cold_saturation, fp32, fp32_named, loop_exits
    return _code(cold_saturation, fp32, fp32_named, fp32_source, loop_exits)


def lowered(kind, source, modules, form):
    """``form(source)``, a text that ``source`` and the code of ``modules`` alone decide, as an earlier run made it.
    A refusal of ``form`` is raised every time."""
    directory = _directory()
    if directory is None:
        return form(source)
    try:
        name = {"schema": "gpuwm.lowered-source.v1", "kind": kind, "python": sys.version, "code": _code(*modules),
                "source": hashlib.sha256(source.encode()).hexdigest()}
        path = directory / (storage._entry_key(name) + ".lowered")
        hit = storage._read_entry(path, name)
    except (MemoryError, OSError, ValueError, TypeError):
        return form(source)
    if hit is not None and isinstance(hit[0], str):
        return hit[0]
    text = form(source)
    try:
        storage._write_entry(path, name, text, None)
    except (MemoryError, OSError, ValueError):
        pass
    return text


def _formed_entry(source, options, state):
    """The place and the full name of a finished text (:func:`gpuwm.fp32.source_for`), or None where it is not kept: a
    text that still names a header by a folder is another text when that header changes."""
    if any(option.startswith(("-I", "--include-path")) for option in options) and fp32_source._INCLUDE.search(source):
        return None
    directory = _directory()
    if directory is None:
        return None
    try:
        name = {"schema": "gpuwm.formed-source.v1", "python": sys.version, "passes": _passes(), "options": list(options),
                "state": json.loads(json.dumps(state)), "source": hashlib.sha256(source.encode()).hexdigest()}
        return directory / (storage._entry_key(name) + ".formed"), name
    except (MemoryError, OSError, ValueError, TypeError):
        return None


def formed(source, options, state):
    """``(text, report or None, whether a failed compile goes back to source)`` as an earlier run formed it, or None."""
    entry = _formed_entry(source, options, state)
    if entry is None:
        return None
    try:
        hit = storage._read_entry(*entry)
        if hit is None:
            return None
        text, report, given = json.loads(hit[0])
        if text is None:
            text = source
        if not (isinstance(text, str) and isinstance(given, bool) and (report is None or isinstance(report, dict))):
            return None
        if report and "w64_params" in report:
            report["w64_params"] = [tuple(row) for row in report["w64_params"]]
        return text, report, given
    except (MemoryError, TypeError, ValueError, RecursionError):
        return None


def keep_formed(source, options, state, text, report, given) -> None:
    """Keep a finished text for the next run; what cannot be kept is formed again there."""
    if report is not None and len(report.get("w64_structs", ())) > 1:
        return              # reported in the order of a set, see :func:`rewrite`
    entry = _formed_entry(source, options, state)
    if entry is None:
        return
    try:
        storage._write_entry(*entry, json.dumps([None if text == source else text, report, given]), None)
    except (MemoryError, OSError, TypeError, ValueError):
        pass
