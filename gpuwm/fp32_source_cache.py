"""Reuse the exact CUDA source transformation across fresh Python processes.

This is upstream of compilation. The precision gates, fallback path, kernel
packs and compiler options are unchanged. No PTX or device code is stored.
"""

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
