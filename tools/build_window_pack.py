"""Package retained cubins from trusted, local forecast runs, without a GPU.

Run on the builder that produced the supplied kernel plans, with the same
compiler and headers. This tool never compiles a missing image. For multiple
tile shapes pass all the plans in the same invocation. The output is an
additive unit pack. The ordinary runtime still checks every request.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile

from gpuwm import kernel_aot as aot, kernel_pack, kernel_plan
from gpuwm.kernel_dependencies import include_roots, include_tree_dependencies
from gpuwm.kernel_warm_pack import WarmImages


def _load(path):
    doc = json.loads(Path(path).read_bytes())
    if (not isinstance(doc, dict) or doc.get("schema") != kernel_plan.SCHEMA
            or not isinstance(doc.get("entries"), list)
            or not 0 < len(doc["entries"]) <= kernel_plan.MAX_ENTRIES):
        raise ValueError("invalid or empty kernel plan")
    compiler = doc.get("compiler")
    if not isinstance(compiler, dict) or not compiler.get("nvrtc_library_sha256"):
        raise ValueError("expected a compiler-bound CUDA plan")
    for item in doc["entries"]:
        args = item["arguments"]
        if kernel_plan._key(args) != item["sha256"]:
            raise ValueError("kernel request digest mismatch")
        if (not isinstance(args["source"], str) or args["cache_in_memory"]
                or args["method"] is not None or not isinstance(args["filename"], str)
                or Path(args["filename"]).name != args["filename"]):
            raise ValueError("unsupported NVRTC request")
    return compiler, [item["arguments"] for item in doc["entries"]]


def _row(cache, args, arch):
    if args["arch"] not in ("device", arch.removeprefix("sm_")):
        raise ValueError("plan specifies a different target")
    result = cache.get(args)
    if result is None:
        raise ValueError(f"no verified retained image for {kernel_plan._key(args)}")
    blob, aliases = result
    entry = aot.recipe(dict(args, route=aot.RAW_ROUTE))
    entry.pop("source")
    if include_roots(args["options"]):
        entry["include_trees"] = include_tree_dependencies(
            args["options"], cache.header_snapshots)
    return dict(entry, arch=arch, name_mapping=aliases,
                cubin_sha256=hashlib.sha256(blob).hexdigest(),
                cubin_base64=base64.b64encode(blob).decode("ascii"))


def build(plans, *, cache_root, arch, output):
    """Publish only after every recorded request selects the original bytes."""
    if arch not in aot.ARCHITECTURES:
        raise ValueError("unsupported target architecture")
    requests = {}
    compiler = None
    for path in plans:
        identity, arguments = _load(path)
        if compiler is not None and identity != compiler:
            raise ValueError("kernel plans name different compilers")
        compiler = identity
        for args in arguments:
            requests[kernel_plan._key(args)] = args
    if not requests:
        raise ValueError("no recorded requests")
    cache = WarmImages(Path(cache_root), compiler, "", arch)
    rows = [_row(cache, args, arch) for args in requests.values()]
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp) / destination.name
        kernel_pack.write(staging, compiler, rows, grouped=True)
        pack = aot.Pack(path=staging, identity=compiler)
        for args in requests.values():
            row, why = pack.select(
                "nvrtc.raw." + aot.source_hash(args["source"]),
                args["source"], args["options"], arch, metadata=aot.raw_metadata(args))
            if row is None:
                raise ValueError(f"refused staged image: {why}")
            if (pack.image(row), row.get("name_mapping")) != cache.get(args):
                raise ValueError("staged image or name mapping differs from retained result")
        os.replace(staging, destination)
    return len(requests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", nargs="+", type=Path)
    parser.add_argument("--cache-root", required=True, type=Path)
    parser.add_argument("--arch", required=True, choices=aot.ARCHITECTURES)
    parser.add_argument("--output", required=True, type=Path)
    ns = parser.parse_args()
    print(build(**vars(ns)), "verified images")
