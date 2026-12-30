#!/usr/bin/env python3
"""Name the whole first-run packs as release assets and pin them in the gpuwm-kernels companion.

Each input is a ``gpuwm.kernel-pack/v1`` file that tools/build_firstrun_pack.py
wrote without ``--max-bytes`` in one compiler's environment.  Each is copied
to ``OUT/gpuwm-kernel-images-v<version>-<first 16 of its compiler binding's digest>.json.xz`` (the NVRTC build,
gpuwm.kernel_pack.binding: one asset serves CuPy 14.2 and 14.3 installs of that NVRTC)
(the asset uploaded beside the bridges bundle) and pinned, by size and
SHA-256, in ``gpuwm-kernels/gpuwm_kernels/data/kernel-packs/kernel-image-pins.json``
(gpuwm.kernel_images fetches and checks it on first use).

    python tools/build_kernel_image_bundles.py --out DIR full-13.4.92.json.xz full-13.2.86.json.xz ...

A unit family (``gfdleta``, ``mskf``) whose wheel pack holds only some of the card architectures has the others in the
whole pack: each request of the wheel's pack is looked up there, and the pin names them (``unit_families``). The same for
the default starts (``firstrun``): the ``page_architectures`` of ``tools/firstrun_doors.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
COMPANION = ROOT / "gpuwm-kernels" / "gpuwm_kernels"


def unit_families(identity, rows) -> dict:
    """``{family: [architectures]}`` the wheels' unit packs of this compiler leave to the whole pack ``rows``."""
    from gpuwm.kernel_aot import ARCHITECTURES, unit_pack_path
    from gpuwm.kernel_pack import read
    from gpuwm.kernel_pack import binding_digest
    from tools.build_firstrun_pack import DOOR_MANIFEST, request_key
    held, left = {(request_key(row), row["arch"]) for row in rows}, {}
    doors = json.loads(DOOR_MANIFEST.read_text(encoding="utf-8"))["compilers"].get(binding_digest(identity), {})
    asked = [(request, arch) for request in doors.get("requests", ()) for arch in request.get("page_architectures", ())]
    missing = sorted(f"{request['module_key']} {arch}" for request, arch in asked if (request_key(request), arch) not in held)
    if missing:
        raise SystemExit(f"{len(missing)} requests of the default starts are left to this whole pack and are not in it:\n"
                         + "\n".join(missing[:20]))
    if asked:
        left["firstrun"] = sorted({arch for _, arch in asked})
    for family in ("gfdleta", "mskf"):
        path = unit_pack_path(family, identity)
        shipped = read(path, identity) if path.is_file() else []
        others = [arch for arch in ARCHITECTURES if arch not in {row["arch"] for row in shipped}] if shipped else []
        missing = sorted({f"{row['module_key']} {arch}" for row in shipped for arch in others
                          if (request_key(row), arch) not in held})
        if missing:
            raise SystemExit(f"{path.name} has no images for {', '.join(others)}, and {len(missing)} of its requests are "
                             "not in the whole pack either:\n" + "\n".join(missing[:20]))
        if others:
            left[family] = others
    return left


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("packs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pins", type=Path, default=COMPANION / "data" / "kernel-packs" / "kernel-image-pins.json")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    from gpuwm.kernel_images import PINS_SCHEMA
    from gpuwm.kernel_pack import binding, binding_digest, compiler_of, read
    version = (COMPANION / "VERSION").read_text(encoding="utf-8").strip()
    from tools.kernel_pack_sources import read_rows, shipped_packs, unheld_rows
    held = {path: read_rows(path)[1] for path in [*shipped_packs(), *args.packs]}
    for path, rows in unheld_rows(held, args.packs).items():
        if rows and path in args.packs:
            raise SystemExit(f"{path}: {len(rows)} rows name an image that no pack loaded beside them holds, so those "
                             "kernels would compile; build them again with tools/build_firstrun_pack.py")
    args.out.mkdir(parents=True, exist_ok=True)
    bundles = {}
    for path in args.packs:
        identity = compiler_of(path)
        if not identity:
            raise SystemExit(f"{path}: not a readable kernel pack")
        rows = read(path, identity)          # every entry's digest checked
        key = binding_digest(identity)
        identity = binding(identity)
        name = f"gpuwm-kernel-images-v{version}-{key[:16]}.json.xz"
        target = args.out / name
        shutil.copyfile(path, target)
        data = target.read_bytes()
        bundles[key] = {"identity_sha256": key, "filename": name, "bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(), "entries": len(rows),
                        "nvrtc_package": identity.get("nvrtc_package")}
        left = unit_families(identity, rows)
        if left:
            bundles[key]["unit_families"] = left
    document = {"schema": PINS_SCHEMA, "release": f"v{version}",
                "note": ("Size and SHA-256 of each compiler's whole first-run kernel pack, a release asset beside the "
                         "bridges bundle, fetched on first use by gpuwm.kernel_images. Written by "
                         "tools/build_kernel_image_bundles.py from the uploaded bytes."),
                "bundles": [bundles[key] for key in sorted(bundles)]}
    args.pins.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(document["bundles"], indent=1))


if __name__ == "__main__":
    main()
