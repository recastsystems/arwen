"""No kernel image adds a whole number as if it were a floating-point one.

NVIDIA's compilers 12.8.93 and 12.9.86 translate some additions of a 64-bit whole-number constant for the RTX 50 series
wrongly: ``ix - 0x3fe6955500000000`` in the C library's ``pow`` becomes ``DADD R6, R8, -6.354167938232421875``, the same
bits read as a double. Compiler 13.4.92 writes ``IADD.64`` there. Not every copy of the line is hit, so the text of a
kernel does not tell; the image does.

    python tools/kernel_image_scan.py                       # the packs of the two kernel wheels
    python tools/kernel_image_scan.py --pages FOLDER        # and the page files in FOLDER

Every image for sm_120, the only card here with 64-bit whole-number addition, is compared with the 13.4.92 image of the
same text and options. A finding is a constant whose lower half is zero that

* the image adds in double precision more often than its partner does, and
* the partner adds as a whole number, as it is or negated, more often than the image does.

A finding is mended in the kernel's text: ``gpuwm/table_kernels/glibc_libm64.cuh`` adds such constants to the upper 32 bits
and leaves the lower ones alone. Scan the image again after every such change. Put into a forecast kernel on trial, a
simpler form of this mend created the fault in ``ntu_refl_kernel``, which does not have it as shipped.

The instruction words are read directly, so no NVIDIA program is needed. ``tools/kernel_pack_sources.py --check`` runs
this over the wheels.
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path
import re
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: The cards whose images have IADD.64. The others add in two halves, which none of these compilers misreads.
ARCHITECTURES = ("sm_120",)
#: The compiler whose images are the measure, by the start of its NVRTC digest.
REFERENCE = "026d684e590f2d21"
#: Whole-number constants of the C library's pow and log (gpuwm/table_kernels/glibc_libm64.cuh), upper halves: what an
#: image without a partner is searched for.
LIBRARY = (0x3FE69555, 0x3FE60000)
#: The low twelve bits of the instructions that are read.
_DADD, _DADD_VECTOR, _DADD_MIXED = 0x429, 0x229, 0xE29      # DADD with a constant, two registers, a uniform register
_LOAD, _LOAD_UNIFORM = 0x402, 0x482                         # MOV.64 and UMOV.64 with a constant
_COPY, _COPY_UNIFORM, _TO_VECTOR = 0x202, 0xC82, 0xC02      # MOV.64, UMOV.64, and MOV.64 from a uniform register
_ADD, _ADD_MIXED, _ADD_UNIFORM = 0x235, 0xC35, 0x297        # IADD.64, IADD.64 with a uniform register, UIADD3.64
_READ = (_DADD, _DADD_VECTOR, _DADD_MIXED, _LOAD, _LOAD_UNIFORM, _COPY, _COPY_UNIFORM, _TO_VECTOR, _ADD, _ADD_MIXED, _ADD_UNIFORM)


def code(image: bytes):
    """The instruction words of an image: ``(function, words)`` with ``words`` of shape (n, 2)."""
    if image[:4] != b"\x7fELF":
        raise ValueError("this kernel image is not an ELF file")
    offset, = struct.unpack_from("<Q", image, 40)
    size, count, names = struct.unpack_from("<3H", image, 58)
    sections = [struct.unpack_from("<2I4Q", image, offset + size * i) for i in range(count)]
    table = image[sections[names][4]:sections[names][4] + sections[names][5]]
    for name, _, _, _, start, length in sections:
        name = table[name:table.index(b"\0", name)].decode()
        if name.startswith(".text."):
            yield name[6:], np.frombuffer(image, "<u8", length // 16 * 2, start).reshape(-1, 2)


def constants(image: bytes):
    """``(doubles, wholes, places)``: how often each upper half is added in double precision and as a whole number, lower
    halves zero, and where the first ``DADD`` with it as a constant stands.

    A whole-number constant is loaded into a register first, and a double can be. It counts for the addition that takes
    the register, if nothing in between, in the order of the instructions, wrote to it."""
    doubles, wholes, places = collections.Counter(), collections.Counter(), {}
    for function, words in code(image):
        lows, held = words[:, 0], {}
        kinds, written = lows & np.uint64(0xFFF), (lows >> np.uint64(16) & np.uint64(0xFF)).astype(int)
        # Bit 7 of the operation tells the uniform registers' instructions from the others.
        written += np.where(kinds & np.uint64(0x80), 256, 0)

        def taken(register):
            """The upper half in a register, or None. Uniform registers count from 256."""
            value, since = held.get(register, (0, 0))
            if not value or value & 0xFFFFFFFF or np.any(written[since + 1:at] >> 1 == register >> 1):
                return None
            return value >> 32

        for at in np.flatnonzero(np.isin(kinds, _READ)):
            low, high, kind = int(lows[at]), int(words[at, 1]), int(kinds[at])
            to, first, second, third = int(written[at]), low >> 24 & 0xFF, low >> 32 & 0xFF, high & 0xFF
            if kind == _DADD:
                doubles[low >> 32] += 1
                places.setdefault(low >> 32, (function, 16 * int(at)))
            elif kind in (_LOAD, _LOAD_UNIFORM):
                held[to] = (high & 0xFFFFFF) << 40 | low >> 32 << 8 | first, at
            elif kind in (_COPY, _COPY_UNIFORM, _TO_VECTOR):
                half = taken(second + (0 if kind == _COPY else 256))
                held[to] = ((half or 0) << 32, at)
            elif kind in (_DADD_VECTOR, _DADD_MIXED):
                half = taken(second + 256 if kind == _DADD_MIXED else third)
                if half is not None:
                    doubles[half ^ (low >> 63 if kind == _DADD_MIXED else high >> 11 & 1) << 31] += 1
            else:
                sources = {_ADD: (first, second), _ADD_MIXED: (first, second + 256),
                           _ADD_UNIFORM: (first + 256, second + 256, third + 256)}[kind]
                wholes.update(half for half in map(taken, sources) if half is not None)
    return doubles, wholes, places


def misread(image, partner=None) -> list[tuple[int, str, int]]:
    """The constants ``image`` adds as doubles where ``partner`` has them as whole numbers: upper half, function, address.

    Both arguments are images or what :func:`constants` made of them. Without a partner only :data:`LIBRARY` is looked for."""
    doubles, wholes, places = constants(image) if isinstance(image, bytes) else image
    if partner is None:
        halves = {side for half in LIBRARY for side in (half, -half & 0xFFFFFFFF)} & set(places)
    else:
        doubles_there, wholes_there, _ = constants(partner) if isinstance(partner, bytes) else partner
        halves = [half for half in places if doubles[half] > doubles_there[half]
                  and any(wholes_there[side] > wholes[side] for side in {half, -half & 0xFFFFFFFF})]
    return [(half, *places[half]) for half in sorted(halves)]


def _key(row):
    asked = row.get("compile_request") or {}
    return (row["arch"], row["source_sha256"], str(asked.get("name_expressions")), str(asked.get("method")),
            tuple(option for option in row["options"] if not option.startswith(("-I", "--include"))))


def packs(root=ROOT) -> list[Path]:
    """The pack files of the two kernel wheels in a tree."""
    return sorted(path for path in Path(root).glob("gpuwm-kernels*/gpuwm_kernels*/data/kernel-packs/*")
                  if path.name.endswith(".json.xz") or path.name.startswith("kernel-pack"))


def scan(files) -> dict:
    """The ``findings`` in pack files, how many images were ``compared`` and how many are ``alone``, without a partner."""
    from gpuwm.kernel_pack import binding, binding_digest, compiler_of, holds_image, image, read

    asked, seen = collections.defaultdict(dict), {}
    for path in map(Path, files):
        card = re.search(r"-(sm_\d+)\.json", path.name)
        if card and card[1] not in ARCHITECTURES:
            continue
        compiler = compiler_of(path)
        rows = read(path, compiler)
        for row in rows:
            if row["arch"] not in ARCHITECTURES:
                continue
            identity = compiler or row.get("compiler")
            bound = binding_digest(binding(identity))[:16] if identity else "?"
            name = row["cubin_sha256"]
            asked[bound].setdefault(_key(row), {})[name] = path.name
            if name not in seen and holds_image(row):
                seen[name] = constants(image(row))
    findings, compared, alone = [], set(), set()
    reference = asked.get(REFERENCE, {})
    for bound, texts in asked.items():
        if bound == REFERENCE:
            continue
        for key, images in texts.items():
            partners = [seen[name] for name in reference.get(key, ()) if name in seen]
            for name, file in images.items():
                if name not in seen:
                    continue
                (compared if partners else alone).add(name)
                found = min((misread(seen[name], partner) for partner in partners), key=len) if partners else misread(seen[name])
                findings += [dict(file=file, arch=key[0], source=key[1], image=name, constant=half, function=function,
                                  address=address) for half, function, address in found]
    return dict(findings=findings, compared=len(compared), alone=len(alone - compared))


def lines(result) -> list[str]:
    """What a person reads: one line for each place, then the counts."""
    said = {}
    for found in result["findings"]:
        value, = struct.unpack("<d", struct.pack("<Q", found["constant"] << 32))
        said.setdefault((found["image"], found["constant"]),
                        f"{found['file']}: {found['arch']} {found['function']} at {found['address']:#x} adds {value!r}, "
                        f"which is the whole number {found['constant'] << 32:#x} (text {found['source'][:12]})")
    return [*said.values(), f"kernel images: {result['compared']} compared with compiler 13.4.92, {result['alone']} without a "
            f"partner, {len({image for image, _ in said})} where a whole number is added as a double"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--pages", type=Path, action="append", default=[], help="a folder with page files to scan as well")
    options = parser.parse_args(argv)
    result = scan([*packs(), *(file for folder in options.pages for file in sorted(folder.glob("gpuwm-kernel-images-*.json.xz")))])
    print("\n".join(lines(result)))
    return 1 if result["findings"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
