#!/usr/bin/env python3
"""Kernels that take the grid as launch arguments: does the compiler fuse the same products as with the grid in the text?

THE BREAKAGE THIS PREVENTS (3.1.4): a kernel text without the grid is the same for every domain, and one ready image
serves them all.  In ``a*b + c*d`` only one of the two products can go into the fused multiply-add, and the other one is
rounded by itself.  For compute capability 8.9 and 9.0 the compiler took the other product once ``nx`` came with the
launch: a strict 3 km forecast had 80 of 242 history arrays different after three minutes.  So only kernels that are
fused alike in both forms are on ``gpuwm.core.kernel_shape.GRID_AT_LAUNCH``.

Both forms are compiled for each card generation with every word of the source on a line of its own, so that each
instruction names the word it comes from.  A product is known by its two factors, and what is compared is whether it goes
into the fused multiply-add or is rounded first.  Loops unrolled in one form and not in the other count as equal, and a
product that only one form has, or that cannot be told from another one, is counted and not judged: the forecasts of both
forms on a card stand beside this check.  No card is opened.  One run, with every compiler a release ships
kernels for:

    TMPDIR=SCRATCH python tools/grid_at_launch.py --compiler 13.4.92=/path/libnvrtc.so.13 --nvdisasm NVDISASM

It writes what it found into ``tools/grid_at_launch.json``, which tests/test_grid_at_launch.py reads: after a change of
one of these kernels the test is red until this has run again with every compiler in the file.  It ends with 1 when a
kernel that takes its grid at the launch is fused otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RECEIPT = Path(__file__).with_suffix(".json")
ARCHITECTURES = ("sm_89", "sm_90", "sm_100", "sm_120")
#: 3 km default of a 16 GB card, 49 levels: (nz, ny, nx).
GRID = (49, 466, 584)
#: The kernel that shows the check can see it: it keeps its grid, and sm_89 fuses it otherwise without.
WITNESS = ("acoustic", "advance_w_phi_msf")
#: Where the arguments of a kernel begin in constant bank 0.
FIRST_ARGUMENT = {"sm_89": 0x160, "sm_90": 0x210, "sm_100": 0x380, "sm_120": 0x380}
#: Places known to be fused otherwise, by the words of their statement, and why each may stay.
KNOWN = {
    # gpuwm.core.advection.text_grid keeps the grid in the text wherever this edge is computed.
    "advection.flux_div_scalar": ("q[IDX3(k,j,nx-1)]*(ru1-ru0)",),
    # The WRF 4.6.1 form of MYNN in fast mode: its columns have come with the launch since 3.1.4, and one text for every
    # number of columns gives a tile and a whole domain the same words. Against 3.1.2 the last digit can move in the wind
    # (sm_89 and sm_90) and, with NVRTC 12.8.93, in the temperature of the plumes' condensation (sm_100 and sm_120).
    "mynn_pbl.mynn_tendencies_columns[MYNN_FAST_MATH": ("rk_u=", "rk_v=", "rk_thl="),
    "mynn_pbl_v61.mynn_tendencies_columns[MYNN_FAST_MATH": ("rk_u=", "rk_v=", "rk_thl="),
    "mynn_pbl.mynn_dmp_mf_columns[MYNN_FAST_MATH": ("2488.80029296875 * ", "realthln=pthl*(1.0f-ent_exp)+thl[base+k]*ent_exp;"),
}


def unexpected(label: str, row: dict) -> list[str]:
    """What ``row`` found beyond the places above; the witness keeps its grid and may show anything."""
    known = next((places for name, places in KNOWN.items() if label.startswith(name)), ())
    return [] if label == ".".join(WITNESS) else [f for f in row["fused_otherwise"] if not any(k in f for k in known)]


_WORD = re.compile(r'"(?:\\.|[^"\\])*"|0[xX][0-9a-fA-F]*\.?[0-9a-fA-F]*(?:[pP][+-]?\d+)?[uUlLfF]*'
                   r'|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?[A-Za-z]*|[A-Za-z_]\w*'
                   r"|<<=|>>=|->|\+\+|--|<<|>>|[-+*/%&|^=!<>]=|&&|\|\||::|\S")
_NAMES = ("nz", "ny", "nx", "ncol", "n")
_GRID_LINE = re.compile(r"\s*#\s*define\s+(?:GPUWM_SHAPE_N[XYZ]\s+\d+|MYNN_RUNTIME_COLUMNS\s+1)\s*$")


def words(source: str) -> list[tuple[str, bool]]:
    """``(text, belongs to the grid)`` of every directive and every word of ``source``, comments left out."""
    source = re.sub(r"//[^\n]*|/\*.*?\*/", lambda m: "\n" * m[0].count("\n") or " ", source, flags=re.S)
    out, code = [], []

    def flush():
        found = _WORD.findall("\n".join(code))
        code.clear()
        i = 0
        while i < len(found):
            # specialize_source writes "constexpr int nx = 584;" and renames the parameter
            if found[i:i + 2] == ["constexpr", "int"] and found[i + 2] in _NAMES and found[i + 5] == ";" \
                    and found[i + 4].isdigit():
                out.extend((word, True) for word in found[i:i + 6])
                i += 6
                continue
            out.append((found[i], False))
            i += 1

    lines = iter(source.split("\n"))
    for line in lines:
        if not line.lstrip().startswith("#"):
            code.append(line)
            continue
        flush()
        while line.endswith("\\"):
            line += "\n" + next(lines)
        out.append((line, bool(_GRID_LINE.match(line))))
    flush()
    return out


def laid_out(source: str) -> tuple[str, list[str], dict[int, int]]:
    """The source with one word a line, its words without the grid, and which of those stands on which line."""
    text, plain, place, line = [], [], {}, 1
    for word, grid in words(source):
        if not grid:
            place[line] = len(plain)
            plain.append(re.sub(r"^gpuwm_runtime_(\w+)$", r"\1", word))
        text.append(word)
        line += word.count("\n") + 1
    return "\n".join(text) + "\n", plain, place


_SECTION = re.compile(r"\.section\s+\.text\.([\w$]+)")
_LINE = re.compile(r'//##\s+File\s+"[^"]*",\s+line\s+(\d+)')
_INSTRUCTION = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)\s+([^;]+);")
_REGISTER = re.compile(r"^[-|~+]*(U?R\d+)\b")


def products(sass: str, place: dict[int, int], plain: list[str], arrays: dict[str, str] = {}) -> dict[str, dict]:
    """``{kernel: {product: {"fused", "separate"}}}`` of every product that ends in a sum.

    A product is named by its two factors, twice: by the word of the source at which each factor is made, with the calls
    that lead there, and by what the factor consists of (an element of an array by the words that read it or by the
    argument its address comes from, a computed factor by its own parts). Copies of an unrolled loop are one product
    either way, and register numbers do not matter. The second name also holds where the compiler computes a shared factor
    in another statement.
    """
    out, kernel, at, pending, made, origin = defaultdict(lambda: defaultdict(set)), None, (-1,), [], {}, {}

    def names(value):
        found = _REGISTER.match(value)
        if found is None:
            return (value.strip("-|~+"),) * 2
        return made[found[1]][0] if found[1] in made else ("?", "?")

    def product(values):
        return tuple((way, *sorted(names(value)[way] for value in values)) for way in (0, 1))

    def parts(kind, found):
        text = f"{kind}({','.join(sorted(found))})"
        return text if len(text) < 400 else f"{kind}:{hashlib.sha256(text.encode()).hexdigest()[:16]}"

    def rounded(values):    # products that were rounded before they went into a sum
        for value in values:
            register = _REGISTER.match(value)
            for name in (made.get(register[1], ((), None))[1] or ()) if register else ():
                out[kernel][name].add("separate")

    for text in sass.splitlines():
        found = _SECTION.search(text)
        if found:
            kernel, at, pending, made, origin = found[1], (-1,), [], {}, {}
            continue
        found = _LINE.search(text)
        if found:
            pending.append(int(found[1]))       # the innermost place comes first, then the calls around it
            continue
        found = _INSTRUCTION.search(text)
        if not found or kernel is None:
            continue
        if pending:
            at, pending = tuple(place.get(line, -1) for line in pending), []
        kind = found[1].split(".")[0].removeprefix("U").removesuffix("32I")
        values = [value.strip().replace(".reuse", "") for value in found[2].split(",")]
        target = _REGISTER.match(values[0])
        if target is None:
            continue
        come = {arrays[offset] for offset in re.findall(r"c\[0x0\]\[(0x[0-9a-f]+)\]", found[2]) if offset in arrays}
        come = come.union(*(origin.get(register, ()) for register in re.findall(r"\bU?R\d+\b", ",".join(values[1:]))))
        upper = re.sub(r"\d+$", lambda number: str(int(number[0]) + 1), target[1])
        wide = ".64" in found[1] or "WIDE" in found[1] or kind.startswith("D")
        origin[target[1]] = set() if kind.startswith("LD") and "desc[" in found[2] or kind == "LDG" else come
        if wide:
            origin[upper] = origin[target[1]]
        if kind in ("FFMA", "DFMA") and values[-1] == "-RZ":
            kind, values = "FMUL" if kind == "FFMA" else "DMUL", values[:-1]
        if kind in ("FADD", "DADD") and values[-1].strip("-+") in ("RZ", "URZ"):
            kind, values = "MOV", values[:2]
        here, named = kind + "".join(f"@{i}" for i in at), None
        if kind == "MOV" or kind == "R2UR" or ".MOV" in found[1]:
            source = _REGISTER.match(values[-1])
            made[target[1]] = made.get(source[1], ((here, here), None)) if source else (names(values[-1]), None)
            continue
        if kind in ("FMUL", "DMUL"):
            named = product(values[1:3])
            consists = parts("mul", [names(value)[1] for value in values[1:3]])
        elif kind in ("FFMA", "DFMA"):
            for name in product(values[1:3]):
                out[kernel][name].add("fused")
            rounded(values[3:4])
            # The sum of two products is one value, whichever of them is fused.
            consists = parts("add", [parts("mul", [names(value)[1] for value in values[1:3]]), names(values[3])[1]])
        elif kind in ("FADD", "DADD"):
            rounded(values[1:3])
            consists = parts("add", [names(value)[1] for value in values[1:3]])
        elif kind == "LDC":
            here = consists = values[1]
        else:
            consists = here
            if kind.startswith("LD"):
                read = element(plain, at[0])
                here = here if read else f"{'/'.join(sorted(come)) or '?'} at {here}"
                consists = read or here
        made[target[1]] = ((here, consists), named)
        if wide:
            made[upper] = ((here + "+1", consists + "+1"), None)
    return out


def element(plain: list[str], at: int) -> str:
    """The array element read at the word ``at``: the compiler gives the last word of its index."""
    if at < 0 or at + 1 >= len(plain) or plain[at + 1] != "]":
        return ""
    depth, i = 1, at
    while depth:
        depth += {"]": 1, "[": -1}.get(plain[i], 0)
        i -= 1
    return "".join(plain[i:at + 2])


def arguments(plain: list[str], kernel: str, arch: str) -> dict[str, str]:
    """``{offset in the constant bank: name}`` of the arrays ``kernel`` takes."""
    i = next(i for i, word in enumerate(plain) if word == kernel and plain[i + 1] == "(")
    offset, out, item = FIRST_ARGUMENT[arch], {}, []
    for word in plain[i + 2:]:
        if word not in (",", ")"):
            item.append(word)
            continue
        size = 8 if "*" in item or {"size_t", "double"} & set(item) else 4
        offset += -offset % size
        if "*" in item:
            out[hex(offset)] = item[-1]
        offset, item = offset + size, []
        if word == ")":
            return out


def own_text(plain: list[str], kernel: str) -> str:
    """Digest of what ``kernel`` is built from: its own words and everything of the unit outside the other kernels."""
    keep, i = [], 0
    while i < len(plain):
        if plain[i] != "__global__":
            keep.append(plain[i])
            i += 1
            continue
        body = plain.index("{", i)
        depth, end = 0, body
        while True:
            depth += {"{": 1, "}": -1}.get(plain[end], 0)
            end += 1
            if not depth:
                break
        if kernel in plain[i:body]:
            keep.extend(plain[i:end])
        i = end
    return hashlib.sha256("\n".join(keep).encode()).hexdigest()[:16]


def forms() -> dict[str, tuple]:
    """``{label: (kernel, text with the grid, text at launch, options)}`` of everything fast mode launches without its grid."""
    for name in [key for key in os.environ if key.startswith(("GPUWM_", "ARWEN_"))]:
        del os.environ[name]
    os.environ.update(GPUWM_FAST_DEFAULTS="1", GPUWM_NUMERICS="fast")     # what every door of the engine sets
    from gpuwm.core import kernel_shape, kernels
    from gpuwm.early_physics import final_request

    out = {}

    def pair(label, unit, kernel, grid, launch):
        texts = [kernels.module_source_int_defines(unit, d) if d else kernels.module_source(unit) for d in (grid, launch)]
        built = [final_request(label, kernels._strict_words(unit, text), kernels.module_options(unit), unit + ".cu", "direct")
                 for text in texts]
        assert built[0][2] == built[1][2], label
        out[label] = (kernel, built[0][1], built[1][1],
                      tuple(o for o in built[1][2] if not o.startswith(("-I", "-arch", "--gpu-arch"))))

    whole = tuple(zip(kernel_shape._KEYS, GRID))
    for unit, kernel in (*sorted(kernel_shape.GRID_AT_LAUNCH), ("advection", "flux_div_scalar"), WITNESS):
        pair(f"{unit}.{kernel}", unit, kernel, whole, ())
    # The columns of MYNN: the forms a forecast launches, warm steps with the row pitch of the plane.
    columns = tuple(zip(kernel_shape._KEYS, (GRID[0], 1, 136072)))
    fast, gsd, pitch, plus = ("MYNN_FAST_MATH", 1), ("MYNN_GSD41", 1), ("MYNN_PITCHED", 1), ("ARWEN_PLUS_MYNN", 1)
    mass, heat = ("MYNN_COLUMN_MASS", 1), ("MYNN_FILL_HEAT_ONCE", 1)
    for unit, kernel, base in (
            ("mynn_pbl", "mynn_dmp_mf_columns", (gsd, fast, plus, mass)),
            ("mynn_pbl", "mynn_tendencies_columns", (gsd, fast, plus, mass, heat)),
            ("mynn_pbl", "mynn_dmp_mf_columns", (gsd, fast, mass)), ("mynn_pbl", "mynn_tendencies_columns", (gsd, fast, mass, heat)),
            ("mynn_pbl", "mynn_dmp_mf_columns", (gsd, fast)), ("mynn_pbl", "mynn_tendencies_columns", (gsd, fast)),
            ("mynn_pbl", "mynn_dmp_mf_columns", (fast,)), ("mynn_pbl", "mynn_tendencies_columns", (fast,)),
            ("mynn_pbl", "mynn_dmp_mf_columns", (fast, pitch)), ("mynn_pbl", "mynn_tendencies_columns", (fast, pitch)),
            ("mynn_pbl_v61", "mynn_tendencies_columns", (fast, heat)),
            ("mynn_pbl_v61", "mynn_tendencies_columns", (fast, heat, pitch))):
        launch = kernel_shape.mynn_tier(unit, base + columns)
        assert launch != base + columns, (unit, base)
        pair(f"{unit}.{kernel}[{','.join(k for k, _ in base)}]", unit, kernel, base + columns, launch)
    return out


def headers(library: Path) -> tuple[str, ...]:
    """The CUDA headers of the compiler's own version, where a wheel puts them."""
    root = library.resolve().parent.parent
    return tuple(f"-I{p}" for p in (root / "include", root.parent / "cuda_runtime" / "include") if (p / "cuda.h").is_file()
                 or (p / "cuda_runtime.h").is_file())


def compare(form: tuple, arch: str, library: Path, nvdisasm: Path) -> dict:
    """One kernel for one card generation: how many products both forms have, and which of them are fused otherwise."""
    from tools.cuda_rounding_native import compile_sass
    kernel, *texts, options = form
    options = (*options, f"-arch={arch}", "--generate-line-info", *headers(library))
    found, seen = [], []
    for text in texts:
        source, plain, place = laid_out(text)
        seen.append(plain)
        found.append(products(compile_sass(source, options, nvrtc_library=library, nvdisasm=nvdisasm), place, plain,
                              arguments(plain, kernel, arch))[kernel])
    if seen[0] != seen[1]:
        raise ValueError(f"{kernel}: the two forms differ in more than the grid")
    both = {product for product in set(found[0]) & set(found[1]) if not any("?" in str(part) for part in product)}
    other = {product for product in both if not found[0][product] & found[1][product]}
    # One name for several products (a loop copied in one form, loads the compiler gives one place): some are, some are not.
    unclear = {product for product in both if found[0][product] != found[1][product]} - other
    by_place = [{p for p in f if p[0] == 0} for f in found]
    return {"text": own_text(seen[0], kernel), "products": len(by_place[0] & by_place[1]),
            "in_one_form_only": len(by_place[0] ^ by_place[1]),
            "unclear": sorted(" * ".join(product[1:]) for product in unclear if product[0] == 0),
            "fused_otherwise": sorted(f"{' * '.join(product[1:])} in {where(seen[0], product)}" for product in other)}


def where(plain: list[str], product: tuple) -> str:
    """The statements a product's factors are made in."""
    found, ends = {}, (";", "{", "}")
    for at in map(int, re.findall(r"@(\d+)", " ".join(product[1:]))):
        first = next((i + 1 for i in range(at - 1, -1, -1) if plain[i] in ends or plain[i].startswith("#")), 0)
        last = next(i for i in range(at, len(plain)) if plain[i] in ends)
        found["".join(plain[first:last + 1])] = None
    return " ".join(found)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--compiler", action="append", default=[], metavar="VERSION=LIBRARY")
    parser.add_argument("--nvdisasm", type=Path)
    parser.add_argument("--texts", action="store_true", help="print the digest of each kernel's own text and compile nothing")
    parser.add_argument("--arch", action="append", choices=ARCHITECTURES)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--receipt", type=Path, default=RECEIPT)
    args = parser.parse_args(argv)
    if args.texts:
        print(json.dumps({label: own_text(laid_out(form[2])[1], form[0]) for label, form in forms().items()}))
        return 0
    if not args.compiler or args.nvdisasm is None:
        parser.error("name a compiler and nvdisasm, or ask for --texts")
    receipt = json.loads(args.receipt.read_text(encoding="utf-8")) if args.receipt.is_file() else {"compilers": {}}
    receipt["grid"], wrong, texts = list(GRID), [], forms()
    for item in args.compiler:
        version, library = item.split("=", 1)
        jobs = [(label, arch) for arch in args.arch or ARCHITECTURES for label in texts]
        with ThreadPoolExecutor(args.jobs) as pool:
            rows = list(pool.map(lambda job: compare(texts[job[0]], job[1], Path(library), args.nvdisasm), jobs))
        for (label, arch), row in zip(jobs, rows):
            receipt["compilers"].setdefault(version, {}).setdefault(arch, {})[label] = row
            if unexpected(label, row):
                wrong.append((version, arch, label, unexpected(label, row)))
            print(version, arch, label, row["products"], "products,", row["in_one_form_only"], "in one form only,",
                  len(row["unclear"]), "unclear, fused otherwise:", row["fused_otherwise"] or "none", flush=True)
    args.receipt.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for version, arch, label, beyond in wrong:
        print(f"FUSED OTHERWISE: {label} for {arch} with {version}: {beyond}", file=sys.stderr)
    return int(bool(wrong))


if __name__ == "__main__":
    raise SystemExit(main())
