#!/usr/bin/env python3
"""Build the tangent-linear and adjoint of GFS v17 Noah-MP (gpuwm.core.noahmp_gfs) with the engine's generator.

    python tools/ad/gfsv17/noahmp_twin.py            write gpuwm/ad/gfsv17/noahmp/
    python tools/ad/gfsv17/noahmp_twin.py --check    regenerate into a temporary folder; fail on any byte that differs

THE INPUT.  The forward kernel text the engine compiles (gpuwm/core/kernels/noahmp_gfs/noahmp_gfs_gen.cuh, its bytes
untouched) followed by one generated entry, ``noahmpdrv_run_flat``: the forward entry ``noahmpdrv_run_kernel``'s
own call of ``nmp_drv::noahmpdrv_run`` with every ``A->name`` of its argument struct made a kernel parameter of the
same name and type.  The generator (tools/ad/cuda-ad-gen) differentiates parameters, not fields of a struct behind
a pointer, so the flat entry is what gives each noahmpdrv_run array its own tangent and adjoint.  The derivative is
of the same column body, called the same way.

ROLES.  Every real_t array is active: noahmpdrv_run's ``intent(in)`` arrays (the atmosphere, radiation, precipitation
and the fixed land fields) are ``in``; every other real_t array is ``inout``, including the ``intent(out)`` ones,
because the forward leaves a column it does not run (``flag_iter .and. dry`` false) as it was, so an output there
is the identity of its input, and a chained surface pass must see that.  Integer and logical arrays, scalars and
the tables are passive.

WIDENING.  Fortran functions of noahmpdrv.F90 and sfc_diff.f that return ``real(kind_phys)`` / ``kind_dbl_prec``
were transcribed with ``(double)`` casts.  In the binary64 twin real_t is double, so ``--allow-widening`` (the
generator's opt-in that keeps the derivative through such casts) changes nothing in the values.

PIN.  Every generated file names the forward text's sha256 (gpuwm.core.noahmp_gfs source, before the glibc
prelude the strict build prepends).  tests/test_ad_gfsv17_noahmp_pins.py fails the moment the forward changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
FWD = ROOT / "gpuwm" / "core" / "kernels" / "noahmp_gfs" / "noahmp_gfs_gen.cuh"
LAYOUT = ROOT / "gpuwm" / "core" / "kernels" / "noahmp_gfs" / "noahmp_gfs_layout.json"
OUT = ROOT / "gpuwm" / "ad" / "gfsv17" / "noahmp"
CRATE = ROOT / "tools" / "ad" / "cuda-ad-gen"
STEM = "noahmp_gfs"
FLAT = "noahmpdrv_run_flat"
SOURCE_LABEL = "gpuwm/core/kernels/noahmp_gfs/noahmp_gfs_gen.cuh"
NOTICE = ("generated from gpuwm/core/kernels/noahmp_gfs/noahmp_gfs_gen.cuh, a transcription of ufs-community "
          "ccpp-physics 8b1a00854f Noah-MP (noahmpdrv, module_sf_noahmplsm, module_sf_noahmp_glacier, sfc_diff "
          "stability; Apache-2.0, NOTICE-ccpp-physics.txt beside it), and carries that notice")


def forward_text() -> str:
    return FWD.read_text(encoding="utf-8")


def forward_sha256() -> str:
    return hashlib.sha256(forward_text().encode("utf-8")).hexdigest()


def _ctype(f: dict) -> str:
    ct = f["ctype"]
    if f["kind"] == "scalar":
        return f"{ct} {f['name']}"
    if f["kind"] == "scalar_ptr":
        return f"{ct}* {f['name']}"
    const = "const " if (f["intent"] == "in" or ct in ("int", "bool")) else ""
    return f"{const}{ct}* __restrict__ {f['name']}"


def flat_entry(src: str, layout: dict) -> str:
    """The forward entry's call, with the argument struct's fields as parameters."""
    m = re.search(r'extern "C" __global__ void noahmpdrv_run_kernel\(const NmpTables\* tb, const NmpFpvs\* fp, '
                  r'const NmpDrvArgs\* A\) \{\n(.*?)\n\}\n', src, re.S)
    if not m:
        raise SystemExit("noahmp_twin: the forward entry noahmpdrv_run_kernel is not where the twin expects it")
    body = m.group(1)
    names = [f["name"] for f in layout["drv_args"]]
    fields = set(re.findall(r"A->(\w+)", body))
    if not fields <= set(names):
        raise SystemExit(f"noahmp_twin: the forward entry reads fields the layout lacks: {sorted(fields - set(names))}")
    body = re.sub(r"A->(\w+)", r"\1", body)
    params = ",\n    ".join(["const NmpTables* tb", "const NmpFpvs* fp"] + [_ctype(f) for f in layout["drv_args"]])
    return (f"\n// ---- twin entry (tools/ad/gfsv17/noahmp_twin.py): noahmpdrv_run_kernel's call, struct fields as "
            f"parameters ----\nextern \"C\" __global__ void {FLAT}(\n    {params}) {{\n{body}\n}}\n")


def roles(layout: dict) -> dict:
    r = {}
    for f in layout["drv_args"]:
        if f["kind"] == "array" and f["ctype"] == "real_t":
            r[f["name"]] = "in" if f["intent"] == "in" else "inout"
        elif f["kind"] == "array" or f["kind"] == "scalar_ptr":
            r[f["name"]] = "passive_ptr"
        else:
            r[f["name"]] = "passive_scalar"
    r["tb"] = r["fp"] = "passive_ptr"
    return r


def find_cargo() -> str | None:
    sys.path.insert(0, str(ROOT))
    from gpuwm.bridges import cargo_executable
    return cargo_executable()


def build_generator(target: Path) -> Path:
    cargo = find_cargo()
    if cargo is None:
        raise SystemExit("noahmp_twin: no cargo; pass --generator PATH to a built cuda-ad-gen")
    subprocess.run([cargo, "build", "--release", "--locked", "--offline", "--quiet",
                    "--manifest-path", str(CRATE / "Cargo.toml")],
                   check=True, env={**os.environ, "CARGO_TARGET_DIR": str(target)})
    return target / "release" / ("cuda-ad-gen.exe" if os.name == "nt" else "cuda-ad-gen")



# ---- held_phase_change regularization (Item #19.2, opt-in via -DNOAHMP_HELD_PHASE_CHANGE=1) -----------------
_SUPERCOOL_ANCHOR = """          supercool[((j)-(((-nsnow)+1)))] = ((supercool[((j)-(((-nsnow)+1)))]*dzsnso[((j)-(((-nsnow)+1)))])*RL(1000.0));
        }
      }
    }
  }"""

_HELD_PHASE_CHANGE_BLOCK = """
#ifdef NOAHMP_HELD_PHASE_CHANGE
  {
    int _n1_hpc = ((nsoil) - (1) + (1)) / (1);
    for (j = 1; _n1_hpc > 0; --_n1_hpc, j += (1)) {
      supercool[((j)-(((-nsnow)+1)))] = ad_t(ad::ad_val(supercool[((j)-(((-nsnow)+1)))]));
    }
  }
#endif"""


def _inject_held_phase_change(path: Path) -> None:
    """Mechanically inject opt-in -DNOAHMP_HELD_PHASE_CHANGE guard into generated TL/AD source.

    Holds soil supercooled liquid-water equilibrium ``supercool[j]`` passive in ``nmp_lsm::phasechange``
    along the forward trajectory, removing the explicit-Euler ``(tfrz - stc)^(-1/bexp - 1)`` linear
    instability near 273.15 K while leaving warm snow-free columns and all primal values untouched.
    Applied identically to both TL and AD generated files so the pair remains an exact transpose.
    """
    text = path.read_text(encoding="utf-8")
    n = text.count(_SUPERCOOL_ANCHOR)
    if n != 1:
        raise SystemExit(f"noahmp_twin: expected 1 supercool anchor in {path.name}, found {n}")
    path.write_text(text.replace(_SUPERCOOL_ANCHOR, _SUPERCOOL_ANCHOR + _HELD_PHASE_CHANGE_BLOCK, 1), encoding="utf-8", newline="\n")




def _inject_fast_fp32_support(path: Path) -> None:
    """Mechanically inject opt-in pure-FP32 (-DAD_PURE_FP32=1) and persistent-grid (-DNMP_PERSISTENT_GRID=1)
    guards with warp re-convergence before reverse_sweep into cuda-ad-gen's noahmp_gfs_{tl,ad}.cu.
    Strict binary64 default is byte-for-byte unchanged when those macros are not defined."""
    text = path.read_text(encoding="utf-8")
    is_ad = path.name.endswith("_ad.cu")

    # 0. ad_wide_t in TL uses Dual<ad_scalar_t> when AD_PURE_FP32 is defined (zero .f64 ops)
    old_wide = "using ad_wide_t = ad::Dual<double>;"
    new_wide = (
        "#ifdef AD_PURE_FP32\n"
        "using ad_wide_t = ad::Dual<ad_scalar_t>;\n"
        "#else\n"
        "using ad_wide_t = ad::Dual<double>;\n"
        "#endif"
    )
    if old_wide in text and "#ifdef AD_PURE_FP32\nusing ad_wide_t" not in text:
        assert text.count(old_wide) == 1
        text = text.replace(old_wide, new_wide, 1)

    # 1. NmpFpvs struct uses real_t when AD_PURE_FP32 is defined (zero .f64 table loads)
    old_fpvs = "struct NmpFpvs { double c1xpvs, c2xpvs; double tbpvs[7501]; };"
    new_fpvs = (
        "#ifdef AD_PURE_FP32\n"
        "struct NmpFpvs { real_t c1xpvs, c2xpvs; real_t tbpvs[7501]; };\n"
        "#else\n"
        "struct NmpFpvs { double c1xpvs, c2xpvs; double tbpvs[7501]; };\n"
        "#endif"
    )
    if old_fpvs in text and "#ifdef AD_PURE_FP32\nstruct NmpFpvs" not in text:
        assert text.count(old_fpvs) == 1
        text = text.replace(old_fpvs, new_fpvs, 1)

    # 2. nmp_nint(ad_wide_t) avoids double ::round in AD_PURE_FP32
    old_nint = "__device__ inline int nmp_nint(ad_wide_t x) { return (int)round(x); }"
    new_nint = (
        "#ifdef AD_PURE_FP32\n"
        "__device__ inline int nmp_nint(ad_wide_t x) { return (int)roundf((float)ad::ad_val(x)); }\n"
        "#else\n"
        "__device__ inline int nmp_nint(ad_wide_t x) { return (int)round(x); }\n"
        "#endif"
    )
    if old_nint in text and "#ifdef AD_PURE_FP32\n__device__ inline int nmp_nint" not in text:
        assert text.count(old_nint) == 1
        text = text.replace(old_nint, new_nint, 1)

    # 3. Persistent thread-pool grid loop (#ifdef NMP_PERSISTENT_GRID) with __syncwarp() before reverse_sweep
    old_entry = (
        "  int col = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "  if (col >= im) return;\n"
        "  NmpState ms; ms.tb = tb; ms.fp = fp;\n"
    )
    if old_entry in text and "#ifdef NMP_PERSISTENT_GRID" not in text:
        idx = text.index(old_entry)
        call_start = idx + len(old_entry)
        call_end = text.index("\n", call_start)
        call_line = text[call_start:call_end]
        assert "nmp_drv::noahmpdrv_run(" in call_line, f"unexpected call line: {call_line[:80]}"
        if is_ad:
            new_block = (
                "#ifdef NMP_PERSISTENT_GRID\n"
                "  const int _nmp_tid = blockIdx.x * blockDim.x + threadIdx.x;\n"
                "  const int _nmp_stride = gridDim.x * blockDim.x;\n"
                "  NmpState ms; ms.tb = tb; ms.fp = fp;\n"
                "  for (int _nmp_base = 0; _nmp_base < im; _nmp_base += _nmp_stride) {\n"
                "    const int col = _nmp_base + _nmp_tid;\n"
                "    if (col < im) {\n"
                f"    {call_line}\n"
                "    }\n"
                "    __syncwarp();\n"
                "    if (col < im) {\n"
                "      _ad_tape.reverse_sweep(_ad_grad_inputs, _ad_use_atomic == 1, _ad_use_atomic == 2);\n"
                "      _ad_tape.reset();\n"
                "    }\n"
                "    __syncwarp();\n"
                "  }\n"
                "#else\n"
                + old_entry + call_line + "\n"
                "#endif"
            )
        else:
            new_block = (
                "#ifdef NMP_PERSISTENT_GRID\n"
                "  const int _nmp_tid = blockIdx.x * blockDim.x + threadIdx.x;\n"
                "  const int _nmp_stride = gridDim.x * blockDim.x;\n"
                "  NmpState ms; ms.tb = tb; ms.fp = fp;\n"
                "  for (int _nmp_base = 0; _nmp_base < im; _nmp_base += _nmp_stride) {\n"
                "    const int col = _nmp_base + _nmp_tid;\n"
                "    if (col < im) {\n"
                f"    {call_line}\n"
                "    }\n"
                "  }\n"
                "#else\n"
                + old_entry + call_line + "\n"
                "#endif"
            )
        text = text[:idx] + new_block + text[call_end:]

    if is_ad:
        text = _inject_linear_sweep(text)
    path.write_text(text, encoding="utf-8", newline="\n")


def _inject_linear_sweep(text: str) -> str:
    """Give the fast pair a single recording kernel and two traversals of its edges."""
    def replace_once(old: str, new: str) -> None:
        nonlocal text
        if text.count(old) != 1:
            raise ValueError(f"noahmp_twin: missing or ambiguous AD anchor {old[:60]!r}")
        text = text.replace(old, new, 1)

    helper = Path(__file__).with_name("noahmp_sweep.cuh").read_text(encoding="utf-8")
    entry = 'extern "C" __global__\nvoid noahmpdrv_run_flat_ad('
    replace_once(entry, "#ifdef NMP_LINEAR_SWEEP\n" + helper + "#endif\n" + entry)
    # These kernel arguments hold input directions (float) for TL and the
    # per-input summation buffers (double) for AD. A leaf selects its own word.
    leaf_type = ("#ifdef NMP_LINEAR_SWEEP\nusing nmp_leaf_t = void;\n#else\n"
                 "using nmp_leaf_t = ad_scalar_t;\n#endif\n")
    replace_once(entry, leaf_type + entry)
    text, count = re.subn(r"ad_scalar_t\*( __restrict__)? (_ad_g(?:x)?_\w+)(?=,)",
                          r"nmp_leaf_t*\1 \2", text)
    if not count:
        raise ValueError("noahmp_twin: no input derivative arrays in generated AD signature")
    marker = "    ad::RevNode<ad_scalar_t>* _ad_tape_nodes,"
    replace_once(marker, "#ifdef NMP_LINEAR_SWEEP\n    double* _nmp_work,\n#endif\n" + marker)
    table = "    ad_scalar_t* _ad_grad_inputs["
    replace_once(table, "    nmp_leaf_t* _ad_grad_inputs[")
    guard = next(line for line in text.splitlines() if " _ad_guard{" in line)
    replace_once(guard, "#ifndef NMP_LINEAR_SWEEP\n" + guard + "\n#endif")
    sweep = "      _ad_tape.reverse_sweep(_ad_grad_inputs, _ad_use_atomic == 1, _ad_use_atomic == 2);"
    replace_once(sweep, "#ifdef NMP_LINEAR_SWEEP\n"
                 "      nmp_linear_sweep(_ad_tape, _ad_grad_inputs, _nmp_work, _ad_tape_max_threads, _ad_use_atomic == 3);\n"
                 "#else\n" + sweep + "\n#endif")
    return text


def generate(out_dir: Path, generator: Path) -> None:
    src = forward_text()
    layout = json.loads(LAYOUT.read_text(encoding="utf-8"))
    sha = forward_sha256()
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "noahmp_gfs_twin_input.cu"
        inp.write_text(src + flat_entry(src, layout), encoding="utf-8", newline="\n")
        spec = Path(td) / "spec.json"
        spec.write_text(json.dumps({FLAT: roles(layout)}, indent=1), encoding="utf-8", newline="\n")
        subprocess.run([str(generator), "--input", str(inp), "--kernel", FLAT, "--spec", str(spec),
                        "--out-dir", str(out_dir), "--scalar-type", "real_t", "--stem", STEM,
                        "--source-label", SOURCE_LABEL, "--source-sha256", sha, "--notice", NOTICE,
                        "--strip-comments", "--allow-widening"], check=True, stdout=subprocess.DEVNULL)
    for _suf in ("_tl.cu", "_ad.cu"):
        _inject_held_phase_change(out_dir / f"{STEM}{_suf}")
        _inject_fast_fp32_support(out_dir / f"{STEM}{_suf}")
    manifest = {
        "scheme": "noahmpdrv_run (GFS v17 Noah-MP, lsm 2), as gpuwm.core.noahmp_gfs runs it",
        "forward": SOURCE_LABEL, "forward_sha256": sha,
        "forward_layout": "gpuwm/core/kernels/noahmp_gfs/noahmp_gfs_layout.json",
        "forward_layout_sha256": hashlib.sha256(LAYOUT.read_bytes()).hexdigest(),
        "options": "GFS_V17_OPTIONS of gpuwm.core.noahmp_gfs (compiled in as NMP_OPT_* macros)",
        "kernel": FLAT, "stem": STEM, "notice": NOTICE,
        "generator": "tools/ad/cuda-ad-gen --allow-widening --strip-comments",
        "switches": "held along the trajectory: every comparison is on the recorded forward's values",
        "regularization": {
            "held_phase_change": (
                "opt-in (-DNOAHMP_HELD_PHASE_CHANGE=1): holds soil supercooled liquid-water "
                "equilibrium supercool[j] passive in nmp_lsm::phasechange along the forward "
                "trajectory; warm snow-free columns untouched (exact); exact TL/AD transpose pair"
            )
        },
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--generator")
    ap.add_argument("--print-input", action="store_true", help="write the generator's input to stdout and stop")
    a = ap.parse_args()
    if a.print_input:
        src = forward_text()
        sys.stdout.write(src + flat_entry(src, json.loads(LAYOUT.read_text(encoding="utf-8"))))
        return 0
    with tempfile.TemporaryDirectory() as td:
        gen = Path(a.generator) if a.generator else build_generator(Path(td) / "target")
        if not a.check:
            generate(OUT, gen)
            print(f"noahmp_twin: wrote {OUT.relative_to(ROOT)} (forward {forward_sha256()[:12]})")
            return 0
        tmp = Path(td) / "out"
        generate(tmp, gen)
        bad = [p.name for p in sorted(tmp.iterdir())
               if not (OUT / p.name).exists() or (OUT / p.name).read_bytes() != p.read_bytes()]
        if bad:
            print("noahmp_twin --check: differs: " + ", ".join(bad))
            return 1
        print("noahmp_twin --check: ok")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
