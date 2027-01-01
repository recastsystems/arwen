#!/usr/bin/env python3
"""Prove that every kernel image the wheels ship is one this source tree can still ask for, and drop the ones it cannot.

A pack row holds the digest of the source its image was built from, not the text.  The loader compares that digest with
the source a run composes; when they differ the run compiles, and nothing is said about the row.  THE BREAKAGE (3.0.17
and 3.0.18, counted 19 Dec 2026): 506 of the 2,270 rows of the 13.4.92 compiler pack and 16 of the 236 rows of the CUDA
12 pack matched no source of the tree.  UDM, RCON, ISHMAEL, Deng, GRIMS and several Noah forms had images in the wheel
and compiled at every first run all the same.  The rebuild steps dropped a row only when its digest was on a list of
known old sources, so a source nobody had listed stayed.

This works the other way round: a row stays only with a proof.  ``tools/kernel_pack_sources.json`` names, for each source
digest the shipped packs hold, the call in this tree that composes that source (:data:`COMPOSERS`), in the arithmetic mode
it is composed in (:data:`MODES`).  The check runs every call again, on the CPU, with CuPy's compiler door replaced by a
recorder, and compares digests.  Two kinds of source are not whole texts of ours: a CuPy elementwise or reduction kernel
wraps our operation in CuPy's code (the call returns the kernel object and the proof is the digest of its name and
operation), and CuPy's own kernels (their names start with ``cupy_``, read from the image) change with CuPy, not here.

    python tools/kernel_pack_sources.py --check                       # what tests/test_kernel_pack_sources.py runs
    python tools/kernel_pack_sources.py --check --recordings ...      # and that the packs answer these recordings
    python tools/kernel_pack_sources.py --prune                       # rewrite the shipped packs without the stale rows
    python tools/kernel_pack_sources.py --write [--recordings ...]    # find the calls again after packs are rebuilt

``--write`` finds calls among the loaders' own variants (:func:`candidates`).  A source no candidate makes is reported,
never recorded: add its loader to :data:`COMPOSERS` and :func:`candidates`.  ``--recordings`` (GPUWM_AOT_RECORD catalogs)
gives it the texts of the elementwise kernels.

The other direction is checked too (:func:`unserved_doors`): every request the default doors' recordings make
(``tools/firstrun_doors.json``) has a row on every shipped architecture.  THE BREAKAGE (3.1.4, caught before the release):
``--prune`` dropped 57 texts that recorded default starts ask for, because no candidate composed them, and ``--check``
then had only the rows that were left to look at and passed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LEDGER = Path(__file__).resolve().with_suffix(".json")
SCHEMA = "gpuwm-kernel-pack-sources-v1"

#: The process settings a source is composed under.  ``door`` is a forecast started by ``gpuwm go`` or ``gpuwm run``.
MODES = {
    "door": {"GPUWM_WRF_EXACT": "0", "GPUWM_NUMERICS": "fast", "GPUWM_FAST_DEFAULTS": "1"},
    # the same door once a forecast has taken ArWen+ (gpuwm.core.arwen_plus.on): the units with its fused bodies
    "door-plus": {"GPUWM_WRF_EXACT": "0", "GPUWM_NUMERICS": "fast", "GPUWM_FAST_DEFAULTS": "1", "ARWEN_PLUS": "1",
                  "GPUWM_FWD_SPEED_ALL": "1"},
    # the same door with GPUWM_BINARY32=0: every other fast part on, the kernels in their binary64 words
    "door-binary64": {"GPUWM_WRF_EXACT": "0", "GPUWM_NUMERICS": "fast", "GPUWM_FAST_DEFAULTS": "1", "GPUWM_BINARY32": "0"},
    "fast": {"GPUWM_WRF_EXACT": "0", "GPUWM_NUMERICS": "fast"},
    # the forward units of a run with an attached adjoint, which leaves out Noah's freezing-rain limit (gpuwm.core.noah_rain.applies)
    # and its other fixes of the same lines (gpuwm.core.noah_precip_heat, noah_ice_snow)
    "adjoint": {"GPUWM_WRF_EXACT": "0", "GPUWM_NUMERICS": "fast", "GPUWM_NOAH_RAIN_LIMIT": "0", "GPUWM_NOAH_PRECIP_HEAT": "0",
                "GPUWM_NOAH_ICE_SNOW": "0"},
    # a plain door with a window attached (gpuwm.ad.torch.check): binary64 words and WRF's own saturation fits
    "door-adjoint": {"GPUWM_WRF_EXACT": "0", "GPUWM_NUMERICS": "fast", "GPUWM_FAST_DEFAULTS": "1", "GPUWM_BINARY32": "0",
                     "GPUWM_COLD_SATURATION": "0"},
    "strict": {"GPUWM_WRF_EXACT": "1", "GPUWM_NUMERICS": "strict", "GPUWM_WRF_GLIBC": "2.39"},
    "strict-2.43": {"GPUWM_WRF_EXACT": "1", "GPUWM_NUMERICS": "strict", "GPUWM_WRF_GLIBC": "2.43"},
}


def digest(text) -> str:
    return hashlib.sha256(text if isinstance(text, bytes) else text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------------------------------------
# Composing a source on the CPU (inside one process per mode).

class _Request(BaseException):
    """Carries the source out of a loader at the moment it asks the compiler."""

    def __init__(self, source, options=()):
        self.source = source.decode("utf-8") if isinstance(source, bytes) else source
        self.options = tuple(options or ())


def _record_compiler_requests():
    """Every way a loader reaches NVRTC raises :class:`_Request` in place of compiling; no device is opened."""
    import cupy
    from cupy.cuda import compiler
    sys.path.insert(0, str(ROOT))

    class Device:
        id = 0
        attributes = {"ComputeCapability": "120"}
        compute_capability = "120"

        def __init__(self, *_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def raw_module(code=None, *_args, **keywords):
        raise _Request(code if code is not None else keywords.get("code"), keywords.get("options", ()))

    def compile_source(source, options=(), *_args, **_keywords):
        raise _Request(source, options if isinstance(options, (tuple, list)) else ())

    cupy.cuda.Device, cupy.cuda.runtime.getDevice = Device, lambda: 0
    cupy.RawModule, cupy.RawKernel = raw_module, raw_module
    cupy.ElementwiseKernel, cupy.ReductionKernel = ElementwiseText, ReductionText
    for holder in (compiler, importlib.import_module("gpuwm.nvrtc_ptx_cache")):
        for name in ("_compile_with_cache_cuda", "compile_using_nvrtc", "_compile_using_nvrtc_no_warning",
                     "compile_program"):
            if hasattr(holder, name):
                setattr(holder, name, compile_source)


class KernelText:
    """The name and code of ours that one ``cupy.ElementwiseKernel`` or ``cupy.ReductionKernel`` was given."""

    built = None  # the last one: a factory may hand back a wrapper around it

    def __init__(self, *arguments, **keywords):
        KernelText.built = self
        given = dict(zip(self.NAMES, arguments), **keywords)
        self.name = given.get("name", "")
        self.parts = [str(given[key]) for key in self.CODE if given.get(key)]
        self.text = "\n".join([self.name, *self.parts])
        self.inputs = [item.split()[-1] for item in given.get("in_params", "").split(",") if item.strip()]

    def __call__(self, *arguments, **keywords):
        """A function that builds its kernel and launches it at once (gpuwm.core.refl._morrison_dry_binary32): only the text counts here."""

    def made(self, source) -> bool:
        """Whether CuPy built ``source`` from this kernel: its entry is named for it and holds our code."""
        return bool(re.search(rf"\bvoid\s+{re.escape(self.name)}\s*\(", source)) and all(
            part in source for part in self.parts)


class ElementwiseText(KernelText):
    NAMES = ("in_params", "out_params", "operation", "name")
    CODE = ("preamble", "operation")


class ReductionText(KernelText):
    NAMES = ("in_params", "out_params", "map_expr", "reduce_expr", "post_map_expr", "identity", "name")
    CODE = ("preamble", "map_expr", "reduce_expr")

    def made(self, source) -> bool:
        if super().made(source):
            return True
        # CuPy's two-pass form: <name>_pass1 maps and reduces with the inputs renamed in0, in1 ...; _pass2 only reduces.
        entry = re.search(rf"\bvoid\s+{re.escape(self.name)}_pass([12])\s*\(", source)
        if entry is None:
            return False
        *_, mapped, reduced = self.parts
        for index, name in enumerate(self.inputs):
            mapped = re.sub(rf"\b{name}\b", f"in{index}", mapped)
        return f"return {reduced};" in source and (entry[1] == "2" or mapped in source)


def _core(name):
    return importlib.import_module("gpuwm.core." + name)


def _pairs(defines):
    return tuple((key, value) for key, value in defines)


def _kernels(loader):
    def call(name, *defines):
        function = getattr(_core("kernels"), loader)
        return function(name, *(_pairs(item) for item in defines))
    return call


def _no_ftz(name, defines):
    return importlib.import_module("gpuwm.core.kernels.no_ftz").load_module_no_ftz(name, _pairs(defines))


def _joined_acoustic(mapped, frame, sumflux, *shape):
    """``shape``: (nz, ny, nx) of a domain with map factors (gpuwm.core.acoustic specialises the column entry)."""
    fusion, kernel_shape = _core("acoustic_fusion"), _core("kernel_shape")
    unit = fusion.joined_unit(fusion.acoustic_source(), mapped, frame, sumflux, ("-std=c++17", "-arch=sm_120"))[0]
    return kernel_shape.specialize_source(
        "acoustic", unit, kernel_shape.shape_defines("acoustic", "advance_w_phi_msf", shape),
        functions=(fusion.COLUMN_ENTRY,)) if shape else unit


def _joined_uv(mapped, frame, sumflux, *shape):
    """The joined unit up to its u/v entry, with that entry's row-by-row body (gpuwm.core.acoustic_fusion._mapped_uv)."""
    return _factory("core.acoustic_fusion", "_mapped_uv", _joined_acoustic(mapped, frame, sumflux, *shape))


def _joined_uv_pairs(mapped, frame, sumflux):
    """The second unit of the same u/v entry, by row pairs, which a wide domain launches."""
    fusion, unit = _core("acoustic_fusion"), _joined_acoustic(mapped, frame, sumflux)
    entry = unit.index(f"void {fusion.UV_ENTRY}(")
    return unit[:unit.index("{", entry)] + fusion._MAPPED_UV_BODY.replace("{coordinates}", fusion._UV_PAIRS)


def _mean_uv(first, paired, mapped, frame, sumflux, *shape):
    """The u/v entry that also sums the winds of a stage, by rows or by row pairs (gpuwm.core.acoustic_fusion._mean_uv_kernel)."""
    unit = _joined_acoustic(mapped, frame, sumflux, *shape)
    entry = unit.index(f"void {_core('acoustic_fusion').UV_ENTRY}(")
    return _factory("core.acoustic_fusion", "_mean_uv_kernel", unit[:unit.index("{", entry)], first, paired)


def _thompson_aerosol_f32(unit):
    return _core("thompson_f32").rewrite_aerosol_source(unit, _core("kernels")._KDIR)


def _tuples(item):
    """``item`` of a call, written as JSON, with its lists as the tuples the loaders key their caches on."""
    return tuple(map(_tuples, item)) if isinstance(item, list) else item


def _factory(module, function, *arguments, **keywords):
    """A source assembler, a module loader or a CuPy kernel factory of its own module, past its result cache."""
    target = getattr(importlib.import_module("gpuwm." + module), function)
    while hasattr(target, "__wrapped__"):
        target = target.__wrapped__
    KernelText.built = None
    result = target(*map(_tuples, arguments), **keywords)
    # A factory that keeps its kernel builds none the second time: the text of its first call is the answer.
    key = json.dumps([module, function, *arguments, *([keywords] if keywords else [])])
    if KernelText.built:
        _BUILT[key] = KernelText.built
    return _BUILT.get(key, result)


def _scalar_pack(count, weno, order, ordered, occupied=False):
    """The tracer batch of ``count`` scalars (gpuwm.core.scalar_pack._kernel) in each of its layouts."""
    return _factory("core.scalar_pack", "_kernel", "scalar_pack_stage", count, weno, order, ordered=ordered,
                    **({"occupied": True} if occupied else {}))


def _strip_unit():
    """The boundary strip's unit (gpuwm.core.lbc_nest_units._strip_kernel), without its module cache."""
    units = _core("lbc_nest_units")
    base = _core("kernels").module_source("lbc_state")
    return base[:base.index(units._KERNEL_HEAD)] + units._strip_source(base)


_BUILT: dict = {}


_CHECK_UNITS: dict = {}


def _rounding_check():
    if not _CHECK_UNITS:
        sys.path.insert(0, str(ROOT))
        from tools import cuda_rounding_check as check
        _CHECK_UNITS["composed"] = {unit.key: unit.source for unit in check.composed_units(ROOT)}
        _CHECK_UNITS["sites"] = check.inventory(ROOT)["compile_sites"]
    return _CHECK_UNITS


def _literal(file, entry):
    """The kernel source written out in ``file`` that defines ``entry`` (no line number: an edit above it moves nothing)."""
    for site in _rounding_check()["sites"]:
        if site["file"] == file and re.search(rf"\bvoid\s+{entry}\s*\(", site.get("source") or ""):
            return site["source"]
    raise KeyError(f"{file} writes out no kernel {entry}")


def _literal_kernel(file, name):
    """The elementwise kernel ``name`` written out in ``file``."""
    for site in _rounding_check()["sites"]:
        values = site.get("elementwise")
        if site["file"] == file and values and values["name"] == name:
            return ElementwiseText(values["in_params"], values["out_params"], values["operation"], name,
                                   preamble=values["preamble"])
    raise KeyError(f"{file} writes out no elementwise kernel {name}")


def _spec(module, name):
    """The elementwise kernel an ``_Elementwise`` of ``module`` makes at its first call (gpuwm.core.pbl_budget)."""
    return ElementwiseText(*getattr(importlib.import_module("gpuwm." + module), name)._spec)


def _adjoint_units(nz, held):
    import types
    from gpuwm.ad.regional import warm
    return dict(warm.units(types.SimpleNamespace(nz=nz), tuple(held)))


def _adjoint(precision, nz, held, name):
    """The derivative unit ``name`` of the regional adjoint (gpuwm.ad.regional.warm.units) in ``precision``."""
    from gpuwm.ad.regional.precision import use
    with use(precision):
        return _adjoint_units(nz, held)[name]()


#: name in the ledger -> the loader or assembler it runs.  ``call`` is for a factory or assembler of its own module,
#: ``composed`` for a unit tools/cuda_rounding_check.py assembles as its launcher does.
def _tempo(part):
    """The texts a forecast with TEMPO compiles: its columns, the radii of its clouds, and ArWen+'s fused columns, whose
    ``quick`` form a run of the hrrr_next suite takes.

    THE BREAKAGE (3.1.4, caught before the packs were made): ``--write`` had no call for them, so ``--prune`` took the
    rows of the TEMPO starts out of the wheel."""
    from gpuwm.core import arwen_plus_tempo, tempo_fast, tempo_runtime
    directory = tempo_runtime.kernel_dir()
    if part == "radii":
        return tempo_runtime.plain_column_text(tempo_runtime.radii_text(tempo_runtime.composed_source(
            tempo_runtime._KERNEL, directory, {"tempo_common.cuh": tempo_fast.corrected_snow_moments})))
    if part == "quick":
        return arwen_plus_tempo.kernel_source(directory, "mass", quick=True)
    return {"columns": tempo_fast, "fused": arwen_plus_tempo}[part].kernel_source(directory, "mass")


def _shortwave_quick():
    """The legacy shortwave text of a call inside gpuwm.core.rrtmg_fast.quick_call (the hrrr_next suite)."""
    return _core("rrtmg_fast").sw_fast_source(_rounding_check()["composed"]["composed:rrtmg_sw"], quick=True)


COMPOSERS = {
    "module": _kernels("load_module"),
    "unflushed": _kernels("load_module_unflushed"),
    "text": _kernels("module_source"),
    "defines": _kernels("load_module_int_defines"),
    "diffusion": _kernels("_load_diffusion_module"),
    "no_ftz": _no_ftz,
    "joined_acoustic": _joined_acoustic,
    # MYNN on columns with a row pitch: the loader reads this define and writes none
    "pitched": lambda unit, base, levels: _kernels("load_module_int_defines")(unit, [*base, ["MYNN_PITCHED", 1], *levels]),
    "joined_uv": _joined_uv,
    "joined_uv_pairs": _joined_uv_pairs,
    "mean_uv": _mean_uv,
    "thompson_aerosol_f32": _thompson_aerosol_f32,
    "ruc": lambda nzs, soilprop, snow: _core("ruc_tier").ruc_kernel_source(nzs, soilprop, snow),
    "ruc_fused": lambda nzs, soilprop, snow: _core("ruc_tier").ruc_fused_source(nzs, soilprop=soilprop, snow=snow),
    "noahmp": lambda unit, preamble: _core("noahmp_kernel_sources").translation_unit_source(unit, preamble=preamble),
    "call": _factory,
    "keywords": lambda module, function, arguments, keywords: _factory(module, function, *arguments, **keywords),
    "scalar_pack": _scalar_pack,
    "strip": _strip_unit,
    "composed": lambda key: _rounding_check()["composed"][key],
    "adjoint": _adjoint,
    "tempo": _tempo,
    "shortwave_quick": _shortwave_quick,
    "literal": _literal,
    "literal_kernel": _literal_kernel,
    "spec": _spec,
    "fast": lambda unit, defines: _core("physics_fast").unit_source(unit, _pairs(defines)),
    # a source a module holds as text, and a unit's file as it stands (the ensemble's product kernels read both)
    # (``~``: a module of another package of this tree)
    "constant": lambda module, name: getattr(importlib.import_module(
        module[1:] if module.startswith("~") else "gpuwm." + module), name),
    "file": lambda unit: (_core("kernels")._KDIR / f"{unit}.cu").read_text(encoding="utf-8"),
}


_COMPOSED: dict = {}


def compose(call):
    """:func:`_compose` once per call: a module's own kernel cache answers a second time without building it."""
    key = json.dumps(call)
    if key not in _COMPOSED:
        _COMPOSED[key] = _compose(call)
    return _COMPOSED[key]


def _compose(call):
    """The source text ``call`` hands NVRTC; for a CuPy kernel object, its name and our code (:class:`KernelText`)."""
    return _as_compiled(*_written(call))


def _as_compiled(source, options=()):
    """``source`` as this mode's process compiles it: its binary32 form where that is on (:mod:`gpuwm.fp32`), which every
    compile route of the engine takes last, after the loader has composed the unit.  ``options`` None: a CuPy kernel's
    code of ours, which is not a whole text."""
    from gpuwm.fp32 import source_for
    return source if options is None else source_for(source, options)


def _written(call) -> tuple:
    """``(source, options)`` as the loader or assembler of ``call`` composes it."""
    composer, *arguments = call
    try:
        result = COMPOSERS[composer](*arguments)
    except _Request as request:
        return request.source, request.options
    if isinstance(result, tuple):
        result = result[0]
    if isinstance(result, KernelText):
        return result.text, None
    if not isinstance(result, str):
        raise TypeError(f"{composer} gave {type(result).__name__}, not a source")
    return result, ()


def evaluate(calls) -> list:
    """``sha256`` of each composed source (or a reason it does not compose), in this process's mode."""
    _record_compiler_requests()
    _load_everything()
    out = []
    for call in calls:
        try:
            out.append(digest(compose(call)))
        except Exception as error:  # noqa: BLE001 - a call the tree no longer answers proves nothing
            out.append(f"{type(error).__name__}: {str(error)[:160]}")
    return out


def _load_everything():
    """A loader's cached twin must not answer from an earlier call: run each loader's plain function."""
    kernels = _core("kernels")
    for name in ("load_module", "load_module_unflushed", "load_module_int_defines", "_load_diffusion_module"):
        function = getattr(kernels, name)
        while hasattr(function, "__wrapped__"):
            function = function.__wrapped__
        setattr(kernels, name, function)


def in_mode(mode, action, payload):
    """Run ``--evaluate`` or ``--search`` in a process of its own with ``mode``'s settings and no card."""
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("GPUWM_") or key in ("GPUWM_OFFLINE",)}
    environment.update(MODES[mode], CUDA_VISIBLE_DEVICES="", GPUWM_AOT="off", PYTHONDONTWRITEBYTECODE="1",
                       PYTHONPATH=os.pathsep.join(str(path) for path in (
                           ROOT, ROOT / "gpuwm-kernels", ROOT / "gpuwm-kernels-startup")))
    done = subprocess.run([sys.executable, str(Path(__file__).resolve()), action], input=json.dumps(payload),
                          capture_output=True, text=True, env=environment, cwd=ROOT)
    if done.returncode:
        raise RuntimeError(f"{action} in mode {mode} failed:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.splitlines()[-1])


# --------------------------------------------------------------------------------------------------------------------
# The shipped rows and their proofs.

def shipped_packs() -> list[Path]:
    """Every pack file in the two kernels companions."""
    folders = (ROOT / "gpuwm-kernels" / "gpuwm_kernels" / "data",
               ROOT / "gpuwm-kernels-startup" / "gpuwm_kernels_startup" / "data")
    return sorted(path for folder in folders for path in
                  (*folder.glob("kernel-pack-*.json"), *folder.glob("kernel-packs/*.json.xz")))


def read_rows(path):
    from gpuwm.kernel_pack import compiler_of, read
    identity = compiler_of(path)
    return identity, read(path, identity)


def kernel_names(image: bytes) -> set[str]:
    """Entry names in a cubin: its ``.text.<name>`` sections."""
    return {name.decode("ascii", "replace") for name in re.findall(rb"\.text\.([A-Za-z_]\w*)", image)}


def image_holders(packs) -> dict:
    """``{image digest: a row that holds it}`` over ``{path: rows}``: a row may name its image by digest alone
    (gpuwm.kernel_pack.SHARED_IMAGE), the bytes being those of another shipped pack's row."""
    from gpuwm.kernel_pack import holds_image
    return {row["cubin_sha256"]: row for rows in packs.values() for row in rows if holds_image(row)}


def unheld_rows(packs, whole=()) -> dict:
    """``{path: [rows naming an image that no pack loaded beside them holds]}``: each of those compiles.  The packs of one
    compiler are loaded together, but a run loads the wheel's first-run pack or the release's whole one (``whole``), so
    only a first-run pack's own rows read its images."""
    from gpuwm.kernel_pack import binding_digest, holds_image
    own = {path: {row["cubin_sha256"] for row in rows if holds_image(row)} for path, rows in packs.items()}
    compiler = {path: binding_digest(read_rows(path)[0]) for path in packs}
    beside: dict = {}
    for path, images in own.items():
        if path not in whole and not path.name.startswith("firstrun-"):
            beside.setdefault(compiler[path], set()).update(images)
    return {path: [row for row in rows if row["cubin_sha256"] not in own[path]
                   and row["cubin_sha256"] not in beside.get(compiler[path], ())] for path, rows in packs.items()}


def cupy_own(rows, holders) -> set[str]:
    """The source digests whose image holds only CuPy's own kernels.  One image of each source is read."""
    from gpuwm.kernel_pack import image
    found, seen = set(), set()
    for row in rows:
        source, holder = row["source_sha256"], holders.get(row.get("cubin_sha256"))
        if source in seen or holder is None:
            continue
        seen.add(source)
        names = kernel_names(image(holder))
        if names and all(name.startswith("cupy_") for name in names):
            found.add(source)
    return found


def proven(ledger) -> tuple[set[str], list[str]]:
    """The source digests whose call still composes them, and a line for each that does not."""
    from concurrent.futures import ThreadPoolExecutor
    by_mode = {}
    for source, proof in ledger["sources"].items():
        by_mode.setdefault(proof["mode"], []).append((source, proof))
    with ThreadPoolExecutor(len(by_mode) or 1) as pool:
        answers = dict(zip(by_mode, pool.map(
            lambda mode: in_mode(mode, "--evaluate", [proof["call"] for _, proof in by_mode[mode]]), by_mode)))
    good, changed = set(), []
    for mode, entries in by_mode.items():
        for (source, proof), answer in zip(entries, answers[mode]):
            if answer == proof.get("kernel", source):
                good.add(source)
            else:
                changed.append(f"{source[:12]} {mode} {json.dumps(proof['call'])} now composes {answer[:80]}")
    return good, changed


def stale_rows(ledger=None):
    """``{pack: [rows whose source nothing in this tree composes]}`` and the ledger's own changed entries."""
    ledger = ledger or json.loads(LEDGER.read_text(encoding="utf-8"))
    good, changed = proven(ledger)
    held = {path: read_rows(path)[1] for path in shipped_packs()}
    unproven = {path: [row for row in rows if row["source_sha256"] not in good] for path, rows in held.items()}
    own = cupy_own([row for rows in unproven.values() for row in rows], image_holders(held))
    return {path: [row for row in rows if row["source_sha256"] not in own] for path, rows in unproven.items()}, changed


def unserved_doors(recordings=()) -> list[str]:
    """A line for each request of a default door that no shipped pack of its compiler answers on every architecture that
    makes it (``architectures`` of the request, or every shipped one).  Of its ``page_architectures`` the release's
    first-run file holds the images, and the pin of that compiler must say so (``unit_families``, ``firstrun``).

    The requests are those of ``tools/firstrun_doors.json``, and of ``recordings`` for the compiler they name."""
    from gpuwm import kernel_aot as aot
    from gpuwm.kernel_images import load_pins
    from gpuwm.kernel_pack import binding_digest, compiler_of
    from tools.build_firstrun_pack import DOOR_MANIFEST, door_requests, request_key
    held, asked = {}, {}
    for path in shipped_packs():
        identity, rows = read_rows(path)
        held.setdefault(binding_digest(identity), set()).update((request_key(row), row["arch"]) for row in rows)
    for compiler, doors in json.loads(DOOR_MANIFEST.read_text(encoding="utf-8"))["compilers"].items():
        asked[compiler] = {request_key(request): request for request in doors["requests"]}
    for path in recordings:
        identity = compiler_of(path)
        asked.setdefault(binding_digest(identity), {}).update(
            (request_key(request), request) for request in door_requests([path], identity))
    lines, pins = [], load_pins()["bundles"]
    for compiler, requests in sorted(asked.items()):
        paged = ((pins.get(compiler) or {}).get("unit_families") or {}).get("firstrun", ())
        for arch in sorted({arch for request in requests.values() for arch in request.get("page_architectures", ())} - set(paged)):
            lines.append(f"{compiler[:16]}: default starts on {arch} find their images in the first-run file, and its pin "
                         "does not name that card architecture (tools/build_kernel_image_bundles.py)")
        for key, request in sorted(requests.items()):
            missing = [arch for arch in request.get("architectures", aot.ARCHITECTURES)
                       if (key, arch) not in held.get(compiler, ())]
            if missing:
                name = request.get("unit") or (request.get("compile_request") or {}).get("filename") or ""
                lines.append(f"{compiler[:16]} {request['module_key']} {name}: a default start asks for it and no row "
                             f"answers on {', '.join(missing)}")
    return lines


def save_ledger(sources):
    document = {"schema": SCHEMA, "sources": dict(sorted(sources.items()))}
    LEDGER.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def describe(stale) -> list[str]:
    import collections
    lines = []
    for path, rows in stale.items():
        counts = collections.Counter((row["source_sha256"][:12], (row.get("compile_request") or {}).get("filename", ""))
                                     for row in rows)
        lines += [f"{path.name}: {count} rows of source {source} {name}".rstrip()
                  for (source, name), count in sorted(counts.items())]
    return lines


def prune(stale, whole=()) -> dict:
    """Rewrite the packs of ``{path: stale rows}`` without those rows, each in the form it had; ``{path: rows dropped}``.

    The packs of ``whole`` (a release's whole first-run packs) lose the same sources; the ledger does not cover their
    others.  Where only a dropped row held the image of a row that stays, the row that stays takes the bytes over (the
    13.4.92 first-run pack's YSU rows read theirs from compiler-pack rows of an older ``ysu.cu`` with the same image)."""
    from concurrent.futures import ThreadPoolExecutor
    from gpuwm.kernel_pack import _IMAGE_FIELDS, GROUPED_SCHEMA, SHARED_IMAGE, _load, alone, write
    from tools.build_firstrun_pack import DOOR_MANIFEST, request_key
    held = {path: read_rows(path)[1] for path in [*stale, *whole]}
    holders = image_holders(held)
    dropped = {path: {row["source_sha256"] for row in rows} for path, rows in stale.items()}
    dropped.update(dict.fromkeys(whole, set().union(*dropped.values())))
    kept = {path: [row for row in rows if row["source_sha256"] not in dropped[path]] for path, rows in held.items()}
    doors = {request_key(request) for compiler in json.loads(DOOR_MANIFEST.read_text(encoding="utf-8"))["compilers"].values()
             for request in compiler["requests"]}
    changed = {}
    for path, unheld in unheld_rows(kept, whole).items():
        missing = {row["cubin_sha256"] for row in unheld}
        if missing - set(holders):
            raise SystemExit(f"{path}: {len(missing - set(holders))} images its rows name are in none of these packs; "
                             "build those rows again (tools/build_firstrun_pack.py)")
        wanted = {name: alone(holders[name]) for name in missing}
        rows = [{**{key: value for key, value in row.items() if key != SHARED_IMAGE},
                 **{key: value for key, value in wanted[row["cubin_sha256"]].items() if key in _IMAGE_FIELDS}}
                if row["cubin_sha256"] in wanted else row for row in kept[path]]
        if wanted or len(rows) != len(held[path]):
            changed[path] = rows
    with ThreadPoolExecutor(4) as pool:     # compressing releases the interpreter lock
        list(pool.map(lambda path: write(path, read_rows(path)[0], changed[path],
                                         grouped=_load(path).get("schema") == GROUPED_SCHEMA,
                                         first=lambda row: request_key(row) in doors), changed))
    return {path: len(held[path]) - len(rows) for path, rows in changed.items()}


# --------------------------------------------------------------------------------------------------------------------
# Finding the calls.

#: (nz, ny, nx) of the domains the packs' images were specialised to: recorded first runs, examples and start columns.
GRIDS = ((49, 380, 518), (49, 150, 150), (49, 16, 16), (49, 48, 60), (49, 64, 64), (49, 316, 424),
         (35, 32, 32), (34, 60, 73), (34, 16, 16), (20, 24, 24), (28, 61, 74), (50, 151, 151), (50, 150, 150), (39, 48, 48),
         (49, 256, 320), (49, 176, 208),     # a domain split into tiles of 160 x 128, and one tile with its halo
         (49, 369, 450), (49, 630, 699),                     # a 3 km domain of 450 x 369 and a 300 m one of 699 x 630
         (49, 284, 354), (49, 372, 464), (49, 438, 548), (49, 536, 672),     # what gpuwm domain writes at 3 km for 8, 10, 12 and 16 GB
         (49, 348, 434), (49, 234, 370), (49, 630, 700), (49, 168, 180))     # a 12 km, a 3 km, a 300 m and a WRF example's domain

#: The usual storm nests (``gpuwm downscale``: 64 levels, 1000 to 111 m).  A nest's joined stage and its slow step carry nx and ny.
#: THE BREAKAGE (3.1.4, caught before the packs were made): without them ``--write`` finds no call for a nest's rows and
#: ``--prune`` drops them again.
NESTS = tuple((64, count, count) for count in (240, 264, 270, 300, 333, 360, 402, 405, 450))

#: Every key 3.1.4 moved to WRF 4.8.1's form (gpuwm.core.wrf_later.MOVED_IN_3_1_4) -> the calls of the texts a default run of
#: up to 64 levels compiles for it.  THE BREAKAGE (3.1.4, caught before the packs were made): the list held UDM as WRF 4.7.1 has
#: it and none of the others, so the packs of those schemes answered nobody.
LATER_FORMS = {
    "ntu_version": (["call", "core.ntu", "module_source", 64],),
    "udm_version": (["call", "core.udm", "_module_later", 64, "wrf_481"],),
    "wdm7_version": (["call", "core.wdm6", "_wdm7_later",
                      [["WDM6_KMAX", 64], ["WDM_HAIL", 1], ["WDM7_POSITIVE_RAIN_TRANSPORT", 1]], "wrf_481"],),
    "shinhong_version": (["call", "core.shinhong", "_shinhong481"],),
    "fogdes_version": (["call", "core.wrf_later", "module", "fogdes_wrf481"],),
    "km5_version": (["call", "core.wrf_later", "module", "km5_wrf481"],),
    "diff_opt1_version": (["call", "core.wrf_later", "module", "diff_opt1_wrf481"],
                          ["call", "core.coordinate_filter", "_kernel", 0, 16, True, "diff_opt1_wrf481"]),
    "mu_relax_version": (["call", "core.wrf_later", "module", "acoustic_wrf481"],
                         ["call", "core.acoustic_columns", "_stage_source", "acoustic_wrf481"]),
}


def candidates():
    """Every call worth trying: the loaders' plain units, their define tiers, shapes and composed forms."""
    kernels, shape = _core("kernels"), _core("kernel_shape")
    from gpuwm.ingest.lateral_bc import relaxation_shapes
    units = {path.stem for path in kernels._KDIR.glob("*.cu")}
    for value in vars(kernels).values():
        if isinstance(value, (set, frozenset, tuple, list, dict)):
            units |= {item for item in value if isinstance(item, str) and item.isidentifier() and item.islower()}
    for unit in sorted(units):
        for composer in ("module", "unflushed", "text"):
            yield [composer, unit]
        if unit in kernels._DIFFUSION_MODULES:
            yield ["diffusion", unit, []]

    def tier(unit, defines):
        defines = [list(item) for item in defines]
        yield ["defines", unit, defines]
        if unit in kernels._DIFFUSION_MODULES:
            yield ["diffusion", unit, defines]

    one = lambda *names: tuple((name, 1) for name in names)
    advection = [(), *(((("GPUWM_HORDER", order),)) for order in (2, 3, 4, 6)), one("GPUWM_WENO_MOM"), one("GPUWM_WENO_SCALAR"),
                 one("GPUWM_NO_HADV"),
                 one("GPUWM_NO_HADV", "GPUWM_THETA_OFFSET"), one("GPUWM_ADVECTION_RECIPROCAL"),
                 tuple(_core("advection").TIME_REVERSED_TIER)]
    mynn = [()]
    for name in ("MYNN_GSD41", "MYNN_FAST_MATH", "ARWEN_PLUS_MYNN", "MYNN_BOULAC_DOWN_SIGN", "MYNN_COLUMN_MASS", "MYNN_FILL_HEAT_ONCE"):
        mynn += [held + one(name) for held in mynn]
    bases = {"advection": [a + b for a in advection for b in (advection if a else [()]) if a != b or not a],
             "acoustic": [(), (("WPHI_MAX_LEV", 256),), (("WPHI_MAX_LEV", 512),)],
             "diff_opt1": [(), one("GPUWM_SMAG_INDEX32")], "mynn_pbl": mynn, "mynn_dmp_sibling": mynn, "mynn_pbl_v61": mynn,
             "mynn_surface": [(), one("MYNN_SFCLAY_GSL_WRF39")]}
    # A domain's columns run whole or in equal pieces with a shorter last one (gpuwm.core.mynn_pbl_scratch).
    chunks = {256} | {ny * nx for _, ny, nx in GRIDS}
    for count in sorted(chunks - {256}):
        for pieces in {*range(2, 41), max(2, -(-count // 16384))}:
            piece = -(-count // pieces)
            chunks |= {piece, count - (pieces - 1) * piece}
    chunks = sorted(count for count in chunks if count > 0)
    for unit, functions in shape.FUNCTIONS.items():
        shapes = set()
        for nz, ny, nx in (*GRIDS, *NESTS) if unit == "acoustic" else GRIDS:
            shapes |= set(relaxation_shapes(nz, ny, nx)) if unit == "lbc_state" else {(nz, ny, nx)}
        if unit == "mynn_surface":
            shapes = {(1, 1, count) for count in chunks}
        elif unit.startswith("mynn_"):
            shapes = {(nz, 1, count) for nz in (49, 34) for count in chunks}
        for base in bases.get(unit, [()]):
            yield from tier(unit, base)
            if unit in ("mynn_pbl", "mynn_pbl_v61"):    # the column count as an argument (kernel_shape.mynn_tier), and its row pitch
                for nz in (None, 49, 34):
                    levels = (("GPUWM_SHAPE_NZ", nz), ("MYNN_RUNTIME_COLUMNS", 1)) if nz else ()
                    yield ["defines", unit, [list(item) for item in base + levels]]
                    yield ["pitched", unit, [list(item) for item in base], [list(item) for item in levels]]
            for item in sorted(shapes):
                yield from tier(unit, base + shape.shape_defines(unit, functions[0], item))
    for unit in ("pd_advection", "smag2d", "diff6", "diff_opt1"):
        for base in (*advection, one("GPUWM_USE_THETA_M"), one("GPUWM_SMAG_INDEX32")):
            yield from tier(unit, base)
    columns = {"udm": "UDM_COLUMN_KMAX", "rcon": "RCON_COLUMN_KMAX", "thompson_column": "THOMPSON_COLUMN_KMAX",
               "wsm3": "WSM3_KMAX", "wsm5": "WSM5_KMAX", "wsm6": "WSM6_KMAX", "wdm5": "WDM5_KMAX", "wdm6": "WDM6_KMAX",
               "lin": "LIN_KMAX", "refl": "REFL_KMAX", "wsm6_refl": "REFL_KMAX", "wdm6_refl": "REFL_KMAX"}
    levels = sorted({64, 128, 256} | {nz + extra for nz, _, _ in GRIDS for extra in (0, 1)})
    for unit, name in columns.items():
        surface = one(name.split("_")[0] + "_PLM_SURFACE")
        yield from tier(unit, surface)
        for count in levels:
            for extra in ((), surface, one("WDM_HAIL"), one("WDM_HAIL", "WDM7_POSITIVE_RAIN_TRANSPORT")):
                yield from tier(unit, ((name, count),) + extra)
    yield from tier("sfclay", one("SFCLAY_DX2D"))
    from gpuwm.ingest.vert import WRF_VERT_INTERP_LEVEL_TIERS
    for count in WRF_VERT_INTERP_LEVEL_TIERS:
        yield from tier("vert_interp", (("WRF_VI_MAX_LEVELS", int(count)), ("WRF_VI_GROUND_FLOOR", 1)))
    yield from tier("noah", (("NOAH_WRF_SCALAR_RCT", 0),))
    for count in sorted({_core("ieva").level_tier(nz) for nz, _, _ in GRIDS}):
        yield from tier("ieva", (("IEVA_KMAX", count),))
        yield from tier("ieva", (("IEVA_KMAX", count), ("IEVA_LIST", 256)))
    # 49 levels under a top of 50 hPa: RRTMGP adds its own above them; the storm nests' 64 and 128 levels do the same.
    for count in sorted({*levels, 62, 63, 65, 77, 141, 153}):
        yield from tier("rrtmgp_rte", (("RRTMGP_MAX_LAYERS", count),))
        for regular, compact in itertools.product((False, True), repeat=2):
            yield ["fast", "rrtmgp_rte", [["RRTMGP_MAX_LAYERS", count], *([["RRTMGP_REGULAR_LW", 1]] if regular else []),
                                          *([["RRTMGP_COMPACT_VMR", 1]] if compact else []), ["RRTMGP_FAST_MATH", 1]]]
    yield ["fast", "rrtmgp_mcica", [["RRTMGP_FAST_MATH", 1]]]
    for deep, surface in itertools.product((*levels, None), (False, True)):
        yield ["fast", "wsm6", [*([["WSM6_KMAX", deep]] if deep else []), ["WSM6_FAST_F32", 1], ["WSM6_MIN_BLOCKS", 5],
                                *([["WSM6_PLM_SURFACE", 1]] if surface else [])]]
    yield from tier("nssl2_nucond", one("NSSL2_GRAUPEL_INTERCEPT"))
    for trigger, closed in itertools.product((1, 2, 3), (False, True)):
        yield ["call", "core.kf", "_kf_module", 0, trigger, None, closed]
    for unit in ("mskf", "mskf_aerosol_replay"):
        for defines in ([], [["GPUWM_MSKF_NO_AEROSOL", 1]], [["KF_CLOSED_HEAT", 1]],
                        [["GPUWM_MSKF_NO_AEROSOL", 1], ["KF_CLOSED_HEAT", 1]]):
            yield ["no_ftz", unit, defines]
    for flags in itertools.product((True, False), repeat=3):
        yield ["joined_acoustic", *flags]
        yield ["joined_uv", *flags]
        yield ["joined_uv_pairs", *flags]
        for first, paired in itertools.product((True, False), repeat=2):
            yield ["mean_uv", first, paired, *flags]
        for grid in GRIDS if flags[0] else ():
            yield ["joined_acoustic", *flags, *grid]
    for path in sorted(kernels._KDIR.glob("thompson_aerosol_*.cu")):
        yield ["thompson_aerosol_f32", path.stem]
        yield from tier(path.stem, one("THOMPSON_AA_WRF39"))
        yield from tier(path.stem, one("THOMPSON_AA_WRF39", "THOMPSON_AA_GRAPH_STEP"))
    units = _rounding_check()
    for key in units["composed"]:
        yield ["composed", key]
    for site in units["sites"]:
        for entry in re.findall(r"__global__\s+void\s+(\w+)", site.get("source") or "")[:1]:
            yield ["literal", site["file"], entry]
    for nzs, soilprop, snow in itertools.product((9, 6), ("wrf_45", "wrf_461"), ("wrf_45", "wrf_461")):
        yield ["ruc", nzs, soilprop, snow]
        yield ["ruc_fused", nzs, soilprop, snow]
    for unit, preamble in itertools.product(sorted(_core("noahmp_kernel_sources").NOAHMP_TRANSLATION_UNITS), (True, False)):
        yield ["noahmp", unit, preamble]
    for calls in LATER_FORMS.values():
        yield from calls
    for count in (64, 128, 256):
        yield ["call", "core.udm", "module_source", count]
        for version in ("wrf_481", "wrf_480"):
            yield ["call", "core.udm", "_module_later", count, version]
        yield ["call", "core.wdm6", "_wdm7_later", [["WDM6_KMAX", count], ["WDM_HAIL", 1], ["WDM7_POSITIVE_RAIN_TRANSPORT", 1]],
               "wrf_481"]
    for unit, entries in kernels.ENTRY_UNITS.items():       # built entry by entry where no image holds the whole unit
        for entry in entries:
            yield ["call", "core.kernels", "entry_source", unit, entry]
    yield ["call", "core.shinhong", "_shinhong481"]
    yield ["call", "core.shinhong_storm", "kernel", "wrf_481"]
    for version in ("wrf_481", "wrf_480"):
        yield ["call", "core.shinhong_storm", "one_pass_kernel", version]
    yield ["call", "ingest.lateral_bc", "_held_mass_heat_kernel"]
    for unit in _core("wrf_later").UNITS:       # the units as a later WRF release has them
        yield ["call", "core.wrf_later", "module", unit]
    for grid in (*GRIDS, *NESTS):
        yield ["call", "core.wrf_later", "module", "acoustic_wrf481",
               [list(item) for item in shape.shape_defines("acoustic", shape.FUNCTIONS["acoustic"][0], grid)]]
    for unit in ("UNIT", "F32_UNIT"):
        yield ["call", "core.thompson_fast_pow", "unit_source", getattr(_core("thompson_fast_pow"), unit)]
        yield ["call", "core.thompson_fast_pow", "_module", getattr(_core("thompson_fast_pow"), unit)]
    yield ["call", "core.gfl_873b414", "cuda_source", True]
    yield ["call", "table_kernels", "source"]
    for module, function in (("core.gfl_873b414", "cuda_source"), ("core.p3_device", "p3_module"),
                             ("core.p3_device", "p3_source"), ("core.p3_device", "p3_reflectivity_source"),
                             ("core.rrtmg_lw", "_gpu_source"), ("core.rrtmg_lw", "_gpu_module"),
                             ("core.cumulus_clock", "_advance_kernel"), ("core.cumulus_clock", "_clear_kernel"),
                             ("core.ishmael", "module"), ("core.arwen_plus_rk3_slow", "_module"),
                             ("core.arwen_plus_mixing", "_diff6_module"),
                             ("core.arwen_plus_acoustic", "acoustic_source"), ("ensemble.severe", "source"),
                             ("ensemble.gust", "source")):
        yield ["call", module, function]
    yield ["call", "core.arwen_plus_acoustic", "acoustic_source", "acoustic_wrf481"]
    # The large-eddy nests: closure, wind, the march by its fields a group, the wide sixth-order filter.
    # THE BREAKAGE (3.1.4, caught before the wheels): with no call here, ``--prune`` took their rows out.
    from gpuwm.core.les_mixing import _MARCH_VARIANTS
    for theta in (0, 1):
        yield ["call", "core.les_head", "_module", 32, 8, theta]
    yield ["call", "core.les_wind", "_module", 32, 8]
    for variant in sorted(_MARCH_VARIANTS):
        yield ["call", "core.les_mixing", "_march_module", *variant]
    for taper, edge in itertools.product((False, True), repeat=2):
        yield ["call", "core.les_diff6", "_wide_module", 0, taper, edge]
    for flag in (False, True):
        yield ["call", "core.arwen_plus_mixing", "_smag_module", flag]
    yield ["call", "core.arwen_plus_advection", "_kernels", 0]
    for flag in (False, True):
        yield ["call", "core.arwen_plus_advection", "_mapped_momentum", 0, flag]
        yield ["call", "core.arwen_plus_advection", "_mapped_momentum", 0, flag, 5]
        for grid in (*GRIDS, *NESTS):
            for phi in ((), (True,), (True, True)):
                yield ["call", "core.arwen_plus_rk3_slow", "_moist_unit", 0, list(grid), flag, *phi]
    yield ["call", "core.dycore", "_diff6_interior", 0]
    for count in range(1, 17):
        for save in ([], [True]):
            yield ["call", "core.coordinate_filter", "_kernel", 0, count, *save]
            yield ["call", "core.coordinate_filter", "_kernel", 0, count, bool(save), "diff_opt1_wrf481"]
    for stagger, theta in itertools.product(range(4), (False, True)):
        yield ["call", "core.coordinate_filter", "_dry_kernel", 0, stagger, theta]
        yield ["call", "core.coordinate_filter", "_dry_kernel", 0, stagger, theta, "diff_opt1_wrf481"]
    for module, function in (("core.rk_increments", "_kernel"), ("core.rk_increments", "_thermal_module"),
                             ("core.arwen_plus_rk3_slow", "mapped_deformation"),
                             ("core.arwen_plus_rk3_slow", "bounded_coordinate_kernel"),
                             ("core.arwen_plus_rk3_slow", "ordered_stage_init"), ("ingest.lateral_bc", "_finalize_kernels")):
        yield ["call", module, function, 0]
    yield ["call", "core.arwen_plus_rk3_slow", "bounded_coordinate_kernel", 0, "diff_opt1_wrf481"]
    yield ["call", "core.mynn_pbl_runtime", "_stage_kernels"]
    yield ["call", "core.mynn_scalar_mix_gpu", "_batch_source"]
    yield ["call", "ocean.seaice", "_module"]
    for flag in (False, True):
        yield ["call", "core.tiedtke_budget", "get_kernel", flag]
        for grid in (*GRIDS, *NESTS):
            yield ["call", "core.rk_increments", "_mapped_kernel", 0, list(grid), flag]
    for flags in itertools.product((False, True), repeat=2):
        yield ["call", "core.myjpbl", "_column_kernel", "myjpbl", "myjpbl_column", *flags, 49]
    for module, name in (("core.tendency_coupling", "_COMPOSED_SOURCE"), ("core.rk_stage_fused", "_AUX_STAGE_C_CUDA"),
                         ("ingest.lateral_bc", "_INTERIOR_ZERO")):
        yield ["constant", module, name]
    yield ["call", "core.hail_fast", "psd_kernel"]
    for grid, wide, first in itertools.product((*GRIDS, *NESTS), (True, False), (True, False)):
        yield ["call", "core.rk_stage_fused", "source", list(grid), wide, first]
    yield ["strip"]
    for count, weno, order, ordered in itertools.product((1, 2, 3, 4), (False, True), (0, 3, 5), (False, True)):
        yield ["scalar_pack", count, weno, order, ordered]
        if ordered and order == 3:
            yield ["scalar_pack", count, weno, order, ordered, True]
    # the activity stages, the vapour-certified sweep, the joined first stage and the stage that forms the ring's rate
    for name, count, occupied, window, ring in itertools.product(
            ("scalar_pack_stage", "scalar_pack_middle", "scalar_pack_banded_first", "scalar_pack_banded_middle",
             "scalar_pack_banded_noted", "scalar_pack_rolling_sweep"), range(1, 7), (False, True), (False, True), (False, True)):
        yield ["keywords", "core.scalar_pack", "_kernel", [name, count, False, 3, True, occupied],
               {**({"window": True} if window else {}), **({"ring_rate": True} if ring else {})}]
    for count in range(1, 7):
        yield ["keywords", "core.scalar_pack", "_kernel", ["scalar_pack_joined_stage", count, False, 5, False, True], {}]
    yield ["call", "core.acoustic_columns", "_coefficient_source"]
    for unit in ([], ["acoustic_wrf481"]):
        for name in ("_compact_source", "_stage_source", "_retained_columns"):
            yield ["call", "core.acoustic_columns", name, *unit]
        for retained in (False, True):
            yield ["call", "core.acoustic_columns", "_streamed_step", retained, *unit]
    yield ["call", "core.mixing_ordered", "source"]
    yield ["module", "real_rh_balance"]     # a native start's moisture and pressure columns, composed of two files
    for name in ("_initial_rimed_size_kernel", "_initial_fixed_size_kernel"):
        yield ["call", "core.nssl2_diagnostics", name]
    for unit, width in itertools.product(("nssl2_fused_gs", "nssl2_driver_support", "nssl2_scatter_radii", "nssl2_diagnostics",
                                          "nssl2_registry_fall", "nssl2_prepare_ice", "nssl2_nucond_scatter"), (1, 4, 8)):
        yield ["call", "core.nssl2_fast", "_source", unit, width]
    for (unit, function), height, windowed in itertools.product(
            (("nssl2_registry_fall", "nssl2_sediment_all_parallel_64"), ("nssl2_driver_support", "nssl2_sediment_all_parallel_64"),
             ("nssl2_gs_supersaturation", "nssl2_fused_gs"), ("nssl2_storm", "nssl2_nucond_storm"),
             ("nssl2_nucond_scatter", "nssl2_nucond_default"), ("nssl2_prepare_ice", "nssl2_prepare_theta")),
            (52, 64, 80, 96, 112, 128), (False, True)):
        if height != 64 and not function.startswith("nssl2_sediment"):
            continue
        for unit in (unit, unit + "_diagnostic_ccn"):       # the droplet number predicted, or a diagnostic of the run
            yield ["keywords", "core.nssl2_fast", "kernel", [unit, function, height], {"windowed": True} if windowed else {}]
    yield from tier("nssl2_prepare", one("NSSL2_INLINE_EXNER"))
    for unit in ("thompson", "thompson_f32"):
        yield from tier(unit, one("GPUWM_USE_THETA_M"))
    yield ["constant", "~tilestream.gather", "_COPY_WORDS"]
    yield ["call", "core.arwen_plus_acoustic", "get_sumflux_kernel", "copy_sumflux_vec4"]
    yield ["call", "core.arwen_plus_acoustic", "get_hail_f32_kernel", "nwp_hail"]
    yield ["call", "core.hail_fast", "_kernel", "hailcast_active"]
    for count, binary32 in itertools.product(_core("rrtmg_lw").LEGACY_LONGWAVE_LAYER_TIERS, (False, True)):
        for function in ("_gpu_module", "_gpu_module_fast"):
            yield ["call", "core.rrtmg_lw", function, count, *([True] if binary32 else [])]
    yield ["call", "core.noahmp_slab_libm", "_module"]
    for held in ([], ["pbl_top", "cloud_top_mixing"], ["pbl_top", "cloud_top_mixing", "limiters"]):
        for precision, name in itertools.product(("f32", "f64"), _adjoint_units(35, held)):
            yield ["adjoint", precision, 35, held, name]
    for path in sorted((ROOT / "gpuwm" / "ensemble").glob("*.py")):
        for name in sorted(set(re.findall(r"RawModule\(code=([A-Z_]+)\b", path.read_text(encoding="utf-8")))):
            yield ["constant", f"ensemble.{path.stem}", name]
    yield ["constant", "ensemble.surface_recipe", "_SOURCE"]
    for unit in ("ice_accretion", "precip_type", "history_deflate"):
        yield ["file", unit]
    for part in ("columns", "radii", "fused"):
        yield ["tempo", part]
    # The joined dry stage and the joined lateral edges, which every default start asks for.
    # THE BREAKAGE (3.1.4, caught before the packs were made): with no call here, ``--prune`` took their rows out.
    yield ["call", "core.rk_stage_fused_dry", "seed_source"]
    for scalars, momentum, waters in itertools.product((3, 5), (3, 5), range(1, 9)):
        yield ["call", "core.rk_stage_fused_dry", "march_source", scalars, momentum, waters]
    yield ["call", "ingest.lateral_outflow", "_joined_columns"]
    yield ["call", "core.diagnostics", "_preparation_module"]
    for kind in ("ad", "tl"):
        yield ["call", "ad.regional.families.lbc_outflow.handlers", "_module", kind]
    strict = importlib.import_module("gpuwm.numerics").is_strict()
    for module, function, arguments in (("hydro.troute_mc", "_module", (0, strict)),
                                        ("hydro.routed_init", "replay_source", (strict,)),
                                        ("hydro.reservoirs", "compile_unit", (strict,)),
                                        ("hydro.runoff", "compile_unit", (strict,)),
                                        ("hydro.noahowp.coupling", "compile_unit", (strict,))):
        yield ["call", module, function, *arguments]
    predicates = _core("mynn_pbl_gpu")._VALIDATION_PREDICATES
    for predicate, count in itertools.product(predicates, range(1, 65)):
        yield ["call", "core.mynn_pbl_gpu", "_validation_batch_kernel", predicate, count]
        if predicate == next(iter(predicates)):
            yield ["call", "core.ruc_gpu", "_validation_scan_kernel", count]


_ASKED: dict = {}


def _asked(call, texts) -> bool:
    """Whether some recorded text carries every define of ``call``: a tier no recording asked for is not composed (the
    MYNN tiers times the column counts are some 40,000 texts, each a fifth of a second in binary32)."""
    defines = [item for argument in call[1:] if isinstance(argument, (list, tuple)) for item in argument
               if isinstance(item, (list, tuple)) and len(item) == 2]
    holders = None
    for name, value in defines:
        line = f"#define {name} {value}\n"
        if line not in _ASKED:
            _ASKED[line] = {index for index, text in enumerate(texts) if line in text}
        holders = _ASKED[line] if holders is None else holders & _ASKED[line]
    return holders is None or bool(holders)


def search(targets) -> dict:
    """``{source digest: call}`` for the ``targets`` this process's mode composes, and what each elementwise kernel is."""
    _record_compiler_requests()
    _load_everything()
    found, wanted, tried = {}, set(targets["sources"]), set()
    whole, own = bool(targets.get("whole")), targets.get("own", ())
    for place, call in enumerate(itertools.chain(own, targets.get("known", ()), candidates())):
        if not wanted - set(found):
            break
        # The calls the ledger holds for this mode are tried whatever was recorded. Breakage: MSKF without aerosol stands
        # in a pack of its own that no recording asks for, so ``--write`` left its proof out, and the next ``--prune``
        # would have dropped its rows from the wheel.
        if place >= len(own) and not whole and not _asked(call, targets["texts"].values()):
            continue
        try:
            written, options = _written(call)
            given = digest(written)
            if given in tried:      # several loaders hand over one text
                continue
            tried.add(given)
            source = digest(_as_compiled(written, options))
        except Exception:  # noqa: BLE001 - not a variant this unit has
            continue
        if source in wanted:
            found.setdefault(source, {"call": call})
    kernels = list(elementwise_kernels())
    for source, text in targets["texts"].items():
        for call, kernel in kernels if source not in found else ():
            if kernel.made(text):
                found[source] = {"call": call, "kernel": digest(kernel.text)}
                break
    return found


def elementwise_kernels():
    """``(call, KernelText)`` of the elementwise and reduction kernels a forecast builds."""
    choices = lambda count: [list(flags) for flags in itertools.product((False, True), repeat=count)]
    factories = {("core.dycore", "_omega_column_kernel"): choices(1), ("core.dycore", "_couple_momentum_kernel"): choices(2),
                 ("core.dycore", "_couple_momentum_faces_kernel"): list(itertools.product((False, True), "xy", (False, True))),
                 ("core.physics", "_phy_prep_heights_kernel"): choices(1),
                 ("core.physics", "_phy_prep_destagger_uv_kernel"): [[]],
                 ("core.moist", "_update_scalar_kernel"): choices(4), ("core.moist", "_pd_fold_kernel"): [[1], [2], [3]],
                 ("core.microphysics", "_mp_zero_out_kernel"): [["floor_zero"], ["floor_zero_wrf"], ["zero_below"]],
                 ("core.physics", "_phy_prep_mass_kernel"): [[["qv", "qc", "qr", "qi", "qs", "qg", "qh"][:count]] for count in (1, 3, 5, 6, 7)],
                 ("core.physics", "_phy_prep_column_kernel"): [[]],
                 ("core.physics", "_moist_prep_kernel"): [[list(names), base] for names in (
                     ("qv",), ("qv", "qc", "qr"), ("qv", "qc", "qr", "qi", "qs"), ("qv", "qc", "qr", "qi", "qs", "qg"),
                     ("qv", "qc", "qr", "qi", "qs", "qg", "qh")) for base in (False, True)], ("core.mynn_pbl_gpu", "_nonpositive"): [[]],
                 ("core.mynn_pbl_gpu", "_nonfinite"): [[]], ("core.mynn_pbl_gpu", "_nonzero"): [[]],
                 ("core.refl", "_morrison_dry_binary32"): [[*[None] * 10, [0, 0, 0], [0, 0, 0]]],
                 ("ingest.real", "_invalid_amount"): [[]], ("ingest.real", "_receipt_counts"): [[]]}
    for (module, function), arguments in factories.items():
        for given in arguments:
            kernel = _factory(module, function, *given)
            if isinstance(kernel, KernelText):
                yield ["call", module, function, *given], kernel
    budget = _core("pbl_budget")
    for name, value in vars(budget).items():
        if isinstance(value, budget._Elementwise):
            yield ["spec", "core.pbl_budget", name], _spec("core.pbl_budget", name)
    for site in _rounding_check()["sites"]:
        if site.get("elementwise"):
            name = site["elementwise"]["name"]
            yield ["literal_kernel", site["file"], name], _literal_kernel(site["file"], name)


def recorded_texts(recordings, wanted) -> dict:
    from gpuwm.kernel_pack import compiler_of, read
    texts = {}
    for path in recordings:
        if Path(path).name.endswith("texts.json"):  # {digest: text}, already extracted
            document = json.loads(Path(path).read_text(encoding="utf-8"))
            texts.update({key: value for key, value in document.items() if key in wanted})
            continue
        for entry in read(path, compiler_of(path)):
            source = digest(entry["source"])
            if source in wanted:
                texts.setdefault(source, entry["source"])
    return texts


def write_ledger(recordings, whole=False):
    from concurrent.futures import ThreadPoolExecutor
    held, sources = {path: read_rows(path)[1] for path in shipped_packs()}, {}
    for path, rows in held.items():
        for row in rows:
            sources.setdefault(row["source_sha256"], path.name)
    own = cupy_own([row for rows in held.values() for row in rows], image_holders(held))
    # A call that still composes its source stays, so --write needs recordings for new sources alone.
    before = json.loads(LEDGER.read_text(encoding="utf-8"))
    good = proven(before)[0]
    kept = {source: proof for source, proof in before["sources"].items()
            if source in good and source in sources and source not in own}
    wanted = set(sources) - own - set(kept)
    ledger = list(before["sources"].values())
    known = [proof["call"] for proof in ledger]

    def ask(mode):
        return in_mode(mode, "--search", {"sources": sorted(wanted), "texts": texts, "known": known, "whole": whole,
                                          "own": [proof["call"] for proof in ledger if proof["mode"] == mode]})
    texts, proofs = recorded_texts(recordings, wanted), dict(kept)
    with ThreadPoolExecutor(len(MODES)) as pool:
        for mode, found in zip(MODES, pool.map(ask, MODES)):
            for source, proof in found.items():
                proofs.setdefault(source, {"mode": mode, **proof})
    save_ledger(proofs)
    return {"sources": len(sources), "cupy_own": len(own), "proven": len(proofs),
            "without_a_call": sorted(f"{source[:12]} in {sources[source][:24]}" for source in wanted - set(proofs))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("check", "prune", "write", "evaluate", "search"):
        action.add_argument("--" + name, action="store_true", help=argparse.SUPPRESS if name in ("evaluate", "search")
                            else {"check": "report stale rows and default-door requests no row answers; exit 1 if there is one",
                                  "prune": "rewrite the shipped packs, and the ledger, without the stale rows",
                                  "write": "find each shipped source's call and write the ledger"}[name])
    parser.add_argument("--recordings", nargs="*", default=[], help="GPUWM_AOT_RECORD catalogs (with --write and --check)")
    parser.add_argument("--whole", action="store_true",
                        help="--write also tries the define tiers no recording asked for (for a source with no recording)")
    parser.add_argument("--pack", type=Path, nargs="*", default=[],
                        help="the release's whole first-run packs: --prune takes the same sources out of them, and both "
                             "look for rows whose image no pack loaded beside them holds")
    args = parser.parse_args(argv)
    if args.evaluate or args.search:
        answer = (evaluate if args.evaluate else search)(json.load(sys.stdin))
        print("\n" + json.dumps(answer))
        return 0
    sys.path.insert(0, str(ROOT))
    if args.write:
        print(json.dumps(write_ledger(args.recordings, args.whole), indent=1))
        return 0
    stale, changed = stale_rows()
    print("\n".join([*changed, *describe(stale)]) or "every shipped kernel row is composed by this tree")
    if args.prune:
        for path, count in prune(stale, args.pack).items():
            print(f"{path.name}: {count} rows dropped, {path.stat().st_size:,} bytes")
        # A source no pack holds any more needs no call; left in, its changed call would fail the check for good.
        held = {row["source_sha256"] for path in shipped_packs() for row in read_rows(path)[1]}
        sources = json.loads(LEDGER.read_text(encoding="utf-8"))["sources"]
        save_ledger({source: proof for source, proof in sources.items() if source in held})
        unserved = unserved_doors(args.recordings)
        print("\n".join(unserved) or "every request of the default doors still has its rows")
        return 1 if unserved else 0
    unheld = {path: rows for path, rows in unheld_rows(
        {path: read_rows(path)[1] for path in [*stale, *args.pack]}, args.pack).items() if rows}
    for path, rows in unheld.items():
        print(f"{path.name}: {len(rows)} rows name an image that no pack loaded beside them holds")
    unserved = unserved_doors(args.recordings)
    print("\n".join(unserved) or "every request of the default doors has its rows")
    # An image of an older compiler can add a whole number as a double (tools/kernel_image_scan.py).
    from tools import kernel_image_scan
    scanned = kernel_image_scan.scan([*kernel_image_scan.packs(), *args.pack])
    print("\n".join(kernel_image_scan.lines(scanned)))
    return 1 if any(stale.values()) or changed or unheld or unserved or scanned["findings"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
