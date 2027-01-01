#!/usr/bin/env python3
"""Build the ready-made kernels of a named physics suite, as release files of their own beside the whole first-run packs.

A suite (``physics_suite = "hrrr_next"``) asks for kernels no other run asks for.  They are in no wheel and in none of the
whole first-run packs: each compiler a fresh install resolves gets one file, with the images of every card class, and only
a run of the suite fetches it (gpuwm.kernel_images.suite_sources).  Run it last, after tools/build_kernel_image_bundles.py
and tools/build_older_card_packs.py: a file holds what the wheels and the files of those two do not.  It adds the
``suites`` table to the same pin file, and to ``tools/kernel_suite_sources.json`` the call that composes each text.

    python tools/build_suite_packs.py --suite hrrr_next --page DIR --out DIR --recordings REC \\
        --python VENV13/bin/python --python VENV12/bin/python [--python ...] [--workers N] [--base DIR]
    python tools/build_suite_packs.py --check      # builds nothing: every pinned text is one this tree still composes

``--page`` holds the files of the other two tools.  ``--recordings`` holds GPUWM_AOT_RECORD catalogs of runs of the suite,
as ``nvrtc-VERSION/sm_120/CASE-PROCESS.json``.  Each ``--python`` is an environment with one compiler, which compiles the
requests recorded under it, on the CPU.

THE BREAKAGE ``--check`` stops: a pin names texts by their digest, so after an edit of a suite's kernel its runs would ask
for a text no pin names, fetch nothing, compile, and say nothing about it.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PINS = ROOT / "gpuwm-kernels" / "gpuwm_kernels" / "data" / "kernel-packs" / "kernel-image-pins.json"
LEDGER = ROOT / "tools" / "kernel_suite_sources.json"
SCHEMA = "gpuwm-kernel-suite-sources-v1"

#: The cards the wheels serve, those of the whole first-run packs, and the older ones with a file each.
WHEEL_CARDS, WHOLE_CARDS, OLDER_CARDS = ("sm_120", "sm_89"), ("sm_90", "sm_100"), ("sm_86", "sm_80", "sm_75")

#: suite -> its name for people, and the calls (tools/kernel_pack_sources.py COMPOSERS) that compose the texts only it asks for.
SUITES = {"hrrr_next": {"label": "HRRR-Next", "calls": [
    *(["file", unit] for unit in ("winter_pbl", "rad_shade", "land_flux", "wet_hail", "ruc_8c9f1a8", "mynn_v611")),
    ["constant", "core.wet_hail", "_CUDA"],
    ["call", "core.mynnsfc_b66187f", "_build_module", True, "mynnsfc_b66187f"],
    ["call", "core.mynnsfc_b66187f", "_build_module", True, "mynnsfc_v610"],
    ["call", "core.rrtmg_lw", "_gpu_module_fast", 128, True, True],
    ["shortwave_quick"],
    ["tempo", "quick"],
    ["literal_kernel", "gpuwm/core/microphysics.py", "gpuwm_transported_ice_number"],
]}}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def refused(entry, version, card) -> bool:
    """Whether this compiler cannot build a request for this card, where the engine takes another way by itself: a whole-grid
    barrier on a Turing card, and two flush options under NVRTC 12.8."""
    options = [str(option) for option in entry["options"]]
    return (card == "sm_75" and "__reduce_max_sync" in (entry.get("source") or "")) or (
        version.startswith("12.8.") and sum("ftz" in option for option in options) > 1
        and not any("RETAIN_SUBNORMALS_KEY" in option for option in options))


def packs_of(card, key, page, identity):
    """What a run on ``card`` reads without the suite's own file: for a card of the wheels, the wheels alone."""
    from gpuwm.kernel_aot import Pack
    from tools.add_storm_nest_rows import shipped
    if card in WHEEL_CARDS:
        return shipped(identity)
    tail = f"{key[:16]}.json.xz" if card in WHOLE_CARDS else f"{key[:16]}-{card}.json.xz"
    files = [path for path in sorted(page.glob(f"gpuwm-kernel-images-v*-{tail}"))
             if re.fullmatch(r"gpuwm-kernel-images-v[0-9.]+-" + re.escape(tail), path.name)]
    if len(files) != 1:
        raise SystemExit(f"{page}: {len(files)} files end in {tail}, expected one")
    return [Pack(files[0], identity=identity)]


def build_here(args):
    """In one compiler's environment: its file of each suite asked for."""
    from gpuwm import kernel_aot as aot
    from gpuwm.kernel_aot_build import build
    from gpuwm.kernel_images import SOURCE_DIGITS
    from gpuwm.kernel_pack import binding, binding_digest, read, write
    from tools.add_storm_nest_rows import asked, unanswered
    from tools.build_firstrun_pack import request_key
    identity = binding(aot.compiler_identity())
    key, started = binding_digest(identity), time.perf_counter()
    version = str(identity["nvrtc_package"]).split("==")[-1]
    requests = asked(args.recordings, version, "sm_120")
    if not requests:
        raise SystemExit(f"{args.recordings}: no recording under nvrtc-{version}/sm_120")
    earlier = sorted(args.base.glob(f"*-{key[:16]}*.json.xz")) if args.base else []
    if len(earlier) > 1:
        raise SystemExit(f"{args.base}: {len(earlier)} files of {key[:16]}, expected one")
    base = earlier[0] if earlier else None

    def of(card, work):
        """One card's requests that nothing else serves: ``(rows, {digest: text}, how many this compiler cannot build)``."""
        lacking = unanswered(requests, packs_of(card, key, args.page, identity), card)
        wanted = {request: value for request, value in lacking.items() if not refused(value[1], version, card)}
        if not wanted:
            return [], {}, len(lacking)
        catalog, images = Path(work) / f"{card}-asked.json", Path(work) / f"{card}.json"
        write(catalog, identity, [entry for _row, entry, _cases in wanted.values()])
        build(images, [catalog], architectures=(card,), workers=max(1, args.workers // 3), base_pack=base)
        made = [row for row in read(images, identity) if row["arch"] == card and request_key(row) in wanted]
        if {request_key(row) for row in made} != set(wanted):
            raise SystemExit(f"{card}: {len(wanted)} requests and images for {len(made)}")
        return made, {digest(entry["source"]): entry["source"] for _row, entry, _cases in wanted.values()}, len(lacking) - len(wanted)

    rows, texts, left_out, cards = [], {}, {}, (*WHEEL_CARDS, *WHOLE_CARDS, *OLDER_CARDS)
    # one long kernel takes most of a card's time, so the cards go side by side
    with tempfile.TemporaryDirectory(dir=args.out) as work, ThreadPoolExecutor(len(cards)) as pool:
        for card, (made, asked_texts, cannot) in zip(cards, pool.map(lambda card: of(card, work), cards)):
            rows += made
            texts.update(asked_texts)
            left_out[card] = cannot
    release = (ROOT / "gpuwm-kernels" / "gpuwm_kernels" / "VERSION").read_text(encoding="utf-8").strip()
    path = args.out / f"gpuwm-kernel-images-v{release}-{args.suite}-{key[:16]}.json.xz"
    write(path, identity, rows, grouped=True)
    if len(read(path, identity)) != len(rows):
        raise SystemExit(f"{path}: not every row can be read back")
    # a text some other pack or page file holds rows of is no sign of the suite
    public = set()
    for other in (*(ROOT.glob(f"gpuwm-kernels*/gpuwm_kernels*/data/kernel-packs/*-{key[:16]}*.json.xz")),
                  *args.page.glob(f"gpuwm-kernel-images-v*-{key[:16]}*.json.xz")):
        if "-" + args.suite + "-" not in other.name:
            public.update(row["source_sha256"] for row in read(other, identity))
    own = {source: text for source, text in texts.items() if source not in public}
    data = path.read_bytes()
    print(json.dumps({"pin": {
        "suite": args.suite, "label": SUITES[args.suite]["label"], "identity_sha256": key, "filename": path.name,
        "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "entries": len(rows),
        "nvrtc_package": identity.get("nvrtc_package"), "sources": sorted(source[:SOURCE_DIGITS] for source in own)},
        "proofs": proofs(args.suite, own), "left_out": left_out, "seconds": round(time.perf_counter() - started, 1)}))


def proofs(suite, own) -> dict:
    """``{digest: {"call", "mode"} or {"cupy": name}}`` for each text only the suite asks for; a text without one stops the build."""
    from tools import kernel_pack_sources as composed
    calls, found = SUITES[suite]["calls"], {}
    with tempfile.TemporaryDirectory() as work:
        texts = Path(work) / "texts.json"
        texts.write_text(json.dumps(own), encoding="utf-8")
        answers = composed.in_mode("door", "--evaluate", calls)
        made = json.loads(subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--suite", suite, "--wrapped", str(texts)], check=True,
            stdout=subprocess.PIPE, text=True, env={**os.environ, **composed.MODES["door"]}).stdout.strip().splitlines()[-1])
    for call, answer in zip(calls, answers):
        if answer in own:
            found[answer] = {"call": call, "mode": "door"}
    for source, index in made.items():               # one of CuPy's own kernels around our code: the proof is our code's digest
        found[source] = {"call": calls[index], "mode": "door", "kernel": answers[index]}
    for source, text in own.items():
        name = re.search(r"\bvoid\s+(cupy_\w+)\s*\(", text)
        if source not in found and name:
            found[source] = {"cupy": name[1]}        # changes with CuPy, not here
    missing = [source[:12] for source in own if source not in found]
    if missing:
        raise SystemExit(f"{suite}: no call in SUITES composes the texts {', '.join(missing)}")
    return found


def wrapped(suite, texts) -> dict:
    """In a process of its own: ``{digest: call's place}`` of the texts CuPy wrote around a kernel of ours."""
    from tools import kernel_pack_sources as composed
    composed._record_compiler_requests()
    found = {}
    for index, call in enumerate(SUITES[suite]["calls"]):
        if call[0] == "literal_kernel":
            kernel = composed.COMPOSERS[call[0]](*call[1:])
            found.update({source: index for source, text in texts.items() if kernel.made(text)})
    return found


def changed(ledger=None, pins=None) -> list:
    """A line for each pinned text that this tree no longer composes, and for each that has no proof."""
    from gpuwm.kernel_images import SOURCE_DIGITS
    from tools import kernel_pack_sources as composed
    if ledger is None:
        ledger = json.loads(LEDGER.read_text(encoding="utf-8")) if LEDGER.is_file() else {"suites": {}}
    pins = json.loads(PINS.read_text(encoding="utf-8")) if pins is None else pins
    lines = []
    for suite, sources in ledger["suites"].items():
        ours = {source: proof for source, proof in sources.items() if "call" in proof}
        for (source, proof), answer in zip(ours.items(), composed.in_mode("door", "--evaluate", [p["call"] for p in ours.values()])):
            if answer != proof.get("kernel", source):
                lines.append(f"{suite} {source[:12]} {json.dumps(proof['call'])} now composes {answer[:80]}")
    for pin in pins.get("suites", ()):
        known = {source[:SOURCE_DIGITS] for source in ledger["suites"].get(pin["suite"], ())}
        lines += [f"{pin['filename']}: the text {source} has no call" for source in pin["sources"] if source not in known]
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", choices=sorted(SUITES), default="hrrr_next")
    parser.add_argument("--page", type=Path, help="the folder of the whole first-run packs and the older cards' files")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--recordings", type=Path)
    parser.add_argument("--python", action="append", default=[], help="an environment's Python; once for each compiler")
    parser.add_argument("--base", type=Path, help="a folder with an earlier file of each compiler: its images are kept where "
                        "text, options, headers and compiler are the same, and only what it lacks is compiled")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--pins", type=Path, default=PINS)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--check", action="store_true", help="build nothing; name each pinned text this tree no longer composes")
    parser.add_argument("--here", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--wrapped", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.wrapped:
        return print(json.dumps(wrapped(args.suite, json.loads(args.wrapped.read_text(encoding="utf-8")))))
    if args.check:
        lines = changed()
        raise SystemExit("\n".join(["the suite's files were built from other kernel texts; build them again:", *lines]) if lines else 0)
    if not (args.page and args.out and args.recordings):
        parser.error("--page, --out and --recordings are required")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.here:
        return build_here(args)
    if not args.python:
        parser.error("--python is required: one for each compiler")
    environment, built = {**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": "-1"}, []
    for name in ("GPUWM_AOT", "GPUWM_AOT_PACK"):     # an earlier file is read as a run reads it
        environment.pop(name, None)
    for python in args.python:
        done = subprocess.run([python, __file__, "--here", "--suite", args.suite, "--page", str(args.page), "--out", str(args.out),
                               "--recordings", str(args.recordings), "--workers", str(args.workers),
                               *(["--base", str(args.base)] if args.base else [])],
                              env=environment, stdout=subprocess.PIPE, text=True)
        if done.returncode:
            raise SystemExit(f"{python}: the build stopped with exit {done.returncode}")
        built.append(json.loads(done.stdout.strip().splitlines()[-1]))
    document = json.loads(args.pins.read_text(encoding="utf-8"))
    document["suites"] = sorted([*(row for row in document.get("suites", ()) if row["suite"] != args.suite),
                                 *(answer["pin"] for answer in built)], key=lambda row: row["filename"])
    args.pins.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    ledger = json.loads(args.ledger.read_text(encoding="utf-8")) if args.ledger.is_file() else {"schema": SCHEMA, "suites": {}}
    ledger["suites"][args.suite] = {source: proof for answer in built for source, proof in answer["proofs"].items()}
    args.ledger.write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps([{**answer["pin"], "sources": len(answer["pin"]["sources"]), "left_out": answer["left_out"],
                       "seconds": answer["seconds"]} for answer in built], indent=1))


if __name__ == "__main__":
    main()
