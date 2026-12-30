"""Make the sealed word receipts anew: the one part of the once-only records that needs a card.

    python -m tools.battery.once_card SCRATCH          # replay on both trees, then write the seals
    python -m tools.battery.once_card SCRATCH --keep   # and leave the two replay trees in SCRATCH

Run it inside a lease: a card of compute capability 10 or newer, 0.6 GB of it, 2 GB of main memory, one to five
minutes.  The tree must be committed; the seals name its commit.

THE BREAKAGE THIS PREVENTS.  The seals of the dynamics pin the bytes of the kernel loader, acoustic.py, dycore.py and
the mixing kernels.  A pin moved by hand says that the words were compared when nobody compared them.  Here the three
word replays (coordinate mixing, the diffusion drivers, the acoustic step) run under strict numerics on the tree the
seals name last and on this one, and tools/battery/loader_source_receipt.py writes a pin only for equal words: it
refuses at the first that differs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROOFS = ROOT / "tests/data/assembled_legacy_proofs"
LOADER = "gpuwm/core/kernels/__init__.py"
LOADER_TEST = ROOT / "tests/test_gbmpbl_loader_identity.py"


def _git(*command: str) -> str:
    return subprocess.run(["git", *command], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def moved(extension: dict) -> tuple[list[str], list[str]]:
    """The pinned sources whose bytes are not the sealed ones: the Python files, and MODULE=FILE for the kernels."""
    modules = {row["source"]: name for name, row in extension.get("module_sources", {}).items()}
    names = [name for name, row in extension["sources"].items()
             if name != LOADER and _sha(ROOT / name) != row["after"]["sha256"]]
    return [name for name in names if name not in modules], [f"{modules[name]}={name}" for name in names if name in modules]


def ready_to_compare(folder: Path, family: str) -> bool:
    """Whether a replay that ended red still gives the words loader_source_receipt.py asks for.

    A replay also holds its words against the GPU archives of earlier releases, and two families have left them behind:
    25,435 words of the coordinate mixing, every one of them WRF's own since it took WRF 4.7.1's rounding, and part of
    the diffusion drivers' cases.  The seal asks for WRF's words in the first, and for the same words on both trees in
    all three; the receipt checks that and refuses at the first that differs.  A replay that did not end stays refused."""
    audit = json.loads((folder / "source-audit.json").read_text(encoding="utf-8"))
    if not audit["source_fingerprint_unchanged"]:
        return False
    if family == "drivers":
        return audit["status"] == "complete" and all(row.get("arrays") for row in audit["comparisons"].values())
    proof = audit.get("native_proof", {})
    return (family == "coordinate" and "words moved" in audit.get("error", "")
            and proof.get("native_exact") is True and proof["native_different_words"] == 0
            and proof["changed_previously_native_equal_words"] == 0)


def _pin_loader(base: str, tip: str, words: int) -> None:
    """The loader's own pin, with a line that says between which commits no word moved."""
    text = LOADER_TEST.read_text(encoding="utf-8")
    pin = re.search(r'("gpuwm/core/kernels/__init__\.py"\)\.read_bytes\(\)\)\.hexdigest\(\) == ")([0-9a-f]{64})"', text)
    if pin[2] == _sha(ROOT / LOADER):
        return
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    changes = len(_git("log", "--format=%h", f"{base}..{tip}", "--", LOADER).split())
    said = (f"    # Re-pinned for {version}: {changes} changes of the loader; 0 of {words:,} words differ between\n"
            f"    # {base[:10]} and {tip[:10]} (slimming-loader-source-replay.json).\n")
    at = text.rindex("    root = ", 0, pin.start())
    text = text[:at] + said + text[at:pin.start(2)] + _sha(ROOT / LOADER) + text[pin.end(2):]
    LOADER_TEST.write_text(text, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--keep", action="store_true", help="leave the two replay trees in SCRATCH")
    args = parser.parse_args(argv)
    if _git("status", "--short", "--untracked-files=no"):
        parser.error("commit the tree first: the seals name the commit whose words were compared")
    extension = json.loads((PROOFS / "source-extension.json").read_text(encoding="utf-8"))
    commits = {"base": extension["measured_tip"], "tip": _git("rev-parse", "HEAD")}
    python, kernels = moved(extension)
    if not python and not kernels and _sha(ROOT / LOADER) == extension["sources"][LOADER]["after"]["sha256"]:
        print("the seals hold this tree's bytes already")
        return 0
    replay = args.scratch.resolve() / "replay"
    trees = {arm: args.scratch.resolve() / arm / "tree" for arm in commits}
    for arm, commit in commits.items():                 # a replay writes a list of its files beside its tree
        if not trees[arm].exists():
            _git("worktree", "add", "--detach", str(trees[arm]), commit)
    try:
        for arm, commit in commits.items():
            for family in ("coordinate", "drivers", "acoustic"):
                env = {**os.environ, "PYTHONPATH": str(trees[arm]), "GPUWM_NUMERICS": "strict"}
                folder = replay / f"{arm}-{family}"
                done = subprocess.run([sys.executable, "tools/assembled_legacy_replay.py", str(trees[arm]), str(folder), commit,
                                       "--family", family], cwd=trees[arm], env=env)
                if done.returncode and not ready_to_compare(folder, family):
                    raise SystemExit(f"{arm} {family}: the replay refused; read {folder / 'source-audit.json'}")
                print(f"{arm} {family}: replayed", flush=True)
        asked = [word for name in python for word in ("--moved", name)] + [word for name in kernels for word in ("--moved-kernel", name)]
        # Strict, as the replays: the writer also holds MYNN's compile string to its pin, which names the strict text.
        env = {**os.environ, "PYTHONPATH": str(ROOT), "GPUWM_NUMERICS": "strict"}
        subprocess.run([sys.executable, "tools/battery/loader_source_receipt.py", "--base", str(trees["base"]), "--replay", str(replay),
                        "--out", str(args.scratch / "receipt.json"), "--write", *asked], cwd=ROOT, env=env, check=True)
        rows = json.loads((args.scratch / "receipt.json").read_text(encoding="utf-8"))["measurements"].values()
        _pin_loader(commits["base"], commits["tip"], sum(row["words"] for row in rows))
    finally:
        if not args.keep:
            for tree in trees.values():
                _git("worktree", "remove", "--force", str(tree))
    print("sealed: " + ", ".join([LOADER, *python, *kernels]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
