"""Write anew every record of the tree that is made once, after the last join.

    python -m tools.battery.once_only                # write, read back, commit, then compare the sealed records
    python -m tools.battery.once_only --check        # compare every record; write and commit nothing
    python -m tools.battery.once_only --list         # the steps in their order
    python -m tools.battery.once_only --from claims  # go on at a step after a red one was mended
    python -m tools.battery.once_only --card FOLDER  # and then, in a lease, the two records that a card makes
    python -m tools.battery.once_only --keep FOLDER  # keep the compiled audit; the next pass compiles only what moved

THE BREAKAGE THIS PREVENTS
--------------------------
Each of these records reads files that later joins move, and some read each other: the registry's history names the
commit that holds the registry, the settings page is made from the registry, the claim list covers the registry, the
provenance page and the tests.  Written by hand at a closing tip they took an evening, and one written before the
record it reads was stale again by the next one.

Writing goes in the order of STEPS and stops at the first red step, with nothing committed after the registry.  A
step is green when its generator and the tests that read its record are.  What the script writes is committed at the
end; the version and the registry have a commit of their own before that, the registry because its history names it.

The records under COMPARED are not written here.  A sealed receipt stands for a replay on a card and a page's words
are a person's, so each is only compared, every red one is named, and the line says what makes it again.

The two records that a card makes come last, in this order: the seals, which name the commit whose words were compared,
then the packed copy lists of the tiles, whose sum covers the engine's texts, so that any later change makes them old.
Build the wheels after them, with ``--check`` green, and hold the wheels to tools/release/clean_install_gate.py and
tools/release/upgrade_gate.py.

No other step uses a card.  ``--jobs`` is 8 by default.  The rounding step compiles 506 sources for two card families, most of the
script's time; with ``--keep`` the pass at the closing tip compiles only the sources that moved since the last one.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Callable, NamedTuple

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = "gpuwm/physics_registry_v2.json"
HISTORY = "gpuwm/physics_registry_history.json"
AUTHOR = ("-c", "user.name=gpuwm", "-c", "user.email=gpuwm@localhost.invalid")


class Red(Exception):
    """A step that did not end green, with the words that say why."""


class Run:
    """One pass: its processes, its scratch folder and whether it may write."""

    def __init__(self, scratch: Path, jobs: int, keep: Path | None = None, carry: tuple[str, ...] = (), hexcore: Path | None = None):
        self.scratch, self.jobs, self.root, self.carry, self.hexcore = scratch, jobs, ROOT, carry, hexcore
        self.rounding = (keep or scratch).resolve() / "rounding"
        self.env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "GPUWM_NO_LOCAL_GPU": "1", "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONPATH": str(ROOT), "GPUWM_CUDA_ROUNDING_CACHE_DIR": str(self.rounding),
                    "GPUWM_CUDA_ROUNDING_WORKERS": str(jobs)}
        self.rounding.mkdir(parents=True, exist_ok=True)
        self.why: list[str] = []        # lines for the commit of the records

    def call(self, *command: str, beside: Path | None = None) -> str:
        """Run ``python COMMAND`` in the tree, with the packages in the folder ``beside`` importable too."""
        env = {**self.env, "PYTHONPATH": f"{self.root}{os.pathsep}{beside}"} if beside else self.env
        done = subprocess.run([sys.executable, *command], cwd=self.root, env=env, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        if done.returncode:
            raise Red((done.stdout + "\n" + done.stderr).strip())
        return done.stdout.strip() or done.stderr.strip()

    def tests(self, *files: str, parallel: bool = False) -> str:
        spread = ("-n", str(self.jobs)) if parallel else ()
        said = self.call("-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "not gpu", "--tb=line", "-rfEs", *spread,
                         *(f"tests/{name}.py" for name in files)).splitlines()
        for line in said:       # a test that was skipped has compared nothing, and pytest calls the file green
            if line.startswith("SKIPPED"):
                print(f"     {line}")
        return said[-1]

    def git(self, *command: str) -> str:
        return subprocess.run(["git", *AUTHOR, *command], cwd=self.root, check=True, capture_output=True, text=True,
                              encoding="utf-8").stdout

    def changed(self) -> list[str]:
        return self.git("diff", "--name-only", "HEAD").split()

    def commit(self, words: str) -> str:
        changed = self.changed()
        if not changed:
            return "nothing moved"
        self.git("commit", "-q", "-m", "\n\n".join([words, *(["\n".join(self.why)] if self.why else [])]), "--", *changed)
        self.why = []
        return f"{self.git('rev-parse', '--short=10', 'HEAD').strip()}: {len(changed)} files"


def _same(run: Run, path: str, *command: str) -> str:
    """The committed page against a fresh one, for a generator that has no --check of its own."""
    fresh = run.scratch / Path(path).name
    run.call(*command, str(fresh))
    if fresh.read_bytes() != (run.root / path).read_bytes():
        raise Red(f"{path} is not what its generator writes now")
    return f"{path} is current"


def _native_agrees(run: Run) -> None:
    carried = json.loads((run.root / "tools/release/carried_companions.json").read_text(encoding="utf-8"))
    forgotten = sorted(carried.keys() - set(run.carry))
    if forgotten:
        raise Red("; ".join(f"the engine asks for {name} {carried[name]}, a published one: a package of this version, or --carry {name}"
                            for name in forgotten))
    project = tomllib.loads((run.root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    three = {"gpuwm": project["version"],
             "its pin on gpuwm-native": ", ".join(line.partition("==")[2] for line in project["dependencies"]
                                                  if re.match(r"gpuwm[-_]native\b", line)) or "none",
             "gpuwm-native": (run.root / "gpuwm-native/gpuwm_native/VERSION").read_text(encoding="utf-8").strip()}
    if "gpuwm-native" in run.carry:
        del three["gpuwm"]
    if len(set(three.values())) != 1:
        raise Red("not one version: " + ", ".join(f"{what} {number}" for what, number in three.items()))


def _environment(run: Run) -> None:
    """The installed native package is the one the engine takes.

    THE BREAKAGE: beside a package of the release before, or with an engine of that release still installed, whose pin is the
    one that is read, the engine took the programs in ~/.gpuwm/bridges.  Every wizard call of the card tables stopped in the
    reader there, and the step said only that eight rows were red."""
    wrong = run.call("-c", "from gpuwm import native_package; found = native_package.installed(); "
                           "print(found.problem and f'{found.problem}, and the installed gpuwm asks for {found.required}' or 'ok')").splitlines()[-1]
    if wrong != "ok":
        raise Red(f"{wrong}: install the two wheels of this version in this environment first")


def _cargo() -> None:
    if shutil.which("cargo") is None:
        raise Red("cargo is not on PATH: the notices of the native programs are made of their lock files")


def _notices(run: Run) -> str:
    """The sounding crates in the binary notice, then the Zarr reader's notice, which holds that one whole.

    THE BREAKAGE: four crates of the map renderer joined after the last pass and the notice did not name them."""
    _cargo()
    said = run.call("tools/update_soundings_license_notice.py").splitlines()[-1]
    run.call("tools/update_zarr_license_notice.py")
    return said


def _notices_check(run: Run) -> str:
    _cargo()
    return [run.call(f"tools/update_{name}_license_notice.py", "--check").splitlines()[-1] for name in ("tui", "zarr", "soundings")][-1]


def _version(run: Run) -> str:
    """Every file that states a version, with the pins on the companions: gpuwm-native of this version, unless --carry names it.

    THE BREAKAGE: an engine of 3.1.4 asked for gpuwm-native 3.1.2.  The reader in it does not know what the engine asks,
    and an installation of the two packages alone stopped before its first step."""
    _cargo()
    version = tomllib.loads((run.root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    run.call("tools/release/bump_version.py", "--to", version, *(("--keep-companions", *run.carry) if run.carry else ()))
    _native_agrees(run)
    _environment(run)
    return run.commit(f"Every file that states a version says {version}")


def _version_check(run: Run) -> str:
    said = run.call("tools/release/bump_version.py", "--check")
    _native_agrees(run)
    _environment(run)
    return said.splitlines()[-1]


def _registry(run: Run) -> str:
    run.call("tools/build_registry.py", "--jobs", str(run.jobs))
    return run.commit("The registry of the joined tree")


def _history_misses(run: Run) -> bool:
    said = run.call("-c", "import json; from gpuwm.physics_registry import physics_registry, registry_sha256; "
                          f"print(registry_sha256(physics_registry()) in json.load(open({HISTORY!r}, encoding='utf-8'))['documents'])")
    return said.splitlines()[-1] != "True"


def _history(run: Run) -> str:
    if not _history_misses(run):
        return "the registry stands in it already"
    holds = run.git("log", "-1", "--format=%H", "--", REGISTRY).strip()
    return run.call("tools/registry_physics_history.py", "--since", f"{holds}~1", "--until", holds, "--write").splitlines()[-1]


def _history_check(run: Run) -> str:
    if _history_misses(run):
        raise Red(f"{HISTORY} has no row for the registry of this tree")
    return run.call("tools/registry_physics_history.py", "--check").splitlines()[-1]


def _cli_manual(run: Run) -> str:
    """The release the manual's opening names; its other words are a person's."""
    page = run.root / "docs/public/CLI-USER-MANUAL.md"
    version = tomllib.loads((run.root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    lines = page.read_bytes().decode("utf-8").split("\n")
    head = re.sub(r"\bgpuwm \d+(?:\.\d+)+\w*", f"gpuwm {version}", "\n".join(lines[:6]))
    page.write_bytes("\n".join([head, *lines[6:]]).encode("utf-8"))
    return f"names gpuwm {version}"


def _rounding_check(run: Run) -> str:
    """THE BREAKAGE: where no NVRTC is found the test skips itself, the file counts as green, and nothing was compared; a
    record made there held five sources as "compile_failed" (30 Dec 2026)."""
    found = json.loads(run.call("-m", "tools.cuda_rounding_check", "--compiler-info"))
    if "unavailable" in found or not {100, 120} <= set(found["supported_architectures"]):
        raise Red("this environment has no NVRTC that compiles for sm_100 and sm_120, so no source can be compared: "
                  + found.get("unavailable", f"it knows {found.get('supported_architectures')}").strip())
    return run.tests("test_cuda_rounding_check")


def _rounding(run: Run) -> str:
    """Compile once, then record from that audit: a refresh changes diagnostics and certifies no words."""
    path = run.root / "tools/cuda_rounding_baseline.json"
    try:
        return _rounding_check(run)
    except Red:
        audits = sorted(run.rounding.glob("rounding-audit-*.json"), key=lambda path: path.stat().st_mtime)
        if not audits:
            raise
    before = json.loads(path.read_text(encoding="utf-8"))["units"]
    run.call("-m", "tools.cuda_rounding_check", "--arch", "120", "--arch", "100", "--operations", "--workers", str(run.jobs),
             "--report-only", "--reuse-audit", str(audits[-1]), "--json", str(run.scratch / "audit.json"),
             "--update-baseline", str(path))
    after = json.loads(path.read_text(encoding="utf-8"))["units"]
    if failed := [name for name, unit in after.items() if unit["coverage"] != "compiled"]:
        raise Red(f"{len(failed)} sources did not compile and may not be recorded: {', '.join(failed)}")
    run.tests("test_cuda_rounding_check")
    moved = [name for name in after if name in before
             and any(after[name].get(key) != before[name].get(key) for key in ("differences", "dataflow_differences"))]
    print(f"     {len(after.keys() - before.keys())} sources new, {len(before.keys() - after.keys())} gone, "
          f"{sum(after[name] != before[name] for name in after.keys() & before.keys())} changed; other signatures on the "
          f"two card families than before: {', '.join(moved) or 'none'}")
    return f"{len(after)} sources"


def _gfs_twins(run: Run) -> str:
    """The generated bookkeeping of the gfs_v17 adjoint, then the sums of the forward sources its twins were made from.

    THE BREAKAGE: both went stale twice while branches were joined, and the suite's adjoint then refused its slots.  A sum
    that moves says that the forward's text moved, not that the twin still is its derivative: each such slot is named here
    with the gate that shows it.  The twins of the dynamics and of the boundary layer load only beside the hex package
    (``--hex``); without it their sums stay as they are, and the line names them."""
    path = run.root / "gpuwm/ad/gfs_v17/PINS.json"
    run.call("-m", "gpuwm.ad.gfs_v17.gen_bookkeeping", "--write")
    before = json.loads(path.read_text(encoding="utf-8"))
    said = run.call("-m", "gpuwm.ad.gfs_v17.pins", "--write", beside=run.hexcore)
    after = json.loads(path.read_text(encoding="utf-8"))
    # The files of the hex package keep the sums of the release its twin was proven against: the note that names a later one
    # is true until that proof runs again.
    kept = {item: digest for slot, items in before.items() for item, digest in items.items() if item.startswith("hexfile:")}
    if any(items.get(item, digest) != digest for items in after.values() for item, digest in kept.items()):
        after = {slot: {item: kept.get(item, digest) for item, digest in items.items()} for slot, items in after.items()}
        path.write_bytes((json.dumps(after, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    for line in said.splitlines():
        if "NOT RE-PINNED" in line:
            print(f"     {line}")
    moved = {slot: [item for item in after[slot] if before.get(slot, {}).get(item) != after[slot][item]] for slot in after}
    moved = {slot: items for slot, items in moved.items() if items}
    for slot, items in moved.items():
        print(f"     pinned anew: {slot}: {', '.join(items)}")
    if moved:
        print("     their gate, on a card: python -m gpuwm adjoint-test --suite gfs_v17 --columns")
    return f"{len(moved)} of {len(after)} slots pinned anew"


def _gfs_check(run: Run) -> str:
    run.call("-m", "gpuwm.ad.gfs_v17.gen_bookkeeping", "--check")
    try:
        run.call("-m", "gpuwm.ad.gfs_v17.pins", "--check", beside=run.hexcore)
        return "every slot is current"
    except Red as why:
        lines = str(why).splitlines()
        left = [line.split()[0] for line in lines if " NOT CHECKED" in line]
        if run.hexcore or not left or any(" STALE " in line for line in lines):
            raise
        return f"current, but {' and '.join(left)} NOT CHECKED: name the folder of the hex package with --hex"


def _sizes_check(run: Run) -> str:
    _environment(run)
    return run.tests("test_tile_sizes_table", "test_readme_card_table", parallel=True)


def _sizes(run: Run) -> str:
    """The tables hold within 3 per cent; only one that does not is computed again (24 plans, the longest step)."""
    try:
        return _sizes_check(run)
    except Red as red:
        said = str(red)
    rows = [row for row in re.findall(r"the wizard writes (\| \d+ GB \|.*? GiB \|)", said)]
    for row in dict.fromkeys(rows):
        head = row.split("|")[1].strip()
        for name in ("README.md", "docs/public/HARDWARE.md", "docs/public/TILES.md"):
            page = run.root / name
            text = page.read_bytes().decode("utf-8")
            page.write_bytes(re.sub(rf"^\| {head} \| \d+ x \d+ \| \d+ x \d+ km \| [\d.]+ GiB \|$", lambda _: row, text, flags=re.M)
                             .encode("utf-8"))
    if "tile_sizes.py writes" in said:
        page = run.root / "docs/public/TILES.md"
        text = page.read_bytes().decode("utf-8")
        for row in run.call("tools/tile_sizes.py", "--jobs", str(run.jobs)).splitlines()[2:]:
            head = re.escape("|".join(row.split("|")[:3]) + "|")
            text, count = re.subn(rf"^{head} \d+ x \d+ \|.*$", lambda _, row=row: row, text, flags=re.M)
            if count != 1:
                raise Red(f"docs/public/TILES.md has {count} rows for {row!r}")
        page.write_bytes(text.encode("utf-8"))
    return _sizes_check(run)


def _claims(run: Run) -> str:
    """Lines nobody has held against the receipt yet are printed: the tool gives them no attribution, a reader may."""
    path = run.root / "gpuwm/verify/ftz_claim_sites.json"

    def lines():
        return {(site["file"], site["anchor"]) for site in json.loads(path.read_text(encoding="utf-8"))["sites"]}
    before = lines()
    said = run.call("-m", "tools.ftz_receipt.claim_census").splitlines()[-1]
    for name, anchor in sorted(lines() - before):
        print(f"     new claim line {name}: {anchor.strip()[:110]}")
    return said


def _fell(run: Run, old: dict, new: dict) -> list[str]:
    """One line for each file that collects fewer tests than the census before: the counts and the commits that took tests out.

    The census asks that a count that fell is explained where it is recorded.  A file with no such commit is named as one."""
    was, lines = old["recorded_at_commit"], []
    for leg, body in new["legs"].items():
        before = old["legs"].get(leg, {}).get("files", {})
        for name, count in body["files"].items():
            if count >= before.get(name, count):
                continue
            said = run.git("log", "--no-merges", "--format=%h %s", r"-G^\s*(def test_|@pytest\.mark|@requires_|pytestmark)", f"{was}..HEAD", "--", name)
            lines.append(f"{name} {before[name]} to {count}: " + ("; ".join(said.splitlines()) or "NO COMMIT OF THE FILE SAYS WHY"))
        lines += [f"{name} {count} to none: off the {leg} list" for name, count in before.items() if name not in body["files"]]
    return list(dict.fromkeys(lines))


def _census(run: Run) -> str:
    """A pass that finds no other counts leaves the file: it names its commit and day, which are no news alone."""
    path = run.root / "tools/battery/list_census.json"
    held = path.read_bytes()
    said = run.call("-m", "tools.battery.record_list_census", "--jobs", str(run.jobs)).splitlines()
    if json.loads(held)["legs"] == json.loads(path.read_bytes())["legs"]:
        path.write_bytes(held)
        return "the counts stand"
    fell = _fell(run, json.loads(held), json.loads(path.read_text(encoding="utf-8")))
    for line in fell:
        print(f"     {line}")
    run.why += ["Files that collect fewer tests than at the last census:", *fell] if fell else []
    return said[-1]


def _command(*command: str) -> Callable[[Run], str]:
    return lambda run: (run.call(*(word.format(jobs=run.jobs) for word in command)).splitlines() or [""])[-1]


class Step(NamedTuple):
    name: str
    write: Callable[[Run], str]
    check: Callable[[Run], str] | None      #: None: the tests that read the record are the comparison
    readers: tuple[str, ...]
    records: tuple[str, ...]


STEPS = (
    Step("version", _version, _version_check, ("test_release_bump_version",),
         ("pyproject.toml", "gpuwm-native/gpuwm_native/VERSION", "gpuwm-kernels/gpuwm_kernels/VERSION",
          "gpuwm-kernels-startup/gpuwm_kernels_startup/VERSION", "tools/arwen-tui/Cargo.toml", "tools/arwen-tui/Cargo.lock",
          "tools/release/carried_companions.json", "tools/arwen-ui-vendor/manifest.json", "licenses/",
          "tools/rustwx/assets/basemap/")),
    Step("notices", _notices, _notices_check, ("test_licence_notices_ship",), ("licenses/", "tools/rustwx/assets/basemap/")),
    Step("registry", _registry, _command("tools/build_registry.py", "--check", "--jobs", "{jobs}"),
         ("test_build_registry", "test_real_init_wrf_citations"),
         (REGISTRY,)),
    Step("history", _history, _history_check, ("test_registry_physics_identity",), (HISTORY,)),
    Step("settings", _command("-m", "gpuwm.settings_page", "--page", "docs/public/SETTINGS.md"),
         lambda run: _same(run, "docs/public/SETTINGS.md", "-m", "gpuwm.settings_page", "--page"),
         ("test_settings_page",), ("docs/public/SETTINGS.md",)),
    Step("ground-truth", _command("tools/report_registry_ground_truth.py"),
         lambda run: _same(run, "docs/public/receipts/F2-ground-truth.json", "tools/report_registry_ground_truth.py", "--out"),
         ("test_physics_registry_composition",), ("docs/public/receipts/F2-ground-truth.json",)),
    Step("composition-walk", _command("tools/report_physics_composition_walk.py", "--jobs", "{jobs}"), None,
         ("test_physics_composition_walk",), ("docs/public/receipts/physics-composition-walk.json",)),
    Step("wrf-options", _command("tools/build_wrf_option_coverage.py"),
         _command("tools/build_wrf_option_coverage.py", "--check"), ("test_wrf_options_page",), ("docs/public/WRF-OPTIONS.md",)),
    Step("cli-options", _command("-m", "tools.build_cli_options_doc"),
         _command("-m", "tools.build_cli_options_doc", "--check"), ("test_cli_options_go_help", "test_docs_extras_agree_with_code"),
         ("docs/public/CLI-OPTIONS.md",)),
    Step("cli-manual", _cli_manual, None, ("test_cli_manual_names_this_release",), ("docs/public/CLI-USER-MANUAL.md",)),
    Step("citations", _command("tools/check_doc_anchors.py", "--write"), _command("tools/check_doc_anchors.py", "--quiet"),
         ("test_doc_anchors",), ("docs/manual/", "docs/public/")),
    Step("research", _command("-m", "tools.battery.record_research_authority"), None, ("test_research_catalog",),
         ("gpuwm/data/tui/research-diagnostics.json",)),
    Step("adjoint", _command("tools/ad/regen.py"), _command("tools/ad/regen.py", "--check"),
         ("test_ad_generated_pins",), ("gpuwm/ad/",)),
    Step("adjoint-regional", _command("tools/ad/regional/regen.py"), _command("tools/ad/regional/regen.py", "--check"),
         ("test_ad_regional_generated",), ("gpuwm/ad/",)),
    Step("adjoint-gfs", _gfs_twins, _gfs_check,
         ("test_ad_gfs_v17_bookkeeping_generated", "test_ad_gfs_v17_step"), ("gpuwm/ad/gfs_v17/",)),
    Step("rounding", _rounding, _rounding_check, (), ("tools/cuda_rounding_baseline.json",)),
    Step("sizes", _sizes, _sizes_check, (), ("README.md", "docs/public/HARDWARE.md", "docs/public/TILES.md")),
    Step("ftz-routes", _command("-m", "tools.ftz_receipt.route_inventory"),
         _command("-m", "tools.ftz_receipt.route_inventory", "--check"), ("test_ftz_route_inventory",),
         ("tools/ftz_receipt/receipt/route_inventory.json",)),
    Step("ftz-statement", _command("-m", "tools.ftz_receipt.render_statement"),
         _command("-m", "tools.ftz_receipt.render_statement", "--check"), ("test_ftz_render",), ("PROVENANCE.md",)),
    Step("claims", _claims, _command("-m", "tools.ftz_receipt.claim_census", "--check"),
         ("test_ftz_claim_consistency", "test_ftz_receipt"), ("gpuwm/verify/ftz_claim_sites.json",)),
    Step("list-census", _census, _command("-m", "tools.battery.record_list_census", "--check", "--jobs", "{jobs}"),
         ("test_battery_list_census",), ("tools/battery/list_census.json",)),
)

#: The records a card makes, in their order: name, the command, and the words of its commit.
CARD = (
    ("sealed words", ("-m", "tools.battery.once_card", "{folder}"), "The word receipts of the joined tree"),
    ("step records", ("-m", "tilestream.packed_records"), "The copy lists of the default suites in tiles"),
)

#: Where they write files of new names.
CARD_FOLDERS = ("tests/data/assembled_legacy_proofs", "tilestream/step_records")

#: Name, the tests that compare it (or a command, given with its ``-m``), and what makes it again.
COMPARED = (
    ("adjoint proofs", ("test_ad_regional_proven",),
     "the family's card gates on every architecture it names, then tools/ad/regional/record_proven.py"),
    ("sealed words", ("test_gbmpbl_loader_identity", "test_diff_opt1_wrf471", "test_diffusion_drivers_wrf471_parity",
                      "test_smallstep_oracle_contract"), "python -m tools.battery.once_card SCRATCH, in a lease (0.6 GB, five minutes)"),
    ("mesh door", ("test_mpas_static_door",), "the static engine's receipt of the tree's own build"),
    ("mp 8 freeze", ("test_mp8_frozen",), "the word replay its first lines name, on a card"),
    ("fast form table", ("test_every_fast_form_is_proven",), "a row in tests/fast_forms.py with the test that proves the form"),
    ("skip gates", ("test_must_run_gates",), "a line for the test's own gate in tests/test_must_run_gates.py, read by a person"),
    ("release pages", ("test_first_light_page", "test_readme_news_names_this_release", "test_manual_version_claims",
                       "test_manual_registry_counts", "test_physics_doc_registry_claims", "test_manual_options_agree"),
     "the words of a person, on the page the test names"),
    ("step records", ("-m tilestream.packed_records --check",),
     "python -m tilestream.packed_records, on a card, about half an hour for the 102 suites: a list of another engine text is refused"),
    ("kernel packs", ("test_kernel_pack_fresh_resolve",), "tools/build_firstrun_pack.py on the tree's final kernel texts"),
)


def _red(said: str) -> str:
    lines = [line for line in said.splitlines() if line.strip()]
    named = [line for line in lines if line.startswith(("FAILED", "ERROR", "DRIFTED", "UNRESOLVED", "regen --check", "NO RECORD", "OLD"))]
    shown = named[:12] + ([f"... {len(named) - 12} more"] if len(named) > 12 else []) if named else lines[-12:]
    return "\n".join("     " + line[:300] for line in shown)


def _line(number: int, name: str, began: float, verdict: str, note: str = "") -> None:
    print(f"{number:2d}/{len(STEPS) + len(COMPARED)} {name:24s} {time.monotonic() - began:6.1f} s  {verdict:5s} {note[:160]}", flush=True)


def _compare(run: Run, number: int) -> list[str]:
    red = []
    for number, (name, readers, again) in enumerate(COMPARED, number):
        began = time.monotonic()
        try:
            commands = [reader.split() for reader in readers if reader.startswith("-m ")]
            said = [run.call(*command).splitlines()[-1] for command in commands]
            tests = [reader for reader in readers if not reader.startswith("-m ")]
            _line(number, name, began, "green", (said + ([run.tests(*tests)] if tests else []))[-1])
        except Red as why:
            red.append(name)
            _line(number, name, began, "RED", "made again by: " + again)
            print(_red(str(why)), flush=True)
    return red


def _on_card(run: Run, folder: Path) -> str | None:
    """Make the records of CARD on the card of this lease and commit each; the name of the first red one."""
    for number, (name, command, words) in enumerate(CARD, 1):
        began = time.monotonic()
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(run.root)}
        done = subprocess.run([sys.executable, *(word.format(folder=folder) for word in command)], cwd=run.root, env=env)
        green = done.returncode == 0
        if green:
            run.git("add", "-A", "--", *(name for name in CARD_FOLDERS if (run.root / name).is_dir()))
        print(f"card {number}/{len(CARD)} {name:19s} {time.monotonic() - began:6.1f} s  "
              + (f"green {run.commit(words)}" if green else f"RED   exit {done.returncode}"), flush=True)
        if not green:
            return name
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare every record; write and commit nothing")
    parser.add_argument("--list", action="store_true", help="print the steps in their order")
    parser.add_argument("--from", dest="start", choices=[step.name for step in STEPS], help="go on at this step")
    parser.add_argument("--without", nargs="+", default=[], choices=[step.name for step in STEPS], metavar="STEP",
                        help="leave these out, for a rehearsal: the end names them and is red")
    parser.add_argument("--keep", type=Path, metavar="FOLDER", help="keep the compiled rounding audit here for the next pass")
    parser.add_argument("--jobs", type=int, default=8, help="processes of the steps that can share their work (8)")
    parser.add_argument("--carry", nargs="+", default=[], metavar="PACKAGE",
                        help="companions that stay the published ones, under their version (tools/release/bump_version.py)")
    parser.add_argument("--hex", type=Path, metavar="FOLDER", help="a site-packages folder with the hex package, whose twins two sums "
                        "of the gfs_v17 adjoint stand for")
    parser.add_argument("--card", type=Path, metavar="FOLDER", help="then make the records of a card too, in a lease; FOLDER is for the replays")
    args = parser.parse_args(argv)
    if args.card and args.check:
        parser.error("--check makes nothing: leave --card out")
    if args.list:
        for number, step in enumerate(STEPS, 1):
            print(f"{number:2d} {step.name:24s} writes {', '.join(step.records)}")
        for name, command, _ in CARD:
            print(f"   {name:24s} on a card, with --card: python {' '.join(command).format(folder='FOLDER')}")
        for number, (name, readers, again) in enumerate(COMPARED, len(STEPS) + 1):
            print(f"{number:2d} {name:24s} compared; made again by {again}")
        return 0
    first = next((i for i, step in enumerate(STEPS) if step.name == args.start), 0)
    began, red = time.monotonic(), []
    with tempfile.TemporaryDirectory(prefix="once-only-") as scratch:
        run = Run(Path(scratch), args.jobs, args.keep, tuple(args.carry), args.hex and args.hex.resolve())
        records = tuple(record for step in STEPS for record in step.records)
        # Breakage: the commit at the end takes every changed file, so another change in the tree would go in under its name.
        foreign = [name for name in run.changed() if not (args.start and name.startswith(records))]
        if foreign and not args.check:
            print("the commit at the end would take these changes along; commit or put them back first: " + ", ".join(foreign[:8]))
            return 2
        for number, step in enumerate(STEPS[first:], first + 1):
            at = time.monotonic()
            if step.name in args.without:
                red.append(f"{step.name} (left out)")
                _line(number, step.name, at, "LEFT")
                continue
            try:
                note = (step.check(run) if step.check else "") if args.check else step.write(run)
                if step.readers and not (args.check and step.check):
                    read = run.tests(*step.readers)
                    note = note or read
                _line(number, step.name, at, "green", note)
            except Red as why:
                red.append(step.name)
                _line(number, step.name, at, "RED")
                print(_red(str(why)), flush=True)
                if not args.check:
                    print(f"stopped at {step.name}; nothing was committed after the registry.  Mend it, then --from {step.name}")
                    return 1
        if not args.check:
            print("     committed " + run.commit("The records of the joined tree that are made once"), flush=True)
            if args.card and (stopped := _on_card(run, args.card.resolve())):
                print(f"stopped at {stopped}; what is above it is committed")
                return 1
        red += _compare(run, len(STEPS) + 1)
    print(f"{(time.monotonic() - began) / 60:.1f} minutes, " + (f"red: {', '.join(red)}" if red else "every record is green"))
    return 1 if red else 0


if __name__ == "__main__":
    raise SystemExit(main())
