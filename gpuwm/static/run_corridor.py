"""Statics corridors a prepared run builds for itself at its start.

A nest that moves, and a nest that is born during the run, takes its ground
from a statics corridor (:mod:`gpuwm.static.corridor`): the fine ground of
everything it can reach.  A preparation seals it when the experiment asks for
such a nest.  A tree prepared before the nest was asked for holds none, and one
prepared for a shorter run holds too little.

THE BREAKAGE THIS PREVENTS: such a tree was refused at the start of its
forecast, and the way out was the whole preparation again, although the ground
is the only thing that was missing and the geography it comes from is named in
the tree's own receipt.

WHAT IT BUILDS is what the preparation would have sealed: the same emitter, the
same geography (the root the tree names, or another copy whose dataset indexes
are the same files), the same terrain settings.  Ground that is already in use
stays what it is (:func:`gpuwm.static.corridor.corridor_on_held_ground`): the
footprint a child stands on from the start, and a corridor of this tree that
covered less.

WHERE IT GOES: a folder beside the prepared tree, which itself stays as it was
sealed.  A later start of the same tree, a restart included, finds it there and
reads the same bytes; a longer run of it builds a larger one on the same ground.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from gpuwm.static.corridor import (
    STATICS_CORRIDOR_BUILD_CONTRACT, STATICS_CORRIDOR_RECEIPT,
    ChildStaticsCorridor, CorridorRefusal, HeldGround,
    emit_statics_corridor_set, geometry_window, load_child_statics_corridor,
    planned_corridor)

SCHEMA = "gpuwm-run-statics-corridor-v1"
FOLDER_SUFFIX = ".statics-corridor"


@dataclass(frozen=True)
class RunGeography:
    """The static catalog a run may build ground from, and where it is."""

    catalog: object
    receipt: Mapping[str, object]
    #: ``None`` when the datasets are the ones the tree was prepared from,
    #: else one sentence that says what is different.
    note: str | None = None

    @property
    def root(self) -> str:
        return str(self.receipt["geog_root"])


def recorded_static_catalog(preparation: Mapping[str, object]):
    """The static catalog receipt a preparation document holds, or ``None``."""

    for holder in (preparation, preparation.get("provenance") or {}):
        value = holder.get("static_catalog")
        if isinstance(value, Mapping):
            return value
    return None


def _dataset_indexes(receipt) -> dict[tuple[str, str], str]:
    """``(domain, field) -> sha256 of that dataset's index``, whatever the root."""

    hashes = receipt.get("geog_index_sha256") or {}
    return {(label, name): hashes.get(str(Path(directory) / "index"), "")
            for label, chosen in (receipt.get("selections") or {}).items()
            for name, directory in chosen.items()}


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _namelist(exp, recorded, prepared_root: Path, experiment_config: Path,
              scratch: Path) -> Path:
    """The WPS namelist whose ``geog_data_res`` selected the tree's datasets."""

    named = (recorded or {}).get("wps_namelist") or {}
    beside = Path(prepared_root) / "namelist.wps"
    places = [Path(named["path"])] if named.get("path") else []
    places += [beside, *sorted(Path(prepared_root).glob("*/*.wps"))]
    here = [path for path in places if path.is_file()]
    for path in here:
        if named.get("sha256") in (None, _sha256(path)):
            return path
    if beside.is_file():
        return beside
    from gpuwm.companion_domains import configuration_wps_namelist
    from gpuwm.config_authority import read_config_tables

    return configuration_wps_namelist(
        Path(experiment_config), exp, raw=read_config_tables(experiment_config),
        into=scratch)


def find_geography(exp, *, preparation: Mapping[str, object],
                   prepared_root: Path, experiment_config: Path,
                   wanted: Sequence[int], static_highres=None) -> RunGeography:
    """The geography to build corridors from, or a refusal that names it.

    The tree's own root first, then the one the configuration names, then this
    machine's default.  A root whose dataset indexes are the ones the tree
    recorded is the same geography wherever it lies.  Another one is used when
    no root has the recorded ones, and says so.
    """

    import tempfile

    from gpuwm.geog_assets import config_geog_root, default_geog_root
    from gpuwm.hrrr_native_static import verified_static_catalog
    from gpuwm.static.terrain_smoothing import selection_carrier_kwargs

    recorded = recorded_static_catalog(preparation)
    roots: list[Path] = []
    if recorded and recorded.get("geog_root"):
        roots.append(Path(str(recorded["geog_root"])))
    for source in (lambda: config_geog_root(experiment_config), default_geog_root):
        try:
            roots.append(Path(source()))
        except (OSError, ValueError, KeyError):
            continue
    known = None if recorded is None else _dataset_indexes(recorded)
    other, problems = None, []
    with tempfile.TemporaryDirectory(prefix="gpuwm-corridor-") as scratch:
        namelist = _namelist(exp, recorded, prepared_root, experiment_config,
                             Path(scratch))
        # The catalog outlives this block; it reads the namelist again.
        if Path(scratch) in namelist.resolve().parents:
            namelist = _kept_namelist(namelist, prepared_root)
    for root in dict.fromkeys(path.expanduser() for path in roots):
        try:
            catalog, receipt = verified_static_catalog(
                namelist, root, [int(domain.grid_id) for domain in exp.domains],
                **selection_carrier_kwargs(static_highres))
        except (OSError, ValueError) as problem:
            problems.append(f"{root}: {problem}")
            continue
        if known is None or _dataset_indexes(receipt) == known:
            return RunGeography(catalog, receipt)
        other = other or RunGeography(catalog, receipt, note=(
            f"{root} holds other datasets than the ones this tree was "
            "prepared from"))
    if other is not None:
        return other
    names = ", ".join(f"d{int(gid):02d}" for gid in wanted)
    raise CorridorRefusal(
        f"{names} moves or starts during the run and takes its ground from a "
        "statics corridor.  This prepared tree seals none that serves, and the "
        "static geography to build it from is not on this machine ("
        + ("; ".join(problems) or "no root is named") + ").  Set "
        "GPUWM_WPS_GEOG to a WPS_GEOG folder, or stage one with `gpuwm "
        "fetch-geog`, and start again: the run then builds the corridor "
        "itself and the prepared tree stays as it is.")


def _writable_home(prepared_root: Path) -> Path:
    """Beside the prepared tree, or the user's cache where that cannot be written."""

    beside = Path(f"{Path(prepared_root).resolve()}{FOLDER_SUFFIX}")
    try:
        beside.mkdir(exist_ok=True)
        if os.access(beside, os.W_OK):
            return beside
    except OSError:
        pass
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    home = base / "gpuwm" / "statics-corridor"
    home.mkdir(parents=True, exist_ok=True)
    return home


def _kept_namelist(namelist: Path, prepared_root: Path) -> Path:
    data = namelist.read_bytes()
    kept = _writable_home(prepared_root) / (
        f"{hashlib.sha256(data).hexdigest()[:16]}.namelist.wps")
    if not kept.is_file():
        partial = kept.with_name(f"{kept.name}.{os.getpid()}")
        partial.write_bytes(data)
        os.replace(partial, kept)
    return kept


def _ground_sha256(held: HeldGround | None) -> str | None:
    if held is None:
        return None
    digest = hashlib.sha256(repr(held.window).encode())
    for name in sorted(held.fields):
        value = np.ascontiguousarray(held.fields[name], dtype=np.float64)
        digest.update(f"{name}{value.shape}".encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _inputs(exp, grid_ids, geography: RunGeography, static_highres,
            held) -> dict[str, object]:
    """Everything the ground of these corridors depends on."""

    from gpuwm.ingest.prepared_cache import prepared_domain_config_identity
    from gpuwm.static.highres_production import static_highres_identity

    by_id = {int(domain.grid_id): domain for domain in exp.domains}

    def config(gid):
        value = prepared_domain_config_identity(by_id[gid])
        # A longer run of the same tree is the same ground.
        value["run"].pop("run_seconds", None)
        return value

    document = {
        "schema": SCHEMA,
        "build_contract": STATICS_CORRIDOR_BUILD_CONTRACT,
        "projection": repr(exp.projection),
        "geography": {"-".join(key): value for key, value
                      in sorted(_dataset_indexes(geography.receipt).items())},
        "geog_root": geography.root,
        "static_highres": static_highres_identity(static_highres),
        "domains": {f"d{gid:02d}": {
            "config": config(gid),
            "held_ground_sha256": _ground_sha256(held.get(gid)),
            "geometry": planned_corridor(exp, by_id[gid]).geometry,
        } for gid in grid_ids}}
    return json.loads(json.dumps(document, sort_keys=True, default=str))


def _smaller_corridors(home: Path, inputs, load):
    """``grid id -> HeldGround`` from earlier starts of this tree.

    A run carried on for longer than it was first asked for can reach further
    than the corridor of its first start covers.  Its nests stand on ground
    from that corridor, so the larger one gives the same ground back.
    """

    def tree(document, label):
        row = dict(document["domains"][label])
        geometry = row.pop("geometry")
        return ({key: value for key, value in document.items()
                 if key != "domains"}, row, geometry["frame_grid_id"])

    found: dict[int, HeldGround] = {}
    for path in sorted(home.glob("*/inputs.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        for label in inputs["domains"]:
            if (label not in document.get("domains", {})
                    or tree(document, label) != tree(inputs, label)):
                continue
            gid = int(label[1:])
            held = HeldGround.of_corridor(load(
                path.parent, gid,
                document["domains"][label]["geometry"]))
            if (gid not in found or held.window[2] * held.window[3]
                    > found[gid].window[2] * found[gid].window[3]):
                found[gid] = held
    return found


#: Why a run of a prepared tree builds corridors itself.
_TREE_HAS_NONE = ("moves or starts during the run and the prepared tree holds "
                  "no fine ground for all it can reach")


def corridors_at_start(*, exp, grids, grid_ids, geography: RunGeography,
                       prepared_root: Path | None = None, static_highres=None,
                       held: Mapping[int, HeldGround] | None = None,
                       home: Path | None = None, reason: str = _TREE_HAS_NONE,
                       announce=print
                       ) -> dict[int, tuple[ChildStaticsCorridor, Path]]:
    """Build, or find from an earlier start, the corridors of ``grid_ids``.

    ``held`` is the ground already in use (:class:`HeldGround`): the
    footprint of a child that is there from the start, or a sealed corridor
    that covers less.  A nest that is born during the run and had no corridor
    holds none.  Returns ``grid id -> (corridor, its file)``.

    With ``home`` (a run that has no prepared tree, :class:`CaseGround`) the
    corridors go there, ``held`` says all there is to say about the ground in
    use, and what another start left in that folder has no part in it.
    """

    grid_ids = tuple(sorted(int(gid) for gid in grid_ids))
    held = {gid: held[gid] for gid in grid_ids if (held or {}).get(gid)}
    by_id = {int(domain.grid_id): index
             for index, domain in enumerate(exp.domains)}

    def load(folder: Path, gid: int, geometry=None):
        child = exp.domains[by_id[gid]]
        plan = planned_corridor(exp, child)
        return load_child_statics_corridor(
            folder, expected_set_receipt=json.loads(
                (folder / STATICS_CORRIDOR_RECEIPT).read_text(encoding="utf-8")),
            grid_id=gid, child_dc=child,
            parent_run=exp.domains[by_id[int(child.parent_id)]].run,
            reference_grid=grids[by_id[gid]], frame_kwargs=plan.frame_kwargs,
            required_window=(plan.window if geometry is None
                             else geometry_window(geometry)),
            reach=plan.reach)

    inputs = _inputs(exp, grid_ids, geography, static_highres, held)
    payload = json.dumps(inputs, indent=1, sort_keys=True) + "\n"
    key = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    own_home = home is not None
    home = Path(home) if own_home else _writable_home(prepared_root)
    folder = home / key
    names = ", ".join(f"d{gid:02d}" for gid in grid_ids)
    if (folder / STATICS_CORRIDOR_RECEIPT).is_file():
        announce(f"statics corridor: {names} from {folder}, built by an "
                 f"earlier start of this {'run' if own_home else 'tree'}")
    else:
        started = time.perf_counter()
        home.mkdir(parents=True, exist_ok=True)
        pending = home / f".{key}.{os.getpid()}"
        shutil.rmtree(pending, ignore_errors=True)
        try:
            emit_statics_corridor_set(
                exp=exp, grids=grids, static_catalog=geography.catalog,
                directory=pending, statics_corridor=grid_ids,
                static_highres=static_highres,
                held_ground={**held, **({} if own_home else
                                        _smaller_corridors(home, inputs, load))})
            (pending / "inputs.json").write_text(payload, encoding="utf-8")
            try:
                os.replace(pending, folder)
            except OSError:
                # Another start of the same tree was first.
                if not (folder / STATICS_CORRIDOR_RECEIPT).is_file():
                    raise
        finally:
            shutil.rmtree(pending, ignore_errors=True)
        announce(
            f"statics corridor: {names} {reason}, so this start built it "
            f"from {geography.root} in "
            f"{time.perf_counter() - started:.1f} s; kept in {folder} for the "
            "next start"
            + (f".  NOTE: {geography.note}; ground that is already in use "
               "stays, and the new one goes on beyond it"
               if geography.note else ""))
    return {gid: (load(folder, gid), folder / f"d{gid:02d}.npz")
            for gid in grid_ids}


def case_geography(exp, catalog, *, geog_root) -> RunGeography:
    """The geography a run from forcing files builds its nests' ground from."""

    from gpuwm.hrrr_native_static import verified_static_catalog
    from gpuwm.ingest.nest_init import _static_catalog
    from gpuwm.static.terrain_smoothing import selection_carrier_kwargs

    static = _static_catalog(catalog)
    namelist, = (Path(item.path) for item in static.files
                 if getattr(item, "role", None) == "wps_namelist")
    _, receipt = verified_static_catalog(
        namelist, Path(getattr(static, "geog_root", None) or geog_root),
        [int(domain.grid_id) for domain in exp.domains],
        **selection_carrier_kwargs(getattr(catalog, "static_highres", None)))
    return RunGeography(static, receipt)


#: The header entry of a checkpoint that says how such ground came about.
CASE_GROUND_HEADER = "case_ground"
CASE_GROUND_FOLDER = "statics-corridor"
CASE_GROUND_STATICS = (
    "footprint statics cropped from the child-resolution statics corridor this run built itself, because the nest moves "
    "over ground steeper than a forecast runs on: that ground is smoothed once for all the nest can reach; terrain "
    "adjustment via the t=0 nest cold-start sequence")


class CaseGround:
    """The ground of the nests that move, in a run from forcing files, where one smoothed field has to give it.

    Such a run builds a nest's ground anew at every place it moves to.  Two places then have the same heights on the ground
    they share, as long as nothing is smoothed.

    THE BREAKAGE THIS PREVENTS: over ground steeper than a forecast runs on, each place was smoothed for itself.  The run
    was refused at its start, with the advice to prepare it with an option this command does not have, or it stopped at the
    first move that touched such ground.

    Such a run takes the ground a preparation would have sealed for it: one corridor over everything the nest can reach,
    smoothed once.  Where the run was refused, the corridor is built at its start and the nests start on it.  Where it
    started, the corridor is built at the first move that would have stopped it, on the ground the nest stands on, which
    stays as it is.  Until then, and in every other run, nothing differs.

    ``record`` says for every such nest how its ground came about.  A checkpoint carries it, so a run that is carried on
    has the same ground again, whether or not the earlier run's folder is still there.
    """

    def __init__(self, data, outdir, header: Mapping[str, object] | None = None):
        self.data = data
        self.home = Path(outdir) / CASE_GROUND_FOLDER
        self.earlier = dict((header or {}).get(CASE_GROUND_HEADER) or {})
        config = (header or {}).get("config") or {}
        #: How long the run was to be that this one carries on.
        self.earlier_seconds = (float(config["run_seconds"])
                                if config.get("run_seconds") is not None else None)
        #: The tree, once it is built, and whether a checkpoint is putting its nests back.
        self.model, self.restoring = None, False
        self.corridors: dict[int, ChildStaticsCorridor] = {}
        #: The terrain of the corridors the run's start reads in place of the geography's.
        self.read: dict[int, np.ndarray] = {}
        self._rows: dict[int, dict[str, object]] = {}
        self._sealed: dict[int, Mapping[str, object]] = {}
        #: Where each nest stands that has no corridor, and how the ground there was built.
        self._stands: dict[int, dict[str, object]] = {}

    @property
    def record(self) -> dict[str, dict[str, object]]:
        rows = {gid: {"starts_on": "footprint", "held": held, "run_seconds": []}
                for gid, held in self._stands.items() if held["smoothed"]}
        return {f"d{gid:02d}": row for gid, row in sorted({**rows, **self._rows}.items())}

    # -- the start of the run --------------------------------------------------

    def settle(self, exp, grids, terrain: dict[int, np.ndarray],
               reach: dict[int, np.ndarray], smoothed: Mapping[int, Mapping[str, object]]) -> tuple[int, ...]:
        """Build what this run needs at its start, or nothing.

        ``terrain`` is every nest's ground at its declared place and ``reach`` the ground a moving nest can come to,
        both as the geography gives them; ``smoothed`` has the receipt of each nest's ground the high-resolution
        overlay smoothed already.  Returns the nests whose ground in both is now the corridor's.  A nest of a run that
        started before is not always among them: that run read the ground as the geography gives it.
        """
        from gpuwm.experiment import dormant_domain_ids
        from gpuwm.static.corridor import _declared_crop, corridor_grid, relocating_subtree_grid_ids
        from gpuwm.static.terrain_autosmooth import is_refused, measured_slope_limit, smooth_to_limit

        self.exp, self.grids = exp, {int(dc.grid_id): grid for dc, grid in zip(exp.domains, grids)}
        self._child = {int(dc.grid_id): dc for dc in exp.domains}
        nests = [gid for gid in relocating_subtree_grid_ids(exp) if int(self._child[gid].parent_id) != 0]
        plans = {gid: planned_corridor(exp, self._child[gid]).geometry for gid in nests}
        self._frame = {gid: int(plan["frame_grid_id"]) for gid, plan in plans.items()}
        self._reference = {gid: tuple(int(v) for v in plan["reference_origin_child_cells"])
                           for gid, plan in plans.items()}
        dormant = {int(gid) for gid in dormant_domain_ids(exp)}
        given_levels = bool(exp.vertical.eta_levels)

        def needs_smoothing(gid):
            run = self._child[gid].run
            if gid in smoothed:
                return float(smoothed[gid]["slope_before"]) >= measured_slope_limit(self.grids[gid], run)[0]
            return smooth_to_limit(terrain[gid], self.grids[gid], domain_id=gid, run=run)[1] is not None

        steep = {gid for gid in nests if (given_levels or gid not in dormant) and needs_smoothing(gid)}
        # What was refused before: such ground anywhere a nest can come to, and a nest that starts on it where the levels
        # are given.
        refused = (given_levels and bool(steep)) or any(
            is_refused(field, corridor_grid(self.grids[gid], plans[gid]), domain_id=gid)
            for gid, field in reach.items())
        for gid in nests:
            row = self.earlier.get(f"d{gid:02d}")
            self._stands[gid] = {"built": "start", "at": list(self._reference[gid]),
                                 "smoothed": gid in steep and gid not in dormant}
            if row is not None and row.get("held"):
                self._stands[gid] = dict(row["held"])
            if not refused and not (row and row["run_seconds"]):
                continue
            if row is None:
                row = {"starts_on": "corridor", "run_seconds": []}
                if self.earlier_seconds is not None:
                    # The earlier run was not refused: its nests stand on the ground as the geography gives it.
                    row = {"starts_on": "reach", "reach_seconds": self.earlier_seconds, "run_seconds": []}
            corridor = self._build(gid, row)
            if refused or row["starts_on"] != "footprint":
                terrain[gid] = _declared_crop(corridor, self._child[gid])["HGT_M"]
                self.read[gid] = corridor.fields["HGT_M"]
                if gid in reach:
                    reach[gid] = self.read[gid]
        return tuple(self.read)

    def catalog(self, catalog, *births):
        """``catalog``, from which the nests that start on a corridor take their ground.

        ``births`` are the placed configurations of nests that start during the run; without them it is every nest the
        tree is built with.
        """
        from gpuwm.experiment import dormant_domain_ids
        from gpuwm.static.corridor import CorridorBirth, catalog_with_corridor_births

        late = {int(gid) for gid in dormant_domain_ids(self.exp)}
        nests = births or [self._child[gid] for gid, row in self._rows.items()
                           if row["starts_on"] == "corridor" or (row["starts_on"] == "reach" and gid in late)]
        return catalog_with_corridor_births(catalog, {
            int(child.grid_id): CorridorBirth(
                grid_id=int(child.grid_id), fields=self.crop(child),
                cache_sha256=self.corridors[int(child.grid_id)].cache_sha256,
                terrain_autosmooth=self._sealed[int(child.grid_id)].get("terrain_autosmooth"))
            for child in nests if int(child.grid_id) in self.corridors})

    # -- during the run --------------------------------------------------------

    def _live(self, child) -> dict[int, object]:
        """Every nest's configuration as it stands now, with ``child`` where it is being put."""
        nodes = () if self.model is None else self.model.walk_parent_first()
        return {**self._child, **{int(node.cfg.grid_id): node.cfg for node in nodes}, int(child.grid_id): child}

    def _origin(self, child) -> tuple[int, int]:
        from gpuwm.static.corridor import origin_in_frame_cells

        gid = int(child.grid_id)
        return origin_in_frame_cells(self._live(child), gid, self._frame[gid])

    def crop(self, child) -> dict[str, np.ndarray]:
        """A nest's ground out of its corridor, at ``child``'s placement in the tree as it stands."""
        return self.corridors[int(child.grid_id)].crop_at(*self._origin(child))

    def label(self, gid: int) -> str:
        return f"statics-corridor d{gid:02d} (built by this run) sha256:{self.corridors[gid].cache_sha256[:12]}"

    def born(self, child, fields, *, built: str) -> None:
        """A nest was born at ``child``'s placement on ``fields``, which it took from no corridor."""
        from gpuwm.static.corridor import ancestor_chain
        from gpuwm.static.terrain_autosmooth import receipt_of

        gid = int(child.grid_id)
        if gid not in self._stands or gid in self.corridors:
            return
        live, at = self._live(child), list(self._origin(child))
        if self._stands[gid].get("born") and self._stands[gid]["at"] == at:
            return              # a checkpoint puts it back where the run had it
        root = int(self.exp.domains[0].grid_id)
        self._stands[gid] = {
            "built": built, "at": at, "smoothed": receipt_of(fields) is not None,
            "born": {f"d{int(dc.grid_id):02d}": [int(dc.i_parent_start), int(dc.j_parent_start)]
                     for dc in ancestor_chain(live, gid, root)}}

    def footprint(self, child, build):
        """The ground of a nest that is put at ``child``'s placement: ``build()``, or the corridor's.

        Returns what ``build`` (:func:`gpuwm.ingest.relocation_init._build_footprint_statics`) returns, or ``None``
        where :meth:`crop` has it.
        """
        from gpuwm.static.terrain_autosmooth import receipt_of

        gid = int(child.grid_id)
        if gid in self.corridors:
            return None
        if gid not in self._stands:
            return build()
        at, held = self._origin(child), self._stands[gid]
        if held["smoothed"] and at == tuple(held["at"]):
            return self._as_built(gid, held)
        if not (self.restoring or self.model.node(gid)._started):
            return build()
        run = self._child[gid].run
        apart = abs(at[0] - held["at"][0]) >= int(run.nx) or abs(at[1] - held["at"][1]) >= int(run.ny)
        alone = self.restoring or apart
        if alone or not held["smoothed"]:
            built = build()
            smoothed = receipt_of(built[0]) is not None
            if alone or not smoothed:
                # No ground is shared that is smoothed on one side only.
                self._stands[gid] = {**{key: held[key] for key in ("born",) if key in held},
                                     "built": "move", "at": list(at), "smoothed": smoothed}
                return built
        self._build(gid, {"starts_on": "footprint", "held": held, "run_seconds": []})
        return None

    # -- the corridor ----------------------------------------------------------

    def _build(self, gid: int, row) -> ChildStaticsCorridor:
        """One nest's corridor, step by step as its earlier runs had it."""
        from dataclasses import replace

        from gpuwm import runtime

        exp, child = self.exp, self._child[gid]
        catalog = (runtime._runtime_input_catalog(self.data) if self.model is None
                   else self.model._input_catalog)
        geography = case_geography(exp, catalog, geog_root=self.data.geog_root)
        seconds = [float(value) for value in row["run_seconds"]]

        def geometry(length):
            return planned_corridor(replace(exp, run_seconds=length), child).geometry

        now = float(exp.run_seconds)
        if not seconds or (now > max(seconds) and geometry_window(geometry(now))
                           != geometry_window(geometry(seconds[-1]))):
            seconds.append(now)
        held = None
        if row["starts_on"] == "footprint":
            held = HeldGround(self._as_built(gid, row["held"], catalog)[0],
                              (*(int(v) for v in row["held"]["at"]), int(child.run.nx), int(child.run.ny)))
        elif row["starts_on"] == "reach":
            from gpuwm.ingest.relocation_init import _build_footprint_statics
            from gpuwm.static.corridor import corridor_grid

            before = geometry(float(row["reach_seconds"]))
            held = HeldGround(_build_footprint_statics(corridor_grid(self.grids[gid], before), catalog, child)[0],
                              geometry_window(before))
        for length in seconds:
            corridor, path = corridors_at_start(
                exp=replace(exp, run_seconds=length), grids=[self.grids[int(dc.grid_id)] for dc in exp.domains],
                grid_ids=(gid,), geography=geography, static_highres=getattr(catalog, "static_highres", None),
                held={} if held is None else {gid: held}, home=self.home,
                reason=("moves over ground steeper than a forecast runs on, and that ground is smoothed once for all "
                        "the nest can reach"))[gid]
            held = HeldGround.of_corridor(corridor)
        sealed = json.loads((path.parent / STATICS_CORRIDOR_RECEIPT).read_text(encoding="utf-8"))
        self._sealed[gid] = sealed["domains"][f"d{gid:02d}"]
        self._rows[gid] = {**row, "run_seconds": seconds}
        self.corridors[gid] = corridor
        return corridor

    def _as_built(self, gid: int, held, catalog=None):
        """The ground a nest stands on, built once more the way it was."""
        from gpuwm.ingest.relocation_init import _build_footprint_statics
        from gpuwm.static.terrain_autosmooth import prepare_fields

        if catalog is None:
            catalog = self.model._input_catalog
        child, grid = self._child[gid], self._grid_of(gid, held)
        if held["built"] == "birth":
            return _build_footprint_statics(grid, catalog, child, case_date=self.exp.start_time)
        if held["built"] == "move":
            return _build_footprint_statics(grid, catalog, child)
        fields, *rest = _build_footprint_statics(grid, catalog, child, run=child.run)
        return (prepare_fields(fields, grid, domain_id=gid, run=child.run, announce=None), *rest)

    def _grid_of(self, gid: int, held):
        """The grid a nest stands on, from its birth's or its declared one by the way the run came to it."""
        from dataclasses import replace

        from gpuwm.ingest.nest_init import _child_grid_from_parent
        from gpuwm.static.corridor import origin_in_frame_cells

        grid, start = self.grids[gid], self._reference[gid]
        if held.get("born"):
            placed = {**self._child, **{int(label[1:]): replace(
                self._child[int(label[1:])], i_parent_start=int(i), j_parent_start=int(j))
                for label, (i, j) in held["born"].items()}}
            parent, root = int(self._child[gid].parent_id), int(self.exp.domains[0].grid_id)
            above = self.grids[parent]
            if parent != root:
                now, declared = (origin_in_frame_cells(live, parent, root) for live in (placed, self._child))
                above = above.translated(now[0] - declared[0], now[1] - declared[1])
            grid = _child_grid_from_parent(placed[gid], parent, above)
            start = origin_in_frame_cells(placed, gid, self._frame[gid])
        return grid.translated(int(held["at"][0]) - start[0], int(held["at"][1]) - start[1])


def case_ground_of(model) -> CaseGround | None:
    """The :class:`CaseGround` of a run from forcing files whose nests move, or ``None``."""
    return getattr(model, "_case_ground", None)


@contextmanager
def put_back(model):
    """While a checkpoint puts a nest back where it was: its ground there is the one it had, not the end of a move."""
    ground = case_ground_of(model)
    if ground is None:
        yield
        return
    ground.restoring = True
    try:
        yield
    finally:
        ground.restoring = False


def catalog_for_a_late_nest(model, node):
    """The run's catalog for a nest that starts during the run, with its ground where the nest has a corridor."""
    ground = case_ground_of(model)
    return model._input_catalog if ground is None else ground.catalog(model._input_catalog, node.cfg)


def a_late_nest_started(model, node, initialized) -> None:
    ground = case_ground_of(model)
    if ground is not None:
        ground.born(node.cfg, initialized.static_fields, built="start")


def sealed_static_highres(source_identity: Mapping[str, object], exp,
                          experiment_config: Path):
    """The ``[static.highres]`` carrier the tree's own ground was built with."""

    from gpuwm.static.highres_production import (load_static_highres,
                                                 parse_sealed_static_highres)

    for holder in (source_identity, source_identity.get("root_preparation") or {}):
        if "static_highres" in holder:
            return parse_sealed_static_highres(
                holder["static_highres"], source="sealed prepared tree",
                base_dir=Path(experiment_config).resolve().parent,
                run_config=exp.root.run)
    return load_static_highres(experiment_config)


__all__ = ["CASE_GROUND_HEADER", "CaseGround", "RunGeography", "case_geography",
           "a_late_nest_started", "case_ground_of", "catalog_for_a_late_nest",
           "corridors_at_start", "put_back", "find_geography",
           "recorded_static_catalog", "sealed_static_highres"]
