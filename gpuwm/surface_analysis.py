"""Prescribed SST and ice: source selection and CUDA driver orchestration.

Run ``rw_netcdf surface SPEC.json OUTPUT_DIR`` before the forecast. Sources,
packing, coordinates and bounded remapping are owned by that Rust command.
The resulting manifest is the only runtime input. No Python decode or regrid.
"""
from __future__ import annotations
from bisect import bisect_right
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np

SOURCE_TABLE = Path(__file__).with_name("data") / "surface_analyses.json"


def _instant(value):
    value = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.timestamp()


def selected_records(records, instant):
    """One latest non-future record per target and geographic ownership mask."""
    groups = {}
    for row in records:
        groups.setdefault((row["target"], row["mask"]), []).append(row)
    selected = []
    for key, rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r: _instant(r["valid_time"]))
        times = [_instant(row["valid_time"]) for row in rows]
        if len(times) != len(set(times)):
            raise ValueError(f"duplicate surface analysis time for {key}; source precedence is ambiguous")
        index = bisect_right(times, instant) - 1
        if index < 0:
            raise ValueError(f"surface analysis {key} starts after the model time; using it would read future data")
        row = rows[index]
        interval = row["interval_seconds"]
        if type(interval) is not int or interval <= 0:
            raise ValueError("surface analysis interval must be a positive integer")
        if instant - times[index] >= interval:
            raise ValueError(f"surface analysis {key} expired at its next scheduled update; holding it would use stale SST or ice")
        selected.append(row)
    return selected


def _series_identity(document):
    """A growing series' identity: its whole document but the records."""
    stable = {key: value for key, value in document.items() if key != "records"}
    return hashlib.sha256(json.dumps(stable, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _read_plane(root, row, shape):
    path = (root / row["filename"]).resolve()
    if path.parent != root.resolve():
        raise ValueError("surface plane escapes its manifest directory")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"surface analysis plane changed: {path.name}")
    if len(data) != int(np.prod(shape)) * 4:
        raise ValueError(f"surface analysis plane has wrong byte count: {path.name}")
    # Transport of Rust's decoded f32 plane, without a numerical transform.
    return np.frombuffer(data, dtype="<f4").reshape(shape)


class SurfaceAnalysis:
    """The records of one domain.  ``whole=False``: the domain comes up in parts, which load their own cut of each
    record (gpuwm/core/sea_windows.py); its planes stay on the host and are read when they are due."""

    def __init__(self, manifest, *, shape, start_time, cfg, latitude=None, longitude=None, whole=True):
        if start_time is None:
            raise ValueError("SST cycling needs an absolute model start time to select the correct analysis")
        self.path = Path(manifest).resolve()
        raw = self.path.read_bytes()
        self.raw_sha256 = hashlib.sha256(raw).hexdigest()
        self.document = json.loads(raw.decode("utf-8"))
        # A series written while the forecast runs (gpuwm/surface_series.py)
        # declares its whole ``schedule`` up front and grows its records; it
        # is identified by everything but the records, so a run resumed from
        # a checkpoint binds the same identity from the finished manifest.
        # Every plane is still checked against its record's sha256 on read.
        self.growing = "schedule" in self.document
        self.sha256 = (_series_identity(self.document) if self.growing else self.raw_sha256)
        if self.document.get("schema") != "gpuwm-surface-analysis-v1" or self.document.get("time_policy") != "hold-latest-no-lookahead":
            raise ValueError("SST cycling needs a Rust surface-analysis v1 manifest")
        if list(shape) != self.document.get("shape"):
            raise ValueError("surface analysis grid shape differs from the model; remap the analysis with Rust before launch")
        if latitude is None or longitude is None:
            raise ValueError("SST cycling needs model latitude and longitude to prevent applying an analysis from another grid")
        def host(value):
            if hasattr(value, "get"):
                value = value.get()
            return np.asarray(value, dtype="<f4").tobytes()
        coordinates = hashlib.sha256(host(latitude) + host(longitude)).hexdigest()
        if coordinates != self.document.get("coordinates_sha256"):
            raise ValueError("surface analysis coordinates differ from the model; a same-shaped grid is not the same location")
        self.shape = tuple(shape)
        self.start = _instant(start_time)
        self.cfg = cfg
        self.records = self.document["records"]
        if not self.records or not any(r["target"] == "SST" for r in self.records):
            raise ValueError("sst_update=1 needs at least one SST record; an ice-only stream cannot update water temperature")
        for row in self.records:
            self._check_row(row)
        # A nest that starts later than the run has a stream from its own start on; its clock counts from the run's.
        first = self.document.get("domain_start")
        selected_records(self.records, self.start if first is None else max(self.start, _instant(first)))
        self.water = _read_plane(self.path.parent, self.document["water"], self.shape)
        self.lake = _read_plane(self.path.parent, self.document["lake"], self.shape)
        if not np.isin(self.water, (0, 1)).all() or not np.isin(self.lake, (0, 1)).all():
            raise ValueError("surface ownership masks must be binary")
        categories = self.document.get("surface_categories", {})
        if any(r["target"] == "SEAICE" for r in self.records) and not all(
                type(categories.get(k)) in (int, float) and categories[k] > 0
                and int(categories[k]) == categories[k] for k in ("water", "ice")):
            raise ValueError("sea-ice updates require the grid's ISWATER and ISICE category identities")
        self.categories = categories
        self._begin(whole)
        for row in self.records:
            self._pin(row)

    def _begin(self, whole):
        self.whole = whole
        self.held = {}
        self.events = []
        # Pinned transport buffers are prepared before stepping. The Rust
        # producer owns decode, units, masking and range validation. Runtime
        # copies and column launches share a CUDA stream, without host reads.
        self.planes = {}
        self.asked = None
        self.next_update = self.start
        if whole:
            import cupy as cp
            self.device = (cp.asarray(self.water), cp.asarray(self.lake))
            self.uploaded = cp.empty(self.shape, dtype=cp.float32)

    def _check_row(self, row):
        if row["target"] not in ("SST", "SEAICE", "VEGFRA", "ALBBCK") or row["mask"] not in ("water", "ocean", "lake", "all"):
            raise ValueError("surface analysis has an unknown target or ownership mask")
        if self.growing and {"valid_time": row["valid_time"], "interval_seconds": row["interval_seconds"]} not in self.document["schedule"]:
            raise ValueError("surface analysis series record is off its declared schedule")

    def _made(self, row):
        """One record's plane."""
        from gpuwm.surface_series import least_ice
        plane = _read_plane(self.path.parent, row, self.shape)
        return least_ice(plane, self.document, self.cfg) if row["target"] == "SEAICE" else plane

    def _pin(self, row):
        if not self.whole:
            return
        import cupy as cp
        data = self._made(row)
        memory = cp.cuda.alloc_pinned_memory(data.nbytes)
        host = np.frombuffer(memory, dtype="<f4", count=data.size).reshape(self.shape)
        np.copyto(host, data)
        self.planes[row["filename"]] = (memory, host)

    def plane(self, row):
        """The whole domain's plane of one record on the host."""
        kept = self.planes.get(row["filename"])
        if kept is None:
            # A domain in parts holds the last few it was asked for: a day of hourly planes of a large one is gigabytes.
            for old in list(self.planes)[:-3]:
                del self.planes[old]
            kept = self.planes[row["filename"]] = (None, self._made(row))
        return kept[1]

    def host_planes(self, row):
        """What a part of the domain cuts its share of a record from: whole planes on the host."""
        return (self.plane(row),)

    def on_card(self, row, planes, fields, masks):
        """The record's values for one part, from its cuts of :meth:`host_planes`."""
        return planes[0]

    def _identify(self, document):
        """The identity this stream has with ``document`` as its series."""
        return _series_identity(document)

    def continues(self, identity):
        """Whether ``identity``, from a checkpoint, is this series written for a shorter run.

        THE BREAKAGE THIS PREVENTS: ``gpuwm resume --hours N`` prepares the added forcing times and writes the series
        again with a longer schedule.  The schedule is part of a series' identity, so every GFS or ERA5 run past a
        day was refused as another physics setup when it was run longer.
        """
        schedule = self.document.get("schedule", [])
        for count in range(len(schedule) - 1, 0, -1):
            # A run's last time holds for as long as the one before it (gpuwm/surface_series.py).
            shorter = [*schedule[:count - 1],
                       {**schedule[count - 1], "interval_seconds": schedule[max(count - 2, 0)]["interval_seconds"]}]
            if self._identify({**self.document, "schedule": shorter}) == identity:
                return True
        return False

    def refresh(self):
        """A growing series: take the records written since the last read.

        THE BREAKAGE THIS NAMES: a forecast that starts while its preparation
        still builds later forcing times bound the series as it stood at the
        start and stopped one forcing interval later ("expired at its next
        scheduled update").  A record once published never changes.
        """
        if not self.growing:
            return
        raw = self.path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest == self.raw_sha256:
            return
        document = json.loads(raw.decode("utf-8"))
        if _series_identity(document) != self.sha256:
            raise ValueError("surface analysis series changed its grid, masks or schedule during the run")
        known = {row["filename"]: row for row in self.records}
        for row in document["records"]:
            if row["filename"] in known:
                if known[row["filename"]] != row:
                    raise ValueError("surface analysis series rewrote a record it had published")
                continue
            self._check_row(row)
            self._pin(row)
        self.records = document["records"]
        self.document = document
        self.raw_sha256 = digest

    #: An ensemble member's own sea temperature offset (one float32 on the card), None outside an ensemble.
    member_offset = None

    def carry_member_offset(self, offset):
        """Keep a member's sea temperature offset on every record, not only on its start.

        A record replaces the whole field, so an offset put on the start alone
        was gone at the first step and every member ran over the same sea.
        """
        self.member_offset = offset
        if not self.restored:
            self.held.clear()

    #: Whether ``held`` came with a checkpoint, whose fields have the member's offset already.
    restored = False

    def held_records(self):
        """``{"SST water": valid time, ...}``: the records the fields hold, as a checkpoint states them."""
        return {f"{target} {mask}": when for (target, mask), when in sorted(self.held.items())}

    def goes_on_with(self, records, elapsed_seconds):
        """The fields are a checkpoint's from this time and hold these records (:meth:`held_records`) already.

        THE BREAKAGE THIS PREVENTS: a run that went on loaded the current record a second time.  Under a share of ice
        the land model keeps the water no warmer than its ice allows and no colder than it can freeze, so the
        temperature there jumped back to the record's, and the run left the words of the one that never stopped.
        """
        if self.asked is not None and self.start + float(elapsed_seconds) >= self.asked:
            return
        if not isinstance(records, dict):       # checkpoints of the first form name the files of the records
            times = {row["filename"]: row["valid_time"] for row in self.records}
            records = {f"{target} {mask}": times.get(name, name) for target, mask, name in records}
        self.asked, self.next_update, self.restored = None, self.start, True
        self.held = {tuple(name.split(" ")): when for name, when in records.items()}

    def due(self, elapsed_seconds):
        """The records the step at ``elapsed_seconds`` loads, in their order."""
        instant = self.start + float(elapsed_seconds)
        if self.asked is not None and instant < self.asked:
            # The run went back to an earlier step: it loads that time's record again, as a resumed run does.
            self.held.clear()
            self.next_update = self.start
        self.asked = instant
        if instant < self.next_update:
            return []
        self.refresh()
        try:
            selected = selected_records(self.records, instant)
        except ValueError as error:
            if not self.growing:
                raise
            raise ValueError(
                f"{error}: the series in {self.path.parent} holds no record for this time; its "
                "preparation stopped before writing it") from error
        selected.sort(key=lambda row: row["target"] != "SST")
        if self.member_offset is not None:
            # The offset belongs on open water without ice, as at the start: this time's ice goes in
            # first, and water the ice left takes its temperature again.
            selected.reverse()
            if any(self.held.get((row["target"], row["mask"])) != row["valid_time"] for row in selected):
                self.held.clear()
        loads = []
        for row in selected:
            for other in selected:
                if other is not row and other["target"] == row["target"] and (
                        "all" in (other["mask"], row["mask"]) or
                        "water" in (other["mask"], row["mask"])):
                    raise ValueError("overlapping surface source ownership")
            key = (row["target"], row["mask"])
            if self.held.get(key) == row["valid_time"]:
                continue
            loads.append(row)
            self.held[key] = row["valid_time"]
            self.events.append({"elapsed_seconds": float(elapsed_seconds),
                                "manifest_sha256": self.sha256, **row})
        deadlines = [_instant(row["valid_time"]) + row["interval_seconds"] for row in selected]
        deadlines.extend(_instant(row["valid_time"]) for row in self.records
                         if _instant(row["valid_time"]) > instant)
        self.next_update = min(deadlines)
        return loads

    def advance(self, fields, elapsed_seconds):
        import cupy as cp
        for row in self.due(elapsed_seconds):
            self.uploaded.set(self.plane(row), stream=cp.cuda.get_current_stream())
            load_record(row, self.uploaded, self.device, fields, self.cfg, self.member_offset)
        follow_records(fields, self.cfg, self.categories)


def load_record(row, plane, masks, fields, cfg, offset=None):
    """One record into its field, on the columns its mask names.  ``plane`` and ``masks`` (water, lake) lie on the card."""
    import cupy as cp
    from gpuwm.core.kernels import get_kernel
    n = int(plane.size)
    if offset is not None and row["target"] == "SST":
        open_water = (masks[0] > .5) & (masks[1] < .5) & (fields["xice"] == 0)
        plane[...] = cp.where(open_water, plane + offset, plane)
    target = {"SST": "sst", "SEAICE": "xice", "VEGFRA": "vegfra", "ALBBCK": "albbck"}[row["target"]]
    before = fields["xice"].copy() if target == "xice" and "ice_volume" in fields else None
    get_kernel("surface_analysis", "load_surface_field")(
        ((n+255)//256,), (256,),
        (plane, *masks, fields[target],
         np.int32({"water": 0, "ocean": 1, "lake": 2, "all": 3}[row["mask"]]), np.int32(n)))
    if before is not None:
        from gpuwm.ocean.seaice import follow_analysis
        follow_analysis(fields, before, cfg)


def follow_records(fields, cfg, categories):
    """WRF's column update of the surface for the sea temperature and ice as they now stand, at every step."""
    names = ("sst", "lakemask", "xice", "xicem", "xice_save", "xland", "ivgtyp", "isltyp", "vegfra",
             "tmn", "albedo", "albbck", "emiss", "embck")
    tail = ("tsk", "tsk_save", "snow", "snowc", "snowh", "tslb", "smois", "sh2o")
    if "albsol" in fields:
        _follow_with_the_sun_angle_albedo(fields, cfg, categories, names, tail)
    _update_columns([fields[k] for k in names], fields.get("albsi", fields["albbck"]), [fields[k] for k in tail],
                    cfg, categories, int(fields["tslb"].shape[0]))


def _follow_with_the_sun_angle_albedo(fields, cfg, categories, names, tail):
    """The same ice in ``albsol`` and ``albbcksol``, the albedo that radiation and the land model read under alb_sol = 1.

    THE BREAKAGE THIS PREVENTS: they are made at radiation calls, and between two of them the update changed ``albedo``
    alone. Where a new record held less ice, RUC took the new share out of an albedo mixed with the old one, an ice
    albedo above 1, and the run stopped with "RUC CUDA snow preparation alb must be below 1"; new ice was as dark as
    water until the next radiation call.

    Runs before the update itself, which moves on the share of the step before. The kernel works on one column alone, so
    what it writes beside the two albedos goes into planes nobody reads.
    """
    import cupy as cp
    unread = cp.empty(fields["tsk"].shape, cp.float32)
    given = dict.fromkeys((*names, *tail), unread)
    given.update({name: fields[name] for name in ("sst", "lakemask", "xice")})     # not written, or with what follows too
    given.update({name: fields[name].copy() for name in ("xicem", "xland")})       # written, and read before
    given.update(albedo=fields["albsol"], albbck=fields["albbcksol"],
                 ivgtyp=unread.view(cp.int32), isltyp=unread.view(cp.int32))
    _update_columns([given[k] for k in names], fields.get("albsi", fields["albbck"]), [given[k] for k in tail],
                    cfg, categories, 0)


def _update_columns(fields, ice_albedo, ground, cfg, categories, soil_levels):
    from gpuwm.core.kernels import get_kernel
    n = int(fields[0].size)
    get_kernel("surface_analysis", "surface_update_column")(
        ((n+255)//256,), (256,),
        (*fields, ice_albedo, *ground, np.int32(cfg.sf_lake_physics),
         np.int32(cfg.fractional_seaice),
         np.int32(categories.get("water") or 1), np.int32(categories.get("ice") or 1),
         np.int32(getattr(cfg, "seaice_albedo_opt", 0)), np.float32(cfg.seaice_albedo_default),
         np.int32(soil_levels), np.int32(n)))


def open_series(manifest, *, shape, start_time, cfg, latitude, longitude, start_sst, start_xice, whole=True):
    """The records ``manifest`` names: the domain's own, or the outer domain's as a nest follows them."""
    schema = json.loads(Path(manifest).read_text(encoding="utf-8")).get("schema")
    if schema == "gpuwm-surface-nest-v1":
        # A nest following the outer domain's series (gpuwm/surface_series.py),
        # from its own start sea temperature and ice.
        from gpuwm.surface_series import nested_series
        return nested_series(
            manifest, shape=shape, start_time=start_time, cfg=cfg, latitude=latitude, longitude=longitude,
            start_sst=start_sst, start_xice=start_xice, whole=whole)
    return SurfaceAnalysis(manifest, shape=shape, start_time=start_time, cfg=cfg,
                           latitude=latitude, longitude=longitude, whole=whole)


def bind_surface_analysis(driver, cfg, start_time, latitude=None, longitude=None):
    if not cfg.sst_update:
        return
    from gpuwm.core import sea_windows
    if sea_windows.bound() is not None:
        sea_windows.bind_part(driver, cfg, start_time, latitude, longitude)
        return
    if not cfg.surface_analysis:
        raise ValueError("sst_update=1 needs surface_analysis pointing to a Rust-prepared manifest; without a source stream the run would hold its initial SST")
    # RUC mosaic_lu/mosaic_soil mix parameter tables. They do not create
    # separate prognostic surface temperatures (core/ruc_mosaic.py).
    # The common WRF SST update therefore consumes the same grid carriers.
    driver.surface_analysis = open_series(
        cfg.surface_analysis, shape=driver.fields["tsk"].shape, start_time=start_time, cfg=cfg,
        latitude=latitude, longitude=longitude, start_sst=driver.fields["sst"], start_xice=driver.fields["xice"])
    own_lakes(driver, cfg, driver.surface_analysis.device[1])


def own_lakes(driver, cfg, lake):
    """The driver's lake mask, widened by the columns the records call a lake (a plane on the card)."""
    import cupy as cp
    if cfg.sf_lake_physics:
        new_lakes = (lake > .5) & (driver.fields["lakemask"] < .5)
        if bool(cp.any(new_lakes).item()):
            raise ValueError("surface analysis declares lake columns without initialized lake model state")
    else:
        driver.fields["lakemask"][...] = cp.maximum(driver.fields["lakemask"], lake)


def prepare_analysis(grid, inputs, output, *, table=SOURCE_TABLE, interval_seconds=None, domain_start=None):
    """Prepare table rows through the existing Rust binary, returning its manifest.

    ``domain_start`` is the start of a nest that starts later than the run: the manifest names it, and the stream has to
    hold from there on, not from the run's start.
    """
    import subprocess
    from gpuwm.netcdf_bridge import resolve_netcdf_bin
    from gpuwm.prep_output import run_tool
    output = Path(output).resolve()
    binary = resolve_netcdf_bin()
    abi = run_tool([str(binary), "--abi"], text=True).stdout
    if "surface_analysis_v4" not in abi:
        from gpuwm.netcdf_bridge import netcdf_remedy
        raise RuntimeError("the installed Rust reader predates revision 4 surface ownership; it cannot verify grid-aligned auxiliary inputs without coordinates and could apply forcing to the wrong grid. Rebuild the reader before preparing this SST stream.\n" + netcdf_remedy())
    spec = output.with_suffix(".spec.json")
    if spec.exists():
        raise ValueError(f"surface spec already exists: {spec}")
    document = {"grid": str(Path(grid).resolve()), "table": str(Path(table).resolve()),
                "inputs": [{"source": source, "path": str(Path(path).resolve()),
                            **({"interval_seconds": int(interval_seconds)} if interval_seconds is not None else {})}
                           for source, path in inputs]}
    spec.write_text(json.dumps(document, indent=2), encoding="utf-8")
    subprocess.run([str(binary), "surface", str(spec), str(output)], check=True)
    manifest = output / "manifest.json"
    if domain_start is not None:
        prepared = json.loads(manifest.read_text(encoding="utf-8"))
        manifest.write_text(json.dumps({**prepared, "domain_start": domain_start.isoformat()}, indent=2) + "\n",
                            encoding="utf-8")
    return manifest


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Prepare SST, lake temperature and ice with metadata rows and Rust")
    parser.add_argument("--grid", type=Path, required=True, help="destination wrfinput or geographic grid NetCDF")
    parser.add_argument("--input", action="append", required=True, help="source-row=local-NetCDF, repeat for each source time")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--table", type=Path, default=SOURCE_TABLE)
    args = parser.parse_args(argv)
    inputs = []
    for text in args.input:
        source, separator, path = text.partition("=")
        if not separator or not source or not path:
            parser.error("--input must be source-row=local-NetCDF")
        inputs.append((source, path))
    print(prepare_analysis(args.grid, inputs, args.out, table=args.table))


if __name__ == "__main__":
    main()


def produce_wrflowinp(inputs, output, *, surface_physics=2):
    """WRF stream 4, produced by the shared rw-wps Rust implementation."""
    from gpuwm.netcdf_bridge import resolve_netcdf_bin
    from gpuwm.prep_output import run_tool
    binary = resolve_netcdf_bin()
    abi = run_tool([str(binary), "--abi"], text=True).stdout
    if "wrflowinp_v1" not in abi:
        raise RuntimeError("rebuild rw-netcdf with the rw-wps stream-4 producer")
    result = run_tool([str(binary), "wrflowinp", "--sf-surface-physics", str(surface_physics), str(output), *map(str, inputs)],
                      about=Path(output).name, text=True)
    return json.loads(result.stdout)


def wrflowinp_parser():
    """The options of ``rw-wps wrflowinp``."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="rw-wps wrflowinp",
        description="Write WRF's wrflowinp_dNN (SST, sea ice, vegetation, albedo) from met_em files.")
    parser.add_argument("--input", action="append", required=True, type=Path, metavar="MET_EM",
                        help="met_em file of one time; repeat for each time, earliest first")
    parser.add_argument("--output", required=True, type=Path, metavar="FILE",
                        help="wrflowinp file to write")
    parser.add_argument("--sf-surface-physics", type=int, default=2, metavar="N",
                        help="the run's sf_surface_physics (default 2, Noah)")
    return parser


def wrflowinp_main(argv=None) -> int:
    """``rw-wps wrflowinp``: write WRF's stream 4 file from met_em files."""
    import sys

    parser = wrflowinp_parser()
    args = parser.parse_args(argv)
    missing = [str(path) for path in args.input if not path.is_file()]
    if missing:
        parser.error("no such file: " + ", ".join(missing))
    from gpuwm.prep_output import ToolFailed
    try:
        receipt = produce_wrflowinp(args.input, args.output,
                                    surface_physics=args.sf_surface_physics)
    except (ToolFailed, RuntimeError, ValueError, OSError) as error:
        print(f"rw-wps wrflowinp: error: {error}", file=sys.stderr)
        return 70
    print(json.dumps(receipt, indent=2))
    return 0
