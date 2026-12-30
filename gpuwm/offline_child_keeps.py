"""What a downscaled child keeps of its parent's settings beside the forecast itself.

A child takes its parent's settings over. Some of them need something the
offline child has to make for itself: the sea temperature and ice that change
during the run (``sst_update``), the station files (``tslist``), the files on
pressure and height levels (``p_lev_diags``, ``z_lev_diags``) and those of
means and extremes (``mean_diag``, ``diurnal_diag``, ``auxhist3_interval``).
The sea comes from the parent's own history frames; the files are written by
the same code as in ``gpuwm run``, into the child's folder. Where one of them
cannot be kept, :func:`kept_settings` turns it off and says why.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from gpuwm.io.side_files import writes_levels, writes_means, writes_stations

SEA_FIELDS = ("SST", "LANDMASK", "LU_INDEX", "XLAT", "XLONG")


def say(line, why=""):
    """One line, once in this process: a review and its run, or every segment of a child, say it together."""
    from gpuwm.explain import warn
    warn(line, why=why, once=True)


def projected_grid(parent_frame, placement):
    from gpuwm.offline_child_geography import child_projected_grid
    return child_projected_grid(parent_frame, placement)[0]


def follows_parent_sea(cfg) -> bool:
    """The child asks for the sea of the parent's frames: ``sst_update`` with no series of its own."""
    from gpuwm.surface_series import wanted
    return wanted(cfg)




def _without(cfg, *, sea=False, stations=False, levels=False, means=False):
    if sea:
        cfg = replace(cfg, sst_update=0, surface_analysis="")
    if stations:
        cfg = replace(cfg, tslist="")
    if levels:
        cfg = replace(cfg, p_lev_diags=0, z_lev_diags=0)
    if means:
        cfg = replace(cfg, mean_diag=0, diurnal_diag=0, auxhist3_interval=0)
    return cfg


def kept_settings(cfg, contract, *, following=False, split=False, tell):
    """``cfg`` without what this child cannot keep, each with one line through ``tell(line, why=...)``.

    ``following``: a segment of a child that moves with a storm. ``split``: the child is one domain over several cards.
    """
    if follows_parent_sea(cfg):
        reason = why = None
        frames = () if following else contract.frames
        lacking = [name for name in SEA_FIELDS if any(name not in frame.variables for frame in frames)]
        if following:
            reason, why = "it moves with the storm", "The change of the sea is read on one fixed grid."
        elif len(frames) < 2:
            reason, why = "it has one history file of the parent", "Newer sea temperatures come from the later files."
        elif lacking:
            reason, why = f"the parent's history files hold no {', '.join(lacking)}", (
                "The sea is read from them; a parent with its whole history inventory has these.")
        if reason:
            tell(f"the child keeps the sea temperature and sea ice of its start (sst_update = 0): {reason}", why=why)
            cfg = _without(cfg, sea=True)
    for asked, name, keep in ((writes_stations(cfg), f"station files (tslist = {cfg.tslist!r})", "stations"),
                              (writes_levels(cfg), "files on pressure or height levels", "levels"),
                              (writes_means(cfg), "files of means and extremes (mean_diag, diurnal_diag, "
                                                  "auxhist3_interval)", "means")):
        if asked and (following or split):
            tell(f"the child writes no {name}: " + ("it moves with the storm" if following else
                                                    "it runs over several cards"),
                 why="Its pressures, heights and winds are in its wrfout files.")
            cfg = _without(cfg, **{keep: True})
    return cfg


def as_the_checkpoint(cfg, path, *, tell, header=None):
    """``cfg`` for a child that goes on from a checkpoint written without one of these.

    Up to 3.1.3 a child ran without stations although its configuration named them, and kept the sea of its start:
    the rest of the run is the run that was begun.
    """
    if not (writes_stations(cfg) or follows_parent_sea(cfg)):
        return cfg
    if header is None:
        from gpuwm.io.restart import RestartManifestError, RestartMismatchError, read_restart_header
        try:
            header = read_restart_header(path)
        except (RestartManifestError, RestartMismatchError):
            return cfg                      # the admission that follows reads it too and says what is wrong
    written = header.get("config")
    if not isinstance(written, dict):
        return cfg
    if writes_stations(cfg) and not isinstance(header.get("tslist"), dict):
        tell("the child goes on without station files: the run its checkpoint belongs to wrote none",
             why="A station file begins with the run it belongs to.")
        cfg = _without(cfg, stations=True)
    if follows_parent_sea(cfg) and not written.get("sst_update", 0):
        tell("the child goes on with the sea temperature and sea ice of its start, as the run it continues",
             why="Its checkpoint was written with sst_update = 0.")
        cfg = _without(cfg, sea=True)
    return cfg


def sea_from_the_parent(cfg, contract, placement, outdir, *, surface, initial, read=None):
    """``cfg`` with a series of the parent's sea temperature and ice bound (``surface_analysis``), and its receipt.

    The parent's frames hold its sea at each history time. One record is written for each frame that differs from
    the one before; the child adds the parent's change since the child's start to its own start, as a nest of
    ``gpuwm run`` does (:func:`gpuwm.surface_series.nested_series`). A run reads a new sea right after it wrote the
    frame of that time, so a change seen in a frame is dated at the frame before it.
    """
    from datetime import timedelta

    from gpuwm.surface_series import (NEST_SCHEMA, TIME_POLICY, SurfaceSeriesWriter, _coordinate_digest, _masks,
                                      _write_json, _write_plane, series_path)
    from gpuwm.ingest.field_formula import compute

    if surface is None:                     # nothing on this child reads a sea temperature
        return _without(cfg, sea=True), dict(records=0)
    read = _frame_planes if read is None else read
    # The coordinates the child's physics are started with, which the series is checked against.
    coordinates = surface.fields if "XLAT" in surface.fields else initial.fields
    end = contract.start_time + timedelta(seconds=float(cfg.run_seconds))
    frames = [frame for index, frame in enumerate(contract.frames)
              if index == 0 or contract.frames[index - 1].valid_time < end]
    with_ice = all("SEAICE" in frame.variables for frame in frames)
    names = ("SST", *(("SEAICE",) if with_ice else ()))
    first, attrs = read(frames[0].path, (*names, "LANDMASK", "LU_INDEX", "XLAT", "XLONG"))
    changed, dates, last = [], [], None
    for index, frame in enumerate(frames):
        planes = first if index == 0 else read(frame.path, names)[0]
        words = tuple(planes[name].tobytes() for name in names)
        if words != last:
            changed.append(frame)
            # The start's own record is the reference, so a change in the first interval follows it by a second.
            dates.append(frame.valid_time if index == 0 else
                         max(frames[index - 1].valid_time, frames[0].valid_time + timedelta(seconds=1)))
            last = words
    parent_cfg = replace(cfg, nx=int(placement.parent_nx), ny=int(placement.parent_ny), whole_nest=None)
    parent_id = max(int(cfg.grid_id) - 1, 1)
    child_id = parent_id + 1
    root = Path(outdir) / "parent"
    writer = SurfaceSeriesWriter(
        root, parent_cfg, dates, grid_id=parent_id,
        run_seconds=float(cfg.run_seconds), static=first, landuse_attrs=attrs,
        grid=SimpleNamespace(latlon_mass=lambda: (first["XLAT"], first["XLONG"])), route="downscale")
    for index, frame in enumerate(changed):
        planes = first if index == 0 else read(frame.path, names)[0]
        writer.write(index, planes, water_temperature=planes["SST"], xice=planes.get("SEAICE"))
    shape = (int(cfg.ny), int(cfg.nx))
    land, lake = _masks(surface.fields, surface.identity, shape)
    folder = series_path(root, child_id)
    folder.mkdir(parents=True, exist_ok=True)
    link = folder / "manifest.json"
    _write_json(link, dict(
        schema=NEST_SCHEMA, time_policy=TIME_POLICY, shape=list(shape),
        outer=f"../d{parent_id:02d}/manifest.json",
        chain=[[int(placement.i_parent_start), int(placement.j_parent_start), int(placement.parent_grid_ratio)]],
        coordinates_sha256=_coordinate_digest(coordinates["XLAT"], coordinates["XLONG"]),
        water=_write_plane(folder, "water.f32", compute("~land", land=land)),
        lake=_write_plane(folder, "lake.f32", lake)))
    receipt = dict(records=len(changed), frames=len(frames), ice=with_ice,
                   changes_at=[date.isoformat() for date in dates[1:]])
    return replace(cfg, surface_analysis=str(link.resolve())), receipt


def _frame_planes(path, names):
    from gpuwm.offline_child import _ground_under_the_ice, _read_record, open_parent_history

    with open_parent_history(path) as dataset:
        attrs = {name: dataset.getncattr(name) for name in ("ISWATER", "ISICE", "ISLAKE") if name in dataset.ncattrs()}
        planes = {name: _read_record(dataset, name) for name in names}
        if "LANDMASK" in names:             # the first frame, whose masks tell sea and lake for the whole series
            _ground_under_the_ice(planes, dataset, {"ISLAKE": -1, **attrs})
        return planes, attrs
