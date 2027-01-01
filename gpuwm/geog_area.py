"""The geography one run reads, fetched as single tiles.

The WPS geography a forecast builds its terrain, land use and soil from is published as archives of the
whole world: 2.6 GB to download and 28 GB on disk for the regional door.  A run reads the tiles under its
own domains.  Each archive is a row of bzip2 blocks that decompress alone, so with a table of where every
tile lies (``data/geog_tiles``, written by ``tools/build_geog_tile_index.py`` from the pinned archives) a
byte-range request to the same published file returns just those tiles, each held to its SHA-256.

THEY ARE NEVER PUT WHERE A WHOLE DATASET IS EXPECTED.  A run's tiles go to ``<geography root>/regional``.
Other readers ask only whether a dataset's ``index`` is there (``gpuwm mesh``, installed gpuwm-hex releases),
and the mesh reader fills an absent tile without a word, so four tiles under the root's own folder would give
a globe of zeros.  ``run_tree`` is the one place that says which of the two trees a run reads.
"""
from __future__ import annotations

import bz2
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import functools
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import secrets
import shutil
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from gpuwm import fetch_guard, geog_assets, offline
from gpuwm.geog_assets import GeogFetchError
from gpuwm.io import npfiles

#: A run's own tiles live here under the geography root.
FOLDER = "regional"
TABLES = Path(__file__).parent / "data" / "geog_tiles"
#: Source cells read around a domain: the builder takes 3 cells of halo and 3 of the source, and terrain
#: drag's box means a few more.  A margin in source cells only ever adds a tile at an edge.  WRF 4.8.0's drag
#: averages the terrain over a box two grid cells wide, so a coarse grid (27 km: 30 source cells) takes its own spacing.
MARGIN_CELLS = 16
_END_MARK = 0x177245385090


@dataclass(frozen=True)
class Tiles:
    """One archive's table: where its blocks and members are."""

    archive: str
    level: int
    bit: np.ndarray
    bits: np.ndarray
    start: np.ndarray   # each block's offset in the unpacked stream, and the end of the last
    members: dict       # name -> (offset, size, sha256 bytes)
    index_text: dict


@functools.lru_cache(maxsize=None)
def table(filename: str) -> Tiles | None:
    """The block table of a published archive, or None when this package carries none."""
    path = TABLES / f"{filename}.npz"
    if not filename or not path.is_file():
        return None
    with npfiles.load(path) as data:
        size = data["block_size"].astype(np.int64)
        return Tiles(filename, int(data["level"]), np.cumsum(data["block_step"]), data["block_bits"].astype(np.int64),
                     np.concatenate(([0], np.cumsum(size))),
                     {str(name): (int(offset), int(count), bytes(digest)) for name, offset, count, digest in zip(
                         data["member"], data["member_offset"], data["member_size"], data["member_sha256"])},
                     json.loads(str(data["index_text"])))


def _unpack(raw: bytes, bit: int, bits: int, level: int) -> bytes:
    """One bzip2 block, cut out of its stream at a bit offset, as a stream of its own."""
    block = (int.from_bytes(raw, "big") >> (8 * len(raw) - bit - bits)) & ((1 << bits) - 1)
    crc = (block >> (bits - 80)) & 0xFFFFFFFF   # the stream's checksum is its only block's
    whole = (((block << 48) | _END_MARK) << 32) | crc
    pad = -(bits + 80) % 8
    return bz2.decompress(b"BZh%d" % level + (whole << pad).to_bytes((bits + 80 + pad) // 8, "big"))


def _get(url: str, first: int, last: int, opener) -> bytes:
    """Bytes ``first`` to ``last`` of ``url``."""
    failure = None
    for attempt in range(4):
        if attempt:
            time.sleep(2 ** attempt)
        try:
            request = Request(url, headers={"Range": f"bytes={first}-{last}", "User-Agent": "gpuwm-fetch-geog/1"})
            with opener(request, timeout=120) as response:
                if response.status != 206:
                    raise GeogFetchError(f"{url} does not serve byte ranges")
                data = response.read()
            if len(data) == last - first + 1:
                return data
            failure = f"{len(data)} of {last - first + 1} bytes"
        except HTTPError as error:
            failure = error
            if error.code < 500 and error.code != 429:
                break
        except (URLError, OSError, HTTPException) as error:   # HTTPException: a connection that closes part way
            failure = error
            if offline.refused(error):
                break
    raise GeogFetchError(f"{url}: {failure}")


def _blocks(tiles: Tiles, names) -> list[int]:
    """The blocks that hold ``names``, in order."""
    wanted = set()
    for name in names:
        offset, size, _ = tiles.members[name]
        wanted.update(range(int(np.searchsorted(tiles.start, offset, "right")) - 1,
                            int(np.searchsorted(tiles.start, offset + max(size, 1), "left"))))
    return sorted(wanted)


def download_bytes(tiles: Tiles, names) -> int:
    """What fetching ``names`` costs on the network."""
    return int(sum((tiles.bits[block] + 7) // 8 for block in _blocks(tiles, names)))


def fetch_members(tiles: Tiles, names, folder: Path, urls, *, opener=urlopen, workers: int = 8) -> None:
    """Write archive members ``names`` under ``folder``, each held to its SHA-256; ``urls`` are tried in order."""
    names = sorted(names, key=lambda name: tiles.members[name][0])
    # a request covers neighbouring blocks up to 4 MB, so a tile of 20 blocks is one or two requests
    spans: list[list[int]] = []
    for block in _blocks(tiles, names):
        if (spans and spans[-1][-1] == block - 1
                and tiles.bit[block] + tiles.bits[block] - tiles.bit[spans[-1][0]] < 8 * 4_000_000):
            spans[-1].append(block)
        else:
            spans.append([block])

    def load(span):
        first = int(tiles.bit[span[0]]) // 8
        last = (int(tiles.bit[span[-1]] + tiles.bits[span[-1]]) + 7) // 8 - 1
        failure = None
        for url in urls:
            try:
                raw = _get(url, first, last, opener)
                out = {}
                for block in span:
                    bit, bits = int(tiles.bit[block]) - 8 * first, int(tiles.bits[block])
                    out[block] = _unpack(raw[bit // 8:(bit + bits + 7) // 8], bit % 8, bits, tiles.level)
                return out
            except (GeogFetchError, OSError, ValueError) as error:
                failure = error
        raise failure if isinstance(failure, GeogFetchError) else GeogFetchError(f"{tiles.archive}: {failure}")

    held: dict[int, bytes] = {}
    pending = list(names)
    with ThreadPoolExecutor(workers) as pool:
        for blocks in pool.map(load, spans):
            held.update(blocks)
            reached = max(blocks)
            while pending:
                offset, size, digest = tiles.members[pending[0]]
                inside = _blocks(tiles, pending[:1])
                if inside[-1] > reached:
                    break
                data = b"".join(held[block] for block in inside)
                begin = offset - int(tiles.start[inside[0]])
                data = data[begin:begin + size]
                if hashlib.sha256(data).digest() != digest:
                    raise GeogFetchError(f"{pending[0]} does not match its SHA-256")
                target = Path(folder) / pending.pop(0)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                for block in [block for block in held if block < inside[-1]]:
                    del held[block]


# ---------------------------------------------------------------------------
# Which tiles a run reads
# ---------------------------------------------------------------------------

def _archive_of(dataset: str) -> geog_assets.GeogArchive:
    """The published archive that holds a dataset folder such as ``soilgrids/texture_top``."""
    return geog_assets.archive_for(dataset.split("/")[0])


def _whole_index(dataset: str, tiles: Tiles) -> str:
    """The dataset's index, with the size of the whole dataset written into it.

    A reader takes a dataset's size from its tile names when the index does not give it, and a few tiles
    would then be read as a small world (a longitude west of the last tile would fall outside it)."""
    text = tiles.index_text[f"{dataset}/index"]
    from gpuwm.static.geog import _TILE_RE
    ends = [match.groups() for name in tiles.members if name.rpartition("/")[0] == dataset
            and (match := _TILE_RE.match(name.rpartition("/")[2]))]
    keys = {line.split("=")[0].strip().lower() for line in text.splitlines()}
    for key, column in (("global_nx", 1), ("global_ny", 3)):
        if key not in keys and f"{key[-2:]}_global" not in keys:
            text = text.rstrip("\n") + f"\n{key}={max(int(end[column]) for end in ends)}\n"
    return text


@dataclass
class _TileBounds:
    """The ground to check for missing tiles. No interpolation stencils or fetch margin are needed."""

    grid: object

    @functools.cached_property
    def full(self):
        from gpuwm.static.build import _sampling_corners
        return _sampling_corners(self.grid)

    @functools.cached_property
    def rim(self):
        from gpuwm.static.build import HALO, _sampling_corners, _wps32_for
        from gpuwm.static.lambert import LambertGrid
        from gpuwm.static.projection import MercatorGrid

        grid = self.grid
        if isinstance(grid, MercatorGrid):       # x and y are independent
            return _sampling_corners(grid, rim=True)
        if not isinstance(grid, LambertGrid) or grid._translation_reference is not None:
            return self.full
        # On one side of the pole, latitude is monotone along each column and longitude along
        # each row. Check the pole of each transform. The longitude gradient in radians is
        # 1 / (cone * radius). Limit its span to one radian so a wrap cannot hide an extremum.
        twin = _wps32_for(grid)
        if grid.dx < 1000.0:
            twin.adopt_public_pole(grid)
        near = max(grid.hemi * (0.5 - HALO), grid.hemi * (grid.e_sn + HALO - 0.5))
        span = grid.e_we + grid.e_sn - 2 + 4 * HALO
        if twin.polej <= near or (grid.polej - near) * grid.cone <= span:
            return self.full
        return _sampling_corners(grid, twin=twin, rim=True)


def tiles_under(dataset: str, tiles: Tiles, corners, *, margin_cells: int | None = None) -> list[str]:
    """The archive members of ``dataset`` that domains with ``corners`` (lat, lon arrays) read.

    ``margin_cells`` 0 names only the tiles right under them, without the ground around that a fetch adds."""
    from types import SimpleNamespace

    from gpuwm.static.geog import _TILE_RE, GeogDataset, parse_index_text
    index = parse_index_text(_whole_index(dataset, tiles))
    at = {}
    for name in tiles.members:
        folder, _, leaf = name.rpartition("/")
        match = _TILE_RE.match(leaf) if folder == dataset else None
        if match:
            at[(int(match.group(1)), int(match.group(3)))] = name
    ends = [_TILE_RE.match(name.rpartition("/")[2]).groups() for name in at.values()]
    nx, ny = max(int(end[1]) for end in ends), max(int(end[3]) for end in ends)
    wraps = abs(abs(index.dx) * nx - 360.0) <= 360.0 * 2.0e-6
    frame = SimpleNamespace(index=index, wraps_x=wraps, nx_global=nx)
    wanted = set()
    for points in corners:
        if isinstance(points, _TileBounds):
            lat, lon = points.rim if wraps and index.dx > 0 and margin_cells == 0 else points.full
            x, y = GeogDataset.latlon_to_xy(frame, lat, lon)
            # A rounded source spacing can place the seam just off its nominal longitude.
            # Keep the full selection at either cut, including a cut at the reference column.
            if lat.ndim == 1 and (x.max() - x.min() > nx / 2 or x.min() - 1 <= index.known_x <= x.max() + 1):
                x, y = GeogDataset.latlon_to_xy(frame, *points.full)
        else:
            x, y = GeogDataset.latlon_to_xy(frame, *points)
        if wraps and float(x.max() - x.min()) > nx / 2.0:
            x = np.where(x < nx / 2.0, x + nx, x)
        margin = margin_cells
        if margin is None:
            spacing = max((float(np.abs(np.diff(v, axis=k)).max()) for v in (np.asarray(x), np.asarray(y))
                           for k in range(v.ndim) if v.shape[k] > 1), default=0.0)
            margin = max(MARGIN_CELLS, int(np.ceil(spacing)) + 4)
        columns = np.arange(int(np.floor(x.min())) - margin, int(np.ceil(x.max())) + margin + 1)
        columns = (columns - 1) % nx + 1 if wraps else columns[(columns >= 1) & (columns <= nx)]
        low = max(1, int(np.floor(y.min())) - margin)
        high = min(ny, int(np.ceil(y.max())) + margin)
        xs = {int(v) for v in np.unique((columns - 1) // index.tile_x * index.tile_x + 1)}
        ys = set(range((low - 1) // index.tile_y * index.tile_y + 1, high + 1, index.tile_y))
        # A category set's two columns at its own seam are repaired together, with the rows above and below
        # them (gpuwm.static.geog.seam_repaired_dataset), so one side brings the other.
        edge = {1, nx - index.tile_x + 1}
        if margin_cells is None and wraps and index.type == "categorical" and xs & edge:
            wanted.update((a, b + shift) for a in edge for b in ys for shift in (-index.tile_y, 0, index.tile_y))
        wanted.update((a, b) for a in xs for b in ys)
    return sorted(at[key] for key in wanted if key in at)


def _footprints(config_path: Path):
    """What ``fetch-geog --config`` names, with the ground each dataset is read over."""
    from gpuwm.static.build import _sampling_corners
    plan = geog_assets.geography_for_run(config_path, footprints=True)
    corners = {}
    for domain, grid in plan["grids"].items():
        corners[domain] = _sampling_corners(grid)
    return plan, corners


@dataclass(frozen=True)
class Need:
    """One archive's part of a run: tiles by name, or the whole archive when it has no table."""

    archive: geog_assets.GeogArchive
    tiles: Tiles | None
    names: tuple[str, ...]


def needs(config_path: Path) -> list[Need]:
    plan, corners = _footprints(Path(config_path))
    if plan.get("unpublished"):
        raise GeogFetchError(f"{', '.join(plan['unpublished'])}: no tiles of these are published for gpuwm fetch-geog")
    # Defect (21 Dec 2026, a 3-1 km nest from HRRR on a machine with the
    # default geography): the hierarchy's catalog check binds the index of
    # each dataset the HRRR-served root selects, and the root's leaf area
    # (lai_modis_10m) is not the 1 km child's (lai_modis_30s), so preparation
    # stopped on a missing lai_modis_10m/index.  The index is written from the
    # tile table; no tile is fetched for it.
    return _needs({dataset: [corners[domain] for domain in domains]
                   for dataset, domains in plan["domains_reading"].items()}, plan.get("domains_binding_index", {}))


def child_needs(selection, grid) -> list[Need]:
    """What a downscaled child reads: every dataset of its ``GeogSelection``, over its own ground."""
    from gpuwm.static.build import _DEFAULT_GEOG_DIRS, _sampling_corners
    from gpuwm.static.orographic import GWDO_480_TOPO_DATASET, orographic_paths
    read = {getattr(selection, role) for role in _DEFAULT_GEOG_DIRS}
    if selection.orographic:
        paths = orographic_paths(selection.orographic, selection.root, selection.resolution_tokens)
        read.update(path.relative_to(selection.root).as_posix() for path in paths.values())
    if selection.gwdo_480:
        read.add(GWDO_480_TOPO_DATASET)
    if selection.lake_depth:
        read.add("lake_depth")
    geog_assets.archive_names_for_paths(read)   # a dataset without a published archive is named here
    corners = _sampling_corners(grid)
    return _needs({dataset: [corners] for dataset in sorted(read)})


def _needs(reading, binding=()) -> list[Need]:
    """The archive members behind ``reading`` ({dataset: corners it is read over}) and the bare indexes of ``binding``."""
    chosen: dict[str, set[str]] = {}
    for dataset, corners in reading.items():
        archive = _archive_of(dataset)
        names = chosen.setdefault(archive.dataset, set())
        tiles = table(archive.filename)
        if tiles is not None:
            names.update(tiles_under(dataset, tiles, corners))
            names.add(f"{dataset}/index")
    for dataset in binding:
        archive = _archive_of(dataset)
        if table(archive.filename) is not None:
            chosen.setdefault(archive.dataset, set()).add(f"{dataset}/index")
    return [Need(archive := geog_assets.archive_for(name), table(archive.filename), tuple(sorted(names)))
            for name, names in chosen.items()]


def _absent(need: Need, tree: Path) -> list[str]:
    """The names of ``need`` that ``tree`` lacks (a short file counts as absent)."""
    if need.tiles is None:
        ok, _ = geog_assets.validate_dataset_dir(tree, need.archive.dataset)
        return [] if ok else [need.archive.dataset]
    absent = []
    for name in need.names:
        path = tree / name
        if name.endswith("/index"):
            if not path.is_file():
                absent.append(name)
        elif not path.is_file() or path.stat().st_size != need.tiles.members[name][1]:
            absent.append(name)
    return absent


def _cost(need: Need, absent) -> int:
    if not absent:
        return 0
    if need.tiles is not None:
        return download_bytes(need.tiles, absent)
    if need.archive.producer:
        return (0 if geog_assets.shipped_dataset_whole(need.archive.dataset)
                else geog_assets.GEOG_PRODUCERS[need.archive.producer].read_bytes)
    return need.archive.archive_bytes


def _refuse_mistyped(root: Path) -> None:
    """A named folder that is not there is a mistyped path; the default one is made on first use."""
    if not Path(root).is_dir() and Path(root) != geog_assets.default_geog_root():
        raise GeogFetchError(f"{root} does not exist")


def lacking_tiles(tree: Path, dataset: str) -> list[str]:
    """The published tiles of ``dataset`` that ``tree`` does not hold in full size, beside its ``index``.

    Empty for a folder whose index gives another tiling than the published one (a person's own edition, whose tile
    names are not ours to judge) or declares its gaps with ``sparse``, and for a dataset this package carries no archive
    or no tile table of.  A dataset this package builds is held against the ``PROVENANCE.json`` in its own folder."""
    from gpuwm.static.geog import _index_keys, parse_index_text
    try:
        tiles = table(_archive_of(dataset).filename)
    except ValueError:
        return []    # a folder of a person's own, or one only NCAR publishes
    folder = Path(tree) / dataset
    if tiles is None and _archive_of(dataset).producer:
        return _built_tiles_lacking(folder)
    if tiles is None or f"{dataset}/index" not in tiles.index_text:
        return []
    keys = ("dx", "dy", "known_x", "known_y", "known_lat", "known_lon", "wordsize", "tile_x", "tile_y", "tile_bdr",
            "nz")
    try:
        text = (folder / "index").read_text(encoding="utf-8")
        ours, theirs = parse_index_text(tiles.index_text[f"{dataset}/index"]), parse_index_text(text)
        declared = _index_keys(text)
        if (str(declared.get("sparse", declared.get("is_sparse", "no"))).lower() in ("1", "true", "t", "yes", "y", "on")
                or any(getattr(ours, key) != getattr(theirs, key) for key in keys)):
            return []
        with os.scandir(folder) as entries:
            held = {entry.name: entry.stat().st_size for entry in entries if entry.is_file()}
    except (KeyError, OSError, TypeError, ValueError):
        return []    # an index or a folder that cannot be read is named by its own check
    return [name for name, (_, size, _) in tiles.members.items() if name.rpartition("/")[0] == dataset
            and not name.endswith("/index") and held.get(name.rpartition("/")[2]) != size]


def _built_tiles_lacking(folder: Path) -> list[str]:
    """The tiles ``folder``'s own record names and it lacks or holds in another size than its index gives them.

    Without a record (a person's own edition) there is nothing to hold it against."""
    from gpuwm.static.geog import parse_index
    try:
        recorded = json.loads((folder / geog_assets.PRODUCED_PROVENANCE_NAME).read_text(encoding="utf-8"))["sha256"]
        index = parse_index(folder / "index")
        border = 2 * index.tile_bdr
        size = (index.tile_x + border) * (index.tile_y + border) * index.nz * index.dtype.itemsize
        return [f"{folder.name}/{name}" for name in sorted(recorded) if name != "index"
                and not ((folder / name).is_file() and (folder / name).stat().st_size == size)]
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return []    # a record or an index that cannot be read is no finding about the tiles


def run_lacks(root: Path, config_path: Path) -> dict[str, list[str]]:
    """``{dataset: tiles}`` right under a run's domains that ``root`` lacks beside an ``index`` that stands there.

    THE BREAKAGE (to 3.1.3): a WPS_GEOG folder whose unpacking or copying was stopped has every ``index`` and not
    every tile.  It was taken for whole, the forcing was downloaded, and preparation then stopped in the static fields
    at the first tile that is not there."""
    root = Path(root)
    plan = geog_assets.geography_for_run(Path(config_path))
    lacking = {dataset: tiles for dataset in plan["paths"] if (tiles := lacking_tiles(root, dataset))}
    if not lacking:
        return {}    # a whole tree costs one listing of each folder
    plan = geog_assets.geography_for_run(Path(config_path), footprints=True)
    corners = {domain: _TileBounds(grid) for domain, grid in plan["grids"].items()}
    out = {}
    for dataset, tiles in lacking.items():
        published = table(_archive_of(dataset).filename)
        if published is None:
            out[dataset] = tiles    # built here, two tiles for the globe
            continue
        read = tiles_under(dataset, published,
                           [corners[domain] for domain in plan["domains_reading"].get(dataset, ())], margin_cells=0)
        if missing := sorted(set(read) & set(tiles)):
            out[dataset] = missing
    return out


def run_tree(root: Path, config_path: Path) -> Path:
    """The tree a run of ``config_path`` reads: ``root`` where it holds all the run reads, else its regional tiles."""
    root = Path(root)
    plan = geog_assets.geography_for_run(Path(config_path))
    if (all((root / dataset / "index").is_file() for dataset in plan["paths"])
            and not run_lacks(root, config_path)):
        return root
    return root / FOLDER


def fetch_note(root: Path, config_path: Path) -> str:
    """One line on what a launch of ``config_path`` will fetch first."""
    _refuse_mistyped(root)
    tree = Path(root) / FOLDER
    size = _to_fetch(tree, needs(config_path))
    if size is None:
        return f"geography: this run's tiles are in {tree}"
    return (f"geography: gpuwm go fetches this run's own tiles first, {geog_assets._human_size(size)}, into {tree}")


def lacks_tiles(root: Path, config_path: Path) -> bool:
    """Whether a launch of ``config_path`` writes tiles; a finished tree may be read-only."""
    _refuse_mistyped(root)
    tree = run_tree(root, config_path)
    return tree != Path(root) and _to_fetch(tree, needs(config_path)) is not None


def child_note(root: Path, selection, grid) -> str:
    """One line on what a downscaled child will fetch first."""
    tree = Path(root) / FOLDER
    size = _to_fetch(tree, child_needs(selection, grid))
    if size is None:
        return f"geography: this child's tiles are in {tree}"
    return f"geography: the run fetches this child's own tiles first, {geog_assets._human_size(size)}, into {tree}"


def _refuse_held(parts, tree: Path) -> None:
    """A dataset whose licence is held out is fetched by a command that names it, never by a run itself.

    THE BREAKAGE: the refusal named no command but the one that stages the whole world (2.6 GB), for two soil
    sets of 2 MB, and a dry run gave it with both sets in the tree already."""
    held = sorted(need.archive.dataset for need, absent in parts if absent and need.archive.licence_hold)
    if held:
        raise GeogFetchError(
            f"{', '.join(held)}: the namelist names this data, whose licence keeps it out of what a run fetches by "
            f"itself.  To use it: {geog_assets.fetch_command(held, tree)}")


def _to_fetch(tree: Path, wanted) -> int | None:
    """Bytes to download before ``wanted`` is in ``tree``, or ``None`` when all of it is there."""
    parts = [(need, _absent(need, tree)) for need in wanted]
    _refuse_held(parts, tree)
    return sum(_cost(need, absent) for need, absent in parts) if any(absent for _, absent in parts) else None


def _share_static_sources(root: Path, tree: Path) -> None:
    """Published static files already under ``root`` (HRRR's is 259 MB or more) are linked in, not fetched twice."""
    for path in (root / "static_sources").glob("*/*"):
        target = tree / path.relative_to(root)
        if path.is_file() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(path, target)
            except OSError:
                pass    # another disk or no hard links: the run fetches its own copy


def stage_for_run(root: Path, config_path: Path, *, progress=print, opener=urlopen) -> Path:
    """Fetch the tiles a run lacks and return the tree it reads."""
    root = Path(root)
    tree = run_tree(root, config_path)
    if tree == root:
        return root
    _refuse_mistyped(root)
    tree.mkdir(parents=True, exist_ok=True)
    _share_static_sources(root, tree)
    return _stage(tree, needs(config_path), "run", progress, opener)


def child_tree(root: Path, selection, grid) -> Path | None:
    """The tree :func:`stage_for_child` returns when it has every tile of this child already, else None; fetches nothing."""
    tree = Path(root) / FOLDER
    return None if any(_absent(need, tree) for need in child_needs(selection, grid)) else tree


def stage_for_child(root: Path, selection, grid, *, progress=print, opener=urlopen) -> Path:
    """Fetch the tiles a downscaled child lacks and return the tree it reads."""
    tree = Path(root) / FOLDER
    wanted = child_needs(selection, grid)
    if not any(_absent(need, tree) for need in wanted):
        return tree    # nothing is written, so a finished tree may be read-only
    tree.mkdir(parents=True, exist_ok=True)
    return _stage(tree, wanted, "child", progress, opener)


def _stage(tree: Path, wanted, whose: str, progress, opener) -> Path:
    with fetch_guard.hold("fetch-geog", tree, progress=progress,
                          holder_progress=fetch_guard.DirectoryProgress(tree)):
        parts = [(need, absent) for need in wanted if (absent := _absent(need, tree))]
        if not parts:
            return tree
        _refuse_held(parts, tree)
        size = sum(_cost(need, absent) for need, absent in parts)
        progress(f"geography: fetching this {whose}'s own tiles, {geog_assets._human_size(size)}, into {tree} "
                 "(gpuwm fetch-geog stages the whole world instead)")
        started = time.monotonic()
        work = tree / f".part-{secrets.token_hex(8)}"
        try:
            for need, absent in parts:
                _fetch_need(need, absent, work, tree, progress, opener)
            geog_assets.repair_gmted_east_of_180(work, progress=progress)
            for path in sorted(work.rglob("*"), key=lambda path: path.name == "index"):
                if path.is_file() and path.parent != work:   # an index goes in after its tiles
                    target = tree / path.relative_to(work)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(path, target)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        progress(f"geography: ready in {time.monotonic() - started:.0f} s")
    return tree


def _fetch_need(need: Need, absent, work: Path, tree: Path, progress, opener) -> None:
    dataset = need.archive.dataset
    if need.tiles is None:
        if need.archive.producer:
            geog_assets.stage_finished_dataset(work, dataset, progress=progress)
            return
        geog_assets.fetch_geog(root=tree, datasets=(dataset,), source=geog_assets.resolve_source(None, False),
                               progress=progress)
        return
    names = [name for name in absent if not name.endswith("/index")]
    urls = [geog_assets.archive_url(need.archive.filename, source) for source in need.archive.available_sources]
    if names:
        fetch_members(need.tiles, names, work, urls, opener=opener)
    for name in absent:
        if name.endswith("/index"):
            target = work / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(_whole_index(name.rpartition("/")[0], need.tiles), encoding="utf-8", newline="\n")
    # the terrain repair looks the layout up in the index beside the tiles
    if names and not (work / dataset / "index").is_file() and f"{dataset}/index" in need.tiles.index_text:
        (work / dataset / "index").write_text(_whole_index(dataset, need.tiles), encoding="utf-8", newline="\n")


__all__ = ["FOLDER", "MARGIN_CELLS", "child_needs", "child_note", "child_tree", "download_bytes", "fetch_members", "fetch_note",
           "lacks_tiles", "needs", "run_tree", "stage_for_child", "stage_for_run", "table", "tiles_under"]
