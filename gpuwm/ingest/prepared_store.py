"""The prepared cache, loaded straight into a pinned host store.

The resident road -- :func:`gpuwm.ingest.prepared_cache.restore_prepared_cache`
followed by :func:`gpuwm.ingest.hrrr_physics.initialize_prepared_physics` --
builds ONE full-domain ``DomainState`` on the card and then lets
:func:`gpuwm.core.streaming.attach` copy it, carrier by carrier, into pinned
host RAM.  Every byte of that state is dead the moment the copy finishes: a
streamed forecast integrates out of the store and never reads it again.  It is
also the ceiling.  MEASURED on a 16 GB card, nz = 49: the bare state costs
11 276.5 B per column and the prepared case about 15 780, so 1024 x 1024
refuses inside ``initialize_physics`` while the forecast it would have fed
needs about 6 GiB and would have run comfortably.  The streamed engine on the
same card has stepped 2624 x 2624.

This module removes the intermediary.  It reads the cache one ROW SLAB at a
time, builds a slab-height state, attaches physics to THAT, and scatters the
result into full-domain pinned host arrays -- so the largest device
allocation in a preparation is one slab, and the domain the card can carry
stops being a property of the card at all.

:func:`tilestream.bigdomain.build_store_by_slabs` already does exactly this
for an analytic initial condition, and this is deliberately its structure:
price the manifest, refuse before the first pinned byte, then fill.  The two
differences are both about where the rows come from.

*The rows come off disk, not out of a sounding.*  The cache's integrity
guarantee is a SHA-256 over each array WHOLE. Read-only memory maps are
checked against the manifest and hashed directly by the Rust CPU bridge,
then those same maps serve the slab rows. Older bridges retain the checked
full-array read before serving mapped rows. Rows use read-only memory maps,
so what stays resident is page cache the kernel may evict rather than a
process that has swallowed its own input.  Neither pass puts anything on the
device at domain shape.  See :class:`_CachePayload` -- holding the payload
whole would have cost about 11 GiB of prognostics at 1024 x 1024 x 49 on top
of the 9 GiB store, and multiplied on every stretch rung above it.

*Physics is attached per slab.*  The cache carries
``STATE_SERIALIZED_ATTRS`` only -- the dynamics and microphysics prognostics.
Everything the store also needs (``fields/*``, ``driver/*``, ``cumulus/*``,
``scratch/*``) is made by ``initialize_prepared_physics``, which is
column-local given windowed inputs: its one apparent reduction,
``GREENFRAC.min(axis=0)``, is over the twelve MONTHS and not over space.  The
two places a slab could disagree with the domain are named and handled --
``center_lat`` is passed down explicitly rather than re-derived from the
slab's own grid (``initialize_landuse`` reads it for the LANDUSE.TBL season),
and the y-staggered inputs take one extra row so the ``V10`` face average at
a slab's last row sees the same neighbour the whole domain would.  The
``topo_wind = 1`` terrain laplacian also uses one neighbour row on each
side before its coefficients are retained in the geography store.

That the two roads agree is not argued from this docstring: a domain small
enough for both produces bit-identical frames, which is the parity gate.
"""

from __future__ import annotations

import gc
import copy
import time
from dataclasses import dataclass, fields, is_dataclass, replace
from types import MappingProxyType, SimpleNamespace

import numpy as np

__all__ = [
    "PreparedStore",
    "PreparedStoreError",
    "default_slab_rows",
    "store_from_prepared_cache",
    "store_from_slab_states",
]


class PreparedStoreError(RuntimeError):
    """A prepared cache could not be loaded into a host store."""


@dataclass(frozen=True)
class PreparedStore:
    """What a streamed run needs, with no resident domain state in it.

    ``store`` and ``geography`` are dicts of pinned full-domain host arrays,
    keyed exactly as this run's own ``inventory_fn`` -- by default
    :func:`gpuwm.core.streaming.streamed_store_inventory`, the rule the tile
    buffers are built by -- and :func:`tilestream.driver.geography_inventory`
    key them, which is what :class:`tilestream.driver.TiledRun` requires of
    both.

    ``base`` is the WHOLE domain's base state, and the word to hold onto is
    DOMAIN-SHAPED rather than domain-invariant.  Flat terrain makes it look
    invariant -- :class:`gpuwm.core.grid.BaseState` is then a scalar ``mub``
    and 1-D profiles that broadcast against any height -- but with terrain
    ``mub`` is ``(ny, nx)`` and ``pb``/``alb``/``thb``/``phb`` are full 3-D
    ``(nz[,+1], ny, nx)`` arrays.  Every slab is therefore built against a
    ROW-WINDOWED copy (:func:`_slab_base`), while the bundle carries the
    un-windowed original: a consumer holding this object wants the DOMAIN's
    base state, not whichever slab happened to be built last.

    ``template`` is a SLAB-HEIGHT state, not a domain-shaped one.  It exists
    because :func:`gpuwm.core.streaming.prepared_tile_state_factory` reads
    three things off "the domain": its scheme adapters (to twin per buffer),
    its vertical coordinate, and the ``ndim < 2`` half of its setup arrays.
    All three are identical at every height -- the eta table does not vary by
    row -- so a slab carries them faithfully and costs a fraction of a
    domain.  The horizontally-varying setup arrays are NOT taken from it;
    those are gathered per tile out of ``geography``.
    """

    store: dict
    geography: dict
    scalars: dict
    template: object
    coord: object
    base: object
    boundaries: object
    missing: tuple
    receipt: object


def _row_window(arr, j0: int, rows: int, ny: int):
    """``rows`` rows of ``arr`` at ``j0``, one more if it is y-staggered.

    The horizontal axes are the last two -- the rule the whole store is
    derived from (``hoststore.manifest_from_arrays``).  A field whose
    second-to-last extent is ``ny + 1`` carries the closing face, so slab k's
    last row IS slab k+1's first; both are the same number, so the overlap is
    a duplicate rather than a conflict.  Anything else is refused loudly:
    silently windowing an array of unexpected height is how a slab ends up
    holding a shifted copy of the domain.
    """
    if arr is None:
        return None
    if isinstance(arr, (str, bytes, bool, int, float)):
        # A static bundle carries scalars and identity strings beside its
        # fields (MMINLU and friends).  Windowing is a horizontal operation
        # and these have no horizontal extent; passing them through
        # unchanged is what keeps a slab's static mapping the same KIND of
        # object the whole-domain one is, rather than a 0-d array that the
        # consumer will silently treat as a number.
        return arr
    array = np.asarray(arr)
    if array.ndim < 2:
        return array
    height = int(array.shape[-2])
    if height == int(ny):
        take = int(rows)
    elif height == int(ny) + 1:
        take = int(rows) + 1
    else:
        raise PreparedStoreError(
            f"cannot window an array of height {height} against a domain of "
            f"{ny} mass rows: it is neither mass- nor y-staggered, so which "
            "rows belong to a slab is undefined")
    return array[..., j0:j0 + take, :]


def _window_mapping(mapping, j0: int, rows: int, ny: int):
    """Every array in a static/surface/met mapping, windowed by rows."""
    if mapping is None:
        return None
    return {name: _row_window(value, j0, rows, ny)
            for name, value in mapping.items()}


def _complete_slab_topo_wind(state, cfg, static, base, j0, rows, ny):
    """Use true terrain neighbours before harvesting a slab's coefficients.

    Physics initialization sees only the slab's rows. topo_wind=1 needs a
    terrain neighbour on either side, so that initial local-edge clamp is
    replaced with the domain stencil here. Only one extra row per side is
    uploaded; no domain-shaped device array is needed. The local land mask
    and statistics remain the initialized column's own values.
    """
    option = int(getattr(cfg, "topo_wind", 0))
    if option != 1 or (j0 == 0 and rows == ny):
        return
    import cupy as cp

    from gpuwm.core.terrain_drag import topo_wind_coefficients

    first, last = max(0, j0 - 1), min(ny, j0 + rows + 1)
    before, after = j0 - first, last - (j0 + rows)
    height = (cp.zeros((last - first, int(cfg.nx)), dtype=cp.float32)
              if base.terrain_z is None else
              cp.asarray(_row_window(base.terrain_z, first, last - first, ny),
                         dtype=cp.float32))
    # Padding supplies only discarded coefficient rows. The kernel's
    # Laplacian reads height; it never reads a neighbour's land mask.
    xland = cp.pad(state.physics.fields["xland"],
                   ((before, after), (0, 0)), mode="edge")
    ctopo, ctopo2, _ = topo_wind_coefficients(
        height, xland, topo_wind=option,
        var_sso=_row_window(static["VAR_SSO"], first, last - first, ny))
    take = slice(before, before + rows)
    state.physics.terrain_drag.ctopo[...] = ctopo[take]
    state.physics.terrain_drag.ctopo2[...] = ctopo2[take]


def _slab_base(base, j0: int, rows: int, ny: int):
    """``base`` with every ARRAY field row-windowed, its scalars untouched.

    THE BASE STATE IS NOT DOMAIN-INVARIANT, and believing that it was is the
    defect this function exists to remove.  Flat terrain makes it look
    invariant: :class:`gpuwm.core.grid.BaseState` is then a SCALAR ``mub``
    and four 1-D columns that broadcast against ``(nz, ny, nx)`` at any
    height, so a slab handed the domain's base gets the right numbers by
    accident.  WITH TERRAIN -- which is every real case -- ``mub`` is
    ``(ny, nx)``, ``pb``/``alb``/``thb`` are ``(nz, ny, nx)``, ``phb`` is
    ``(nz + 1, ny, nx)`` and ``terrain_z`` is ``(ny, nx)``;
    :meth:`gpuwm.core.state.DomainState.load_base` assigns each into a
    SLAB-shaped device array with ``dev[...] = ...``, which broadcasts only
    while the heights agree and refuses the moment they do not.  MEASURED on
    the parity gate at 384 x 384 with 64-row slabs, three times on real
    data: ``ValueError: operands could not be broadcast together with shapes
    (49, 384, 384) (49, 64, 384)``.  The store's own unit tests missed it
    because they use a flat base and an ``ny`` that fits in one slab, and a
    one-slab domain-height array broadcasts.

    The field list is DERIVED, from :func:`dataclasses.fields`, so a field
    added to ``BaseState`` is windowed the day it is added rather than being
    handed to every slab whole -- the same failure again, in a new array,
    with the unit tests still green.  Each field goes through
    :func:`_row_window`, so the mass/y-staggered rule and its loud refusal
    are the store's ONE rule rather than a second copy of it that can drift;
    ``p_top``, and ``mub`` when the terrain is flat, fall through it as
    themselves, which is what keeps a flat-terrain base exactly the object
    it was.
    """
    if not is_dataclass(base):
        raise PreparedStoreError(
            f"the prepared cache's base state is a {type(base).__name__}, "
            "which is not a dataclass: the per-slab window is derived from "
            "dataclasses.fields precisely so that no field can be missed, "
            "and an object it cannot enumerate is one it cannot window "
            "safely")
    return replace(base, **{
        spec.name: _row_window(getattr(base, spec.name), j0, rows, ny)
        for spec in fields(base) if spec.init})


def _as_host(arr) -> np.ndarray:
    import cupy as cp

    return cp.asnumpy(arr) if isinstance(arr, cp.ndarray) else np.asarray(arr)


def _hold_domain_carrier(dst: np.ndarray, src, name: str, index: int) -> None:
    """Keep a domain-owned carrier whole: every slab must build the same words.

    A carrier ``tilestream.global_inventory.global_keys`` names (fixed shape,
    passed whole to every tile, e.g. the 3D PWP ocean status word
    ``fields/_pwp_status``, shape (1,)) has no rows to scatter.  Scattering
    it raised "IndexError: tuple index out of range" at the start of every
    store-direct forecast with sf_ocean_physics = 2, which 48 h runs then
    selected by default (full CONUS HRRR, --devices 2, 2026-10-21).  Slab 0's
    words are kept; a later slab that built different words is refused,
    because the domain would otherwise start from one slab's arbitrary view.
    """
    host = np.asarray(_as_host(src))
    if host.shape != dst.shape:
        raise PreparedStoreError(
            f"slab {index} built domain carrier {name!r} at shape "
            f"{host.shape}, not its fixed shape {dst.shape}")
    if index == 0:
        dst[...] = host
    elif not np.array_equal(dst.reshape(-1).view(np.uint8), np.ascontiguousarray(host).reshape(-1).view(np.uint8)):
        raise PreparedStoreError(
            f"slab {index} built domain carrier {name!r} with words that "
            "differ from slab 0's; a domain-owned carrier must be "
            "slab-invariant")


def _scatter_rows(dst: np.ndarray, src, j0: int) -> None:
    """Write ``src``'s rows into ``dst`` at ``j0``, inferring the staggering.

    :func:`tilestream.bigdomain._scatter_rows`' rule, and for the same
    reason: the destination row span is the source's own second-to-last
    extent, so a v-staggered field writes ``rows + 1`` rows.
    """
    host = _as_host(src)
    dst[..., j0:j0 + host.shape[-2], :] = host


def _seam_disagreement(dst: np.ndarray, src: np.ndarray, j0: int,
                       rows: int) -> int:
    """Differing values on a y-staggered carrier's SHARED face.

    A y-staggered field's first row at ``j0`` is the same face as the
    previous slab's last row, so it is written twice.  For anything COPIED
    out of the cache that is a duplicate and harmless: both slabs read the
    same number.  For anything a slab COMPUTES it need not be, and the
    failure is specific and nasty -- slab k writes that face as its own
    domain-TOP edge, slab k+1 overwrites it as its own domain-BOTTOM edge,
    and neither is the interior value a whole domain would have produced.
    That is exactly the signature ``tilestream.test_realdata`` records for
    ``y_halo = 0``: one field, wrong in ``nslabs - 1`` rows, by an amount
    small enough to look like weather.

    So the overlap is not assumed to be a duplicate, it is COUNTED, over
    raw bits so that a signed zero or a NaN pair is judged the way the
    parity gate will judge it.  Returns how many values on the shared face
    the second writer would change.
    """
    # ONLY a y-staggered carrier has a shared face.  A mass-height field's
    # row j0 is the first row THIS slab owns and nobody has written it yet,
    # so comparing it against whatever the buffer happens to hold reports a
    # disagreement that does not exist -- measured on a zero-filled store,
    # every mass field scored a full row of false positives.  The staggering
    # is inferred the way the rest of this module infers it: from the
    # source's own height against the rows the slab owns.
    if j0 <= 0 or int(src.shape[-2]) != int(rows) + 1:
        return 0
    existing = dst[..., j0, :]
    incoming = src[..., 0, :]
    if existing.shape != incoming.shape or existing.dtype != incoming.dtype:
        return 0
    if existing.dtype.kind not in ("f", "i", "u"):
        return 0
    from gpuwm.ingest.field_formula import count
    bits = f"i{existing.dtype.itemsize}"
    return count("existing != incoming", existing=existing.view(bits), incoming=incoming.view(bits))


def _plan_slabs(ny: int, rows_per_slab: int) -> tuple[tuple[int, int], ...]:
    """``(j0, rows)`` pairs partitioning ``[0, ny)`` exactly.

    A partition, not an overlay: every mass row is written by exactly one
    slab.  The last slab is short rather than the loop refusing an ny that
    ``rows_per_slab`` does not divide -- ``build_store_by_slabs`` may demand
    divisibility because it also sizes an analytic noise field by it, and
    nothing here does.
    """
    ny = int(ny)
    rows_per_slab = max(1, int(rows_per_slab))
    if ny < 1:
        raise PreparedStoreError(f"a domain of {ny} rows cannot be slabbed")
    out = []
    j0 = 0
    while j0 < ny:
        out.append((j0, min(rows_per_slab, ny - j0)))
        j0 += rows_per_slab
    return tuple(out)


def _stage_prognostics(cached, names, store, first, ny):
    """Read subsequent state rows in parallel directly into their store slots.

    The first slab supplied the exact inventory. Only untouched, non-overlap
    rows may serve as staging. Their full mapped sources have already passed
    the manifest check. Recheck identity after the copy. Physics and carrier
    transforms still run on every row, and overwrite these inputs in place.
    """
    from gpuwm.ingest.host_arrays import put
    from gpuwm.ingest.host_parallel import map_ordered
    from tilestream.hoststore import owning_block

    from tilestream.host_rows import pitched

    def copy_field(name):
        key = "state/" + name
        dst = store.get(key)
        if (dst is None or dst.ndim not in (2, 3) or dst.shape[-2] != ny
                or not (dst.flags.c_contiguous or pitched(dst)) or owning_block(dst) is None):
            return None
        src = cached.verified_array(key)
        if dst.shape != src.shape or dst.dtype != src.dtype:
            return None
        put(dst[..., first:, :], src[..., first:, :], workers=1)        # one type, checked above
        cached._check_unchanged(key)
        return name

    return frozenset(name for name in map_ordered(copy_field, names) if name is not None)


def _upload_rows(runtime, stream, dst, src):
    """Copy the verified rows from their pinned slots to a slab on the card."""
    width = src.shape[-2] * src.shape[-1] * src.dtype.itemsize
    if src.strides[-2] != src.shape[-1] * src.dtype.itemsize:
        row = src.shape[-1] * src.dtype.itemsize
        for k in range(src.nbytes // width):
            runtime.memcpy2DAsync(
                dst.data.ptr + k * width, row,
                src.ctypes.data + (k * src.strides[-3] if k else 0),
                src.strides[-2], row, src.shape[-2],
                runtime.memcpyHostToDevice, stream.ptr)
        return
    pitch = width if src.ndim == 2 else src.strides[0]
    runtime.memcpy2DAsync(dst.data.ptr, width, src.ctypes.data, pitch, width,
                          src.nbytes // width, runtime.memcpyHostToDevice, stream.ptr)


def _slab_state(cfg_slab, coord, base_slab, static_slab, cache_rows,
                state_names, *, staged=()):
    """One slab-height state, carrying the cache's own rows.

    The construction is ``restore_prepared_cache``'s, at slab height:
    ``DomainState`` for the shapes, ``load_base`` for the vertical
    coordinate and the base state, and ``set_map_coriolis`` for the slab's
    own map factors.  Then the prognostics, which is the only part that
    reads the cache.

    THE TWO ARGUMENTS ARE NOT THE SAME KIND OF THING, and an earlier version
    of this docstring said they were.  ``coord`` is the DOMAIN's and is
    passed whole because the eta table has no horizontal extent -- it is
    identical at every row, at any slab height.  ``base_slab`` is the
    domain's base state ALREADY WINDOWED to this slab's rows by
    :func:`_slab_base`, because under terrain the base carries an
    ``(ny, nx)`` dry mass and full 3-D profiles.  The window is the caller's
    to make rather than this function's so that the SAME windowed object
    also reaches ``CachedInitialResult`` -- the state and the physics have
    to agree about which rows the base describes, and building it twice is
    how they would stop agreeing.
    """
    import cupy as cp

    from gpuwm.core.state import DomainState
    from gpuwm.ingest.host_arrays import contiguous
    from gpuwm.state_serialization_contract import DYNAMIC_LIGHTNING_STATE

    state = DomainState(cfg_slab)
    state.load_base(coord, base_slab)
    state.set_map_coriolis(
        static_slab["MAPFAC_M"], static_slab["MAPFAC_U"],
        static_slab["MAPFAC_V"], static_slab["F"], static_slab["E"],
        sina=static_slab["SINALPHA"], cosa=static_slab["COSALPHA"],
        msfv_inv=static_slab.get("MF_VX_INV"))
    stream = cp.cuda.get_current_stream() if staged else None
    try:
        for name in state_names:
            target = getattr(state, name, None)
            if target is None and name in DYNAMIC_LIGHTNING_STATE:
                continue  # zeros of an option this run does not use
            if target is None:
                raise PreparedStoreError(
                    f"the cache carries state/{name} but a slab-height state has "
                    "no such array; the active config does not match the cache")
            rows = cache_rows(name)
            if tuple(rows.shape) != tuple(target.shape) \
                    or rows.dtype != target.dtype:
                raise PreparedStoreError(
                    f"prepared cache state/{name} windowed to {rows.shape} "
                    f"{rows.dtype} against a slab expecting {target.shape} "
                    f"{target.dtype}")
            if name in staged and target.flags.c_contiguous:
                _upload_rows(cp.cuda.runtime, stream, target, rows)
                continue
            # contiguous, not asarray: a row window of a memory-mapped
            # array is a strided VIEW, and a host->device copy of one is either
            # a silent extra copy or a refusal depending on the backend's mood.
            # Made explicit so the cost is visible and the behaviour is not a
            # property of which CuPy is installed.
            target[...] = cp.asarray(contiguous(rows, rows.dtype))
    finally:
        if stream is not None:
            stream.synchronize()
    # Match the resident cache door before any physics or inventory reads.
    # The original base remains in the immutable cache/bundle for identity.
    from gpuwm.core.state import adopt_wrf_theta_carrier
    adopt_wrf_theta_carrier(state)
    return state


class _CachePayload:
    """Row-windowed access to the same mappings whose whole digest was checked.

    Rust hashes immutable C-contiguous mappings in bounded batches. A bridge
    without that additive ABI, or a non-contiguous legacy array, retains the
    original checked full-array read. Coordinate and base arrays use this
    same verification rather than being materialized and hashed again.

    Mappings retain file-backed pages without retaining file descriptors,
    including when a caller keeps an array view after this payload closes.
    Published cache files must remain immutable while mapped. File identity,
    size and timestamps are checked around verification and before reuse,
    so missing or changed payloads are refused. A file whose status time
    alone is new, or that was replaced by an equal copy, is held against its
    manifest digest once more and stays (gpuwm.held_file). Those checks cannot
    protect a mapping against concurrent in-place truncation; cache writers
    publish private completed files by rename and never modify them in place.
    """

    def __init__(self, reader, *, verify: bool = True, log=print):
        self._reader = reader
        self._specs = copy.deepcopy(reader.arrays)
        self._header = copy.deepcopy(getattr(reader, "header", None))
        self._content_sha256 = getattr(reader, "content_sha256", None)
        self._maps: dict = {}
        self._files: dict = {}
        self._verified: set = set()
        self._told = False
        if verify:
            self.verify_all(log=log)

    def _file_identity(self, key):
        from gpuwm.ingest.prepared_cache import (
            PreparedCacheCorruptError, _raise_if_resource_limit)
        from gpuwm.held_file import identity
        try:
            return identity(self._reader.path / self._specs[key]["file"])
        except OSError as exc:
            _raise_if_resource_limit(
                exc, context=f"prepared cache array {key!r}")
            raise PreparedCacheCorruptError(
                f"prepared cache array {key!r} is unreadable") from exc

    def _check_unchanged(self, key):
        from gpuwm.held_file import still_held, what_moved
        from gpuwm.ingest.prepared_cache import PreparedCacheCorruptError
        held = self._files[key]
        found = still_held(held, lambda: self._file_identity(key),
                           lambda now: self._holds_its_digest(key, now))
        if found is None:
            raise PreparedCacheCorruptError(
                f"prepared cache array {key!r} changed during mapped use")
        if found != held:
            self._files[key] = found
            if not self._told:        # one line a payload, however many files were touched
                self._told = True
                print(f"    prepared cache: {self._specs[key]['file']} {what_moved(held, found)}; its checksum is "
                      "unchanged and the run goes on. Further files are checked the same way without a line", flush=True)

    def _holds_its_digest(self, key, found) -> bool:
        """Whether the bytes of ``key`` are the ones its manifest names, read now: those that are mapped, and those of
        another file in its place, which is mapped from here on."""
        from gpuwm.held_file import another_file
        from gpuwm.ingest.prepared_cache import PreparedCacheCorruptError
        if not self._digest_is(key, self._maps[key]):
            return False
        if another_file(self._files[key], found):
            try:
                mapped = self._map_file(key)
            except PreparedCacheCorruptError:
                return False
            if not self._digest_is(key, mapped):
                return False
            self._maps[key] = mapped
        return True

    def _digest_is(self, key, mapped) -> bool:
        from gpuwm.ingest.prepared_cache import _array_sha256
        from gpuwm.ingest.prepared_writer import batch_budget, hash_arrays, native_hasher
        entry = native_hasher()
        digest = (hash_arrays(entry, [mapped], workers=batch_budget()[0])[0]
                  if entry is not None and mapped.flags.c_contiguous else _array_sha256(mapped))
        return digest == self._specs[key]["sha256"]

    def _verify(self, keys):
        from gpuwm.ingest.prepared_cache import (
            PreparedCacheCorruptError, _raise_if_resource_limit)
        from gpuwm.ingest.prepared_writer import (
            batch_budget, hash_arrays, native_hasher)
        for key in keys:
            if key in self._verified:
                self._check_unchanged(key)
        keys = [key for key in keys if key not in self._verified]
        if not keys:
            return
        try:
            entry = native_hasher()
        except OSError as exc:
            _raise_if_resource_limit(exc, context="prepared cache native verifier")
            raise
        workers, budget = batch_budget()
        pending = []
        pending_bytes = 0

        def flush():
            if not pending:
                return
            try:
                hashes = hash_arrays(entry, [self[key] for key in pending], workers=workers)
            except OSError as exc:
                _raise_if_resource_limit(exc, context="prepared cache native verifier")
                raise
            for key, digest in zip(pending, hashes):
                self._check_unchanged(key)
                if digest != self._specs[key]["sha256"]:
                    raise PreparedCacheCorruptError(
                        f"prepared cache array {key!r} fails its manifest")
                self._verified.add(key)
            pending.clear()

        for key in keys:
            mapped = self[key]
            if entry is None or not mapped.flags.c_contiguous:
                self._reader.read_array(key)
                self._check_unchanged(key)
                self._verified.add(key)
                continue
            if pending and (len(pending) >= workers
                            or pending_bytes + mapped.nbytes > budget):
                flush()
                pending_bytes = 0
            pending.append(key)
            pending_bytes += mapped.nbytes
        flush()

    def verify_all(self, *, log=print):
        t0 = time.perf_counter()
        self._verify(sorted(self._specs))
        log(f"    cache payload verified against its manifest: "
            f"{len(self._reader.arrays)} arrays, "
            f"{self._reader.payload_bytes / hoststore_gib():.2f} GiB, "
            f"in {time.perf_counter() - t0:.1f}s")

    def verified_array(self, key):
        self._verify([key])
        return self[key]

    def __getitem__(self, key: str):
        if self._maps.get(key) is None:
            if key not in self._specs:
                raise PreparedStoreError(
                    f"prepared cache is missing array {key!r}")
            before = self._file_identity(key)
            self._maps[key] = self._map_file(key)
            self._files[key] = before
        self._check_unchanged(key)
        return self._maps[key]

    def _map_file(self, key):
        from gpuwm.ingest.prepared_cache import (
            PreparedCacheCorruptError, _raise_if_resource_limit)
        from gpuwm.ingest.prepared_mmap import map_npy_readonly
        spec = self._specs[key]
        try:
            mapped = map_npy_readonly(self._reader.path / spec["file"])
        except (OSError, EOFError, ValueError) as exc:
            _raise_if_resource_limit(
                exc, context=f"prepared cache array {key!r}")
            raise PreparedCacheCorruptError(
                f"prepared cache array {key!r} is unreadable") from exc
        if list(mapped.shape) != list(spec["shape"]) \
                or str(mapped.dtype) != str(spec["dtype"]) \
                or int(mapped.nbytes) != int(spec["nbytes"]):
            raise PreparedCacheCorruptError(
                f"prepared cache array {key!r} maps as {mapped.shape} "
                f"{mapped.dtype} against a manifest declaring "
                f"{spec['shape']} {spec['dtype']}")
        return mapped

    def close(self) -> None:
        self._maps.clear()
        self._files.clear()
        self._verified.clear()

    def read_only_reader(self):
        """An explicit immutable view, leaving the public reader mutable."""
        return _ReadOnlyCacheReader(self)

    def copying_reader(self):
        """Writable independent arrays from the retained verified mappings."""
        return _CopyingCacheReader(self)

    def require_binding(self, path, expected_identity, *, reader=None):
        """Validate the current sealed header before reusing verified maps.

        This never adopts a new mapping based on timestamps. Only this
        payload's already-hashed immutable maps can be reused. A fresh
        header validation and file identity checks refuse changed authority
        or replaced payload files before a slab is built.
        """
        from pathlib import Path
        from gpuwm.ingest.prepared_cache import (
            PreparedCacheReader, PreparedCacheCorruptError)
        if (reader is not None and reader is not self._reader
                or Path(path).resolve() != self._reader.path.resolve()
                or not isinstance(self._reader, PreparedCacheReader)
                or self._content_sha256 is None):
            raise PreparedStoreError(
                "retained prepared payload is bound to a different reader or path")
        current = PreparedCacheReader(path, expected_identity=expected_identity)
        if (current.content_sha256 != self._content_sha256
                or current.header != self._header
                or self._reader.header != self._header
                or current.arrays != self._specs
                or self._reader.arrays != self._specs
                or self._reader.content_sha256 != self._content_sha256):
            raise PreparedCacheCorruptError(
                "prepared cache header changed before retained mapped use")
        self.verify_all(log=lambda _: None)
        return self._reader


class _ReadOnlyCacheReader:
    """A sealed reader's metadata and its retained SHA-verified mappings."""

    def __init__(self, payload):
        self._payload = payload

    def __getattr__(self, name):
        return getattr(self._payload._reader, name)

    def read_array(self, key):
        return self._payload.verified_array(key)

    def verify_all(self):
        from gpuwm.ingest.prepared_cache import PREPARED_CACHE_SCHEMA
        self._payload.verify_all(log=lambda _: None)
        return {
            "schema": PREPARED_CACHE_SCHEMA, "status": "PASS",
            "path": str(self.path.resolve()),
            "content_sha256": self.content_sha256,
            "array_count": len(self.arrays), "payload_bytes": self.payload_bytes,
        }


class _CopyingCacheReader(_ReadOnlyCacheReader):
    """Preserve normal prepared-reader copy semantics without a second hash."""

    def read_array(self, key):
        from gpuwm.ingest import host_arrays
        mapped = self._payload.verified_array(key)
        result = host_arrays.duplicate(mapped)
        self._payload._check_unchanged(key)
        return result


def hoststore_gib() -> int:
    from tilestream import hoststore

    return hoststore.GIB


def _boundaries_from_cache(reader, metadata):
    """The domain's ``LateralBoundaries``, on the HOST and attached to nothing.

    ``restore_prepared_cache`` calls ``attach_lateral_boundaries(state, ...)``
    because it has a state to attach them to.  A streamed run does not: the
    tables are windowed per tile by
    :func:`gpuwm.core.streaming.tile_boundary_tables` and each buffer holds
    only its own edge, which is the single-slot streaming bind.  So they are
    returned as they come off disk -- the whole series, host-side -- and the
    windowing decides what ever reaches the card.
    """
    from gpuwm.ingest.prepared_cache import _reader_boundaries

    return _reader_boundaries(reader)


def default_slab_rows(nx: int, ny: int) -> int:
    """The existing column-bound fallback when no card budget is known.

    Known budgets price the established 64-row ceiling and shrink it before
    construction. An unread card retains the original column bound, so a
    wider requested grid cannot silently enlarge an unpriced allocation.
    """
    from gpuwm.config import DEFAULT_COLUMN_CHUNK
    nx, ny = int(nx), int(ny)
    if nx < 1 or ny < 1:
        raise PreparedStoreError("prepared-store dimensions must be positive")
    return min(64, ny, max(1, DEFAULT_COLUMN_CHUNK // nx))


def maximum_slab_rows(nx: int, ny: int) -> int:
    """The established loader ceiling, before a known memory budget shrinks it."""
    if int(nx) < 1 or int(ny) < 1:
        raise PreparedStoreError("prepared-store dimensions must be positive")
    return min(64, int(ny))


def _plan_loader_slabs(ny: int, rows_per_slab: int, template_rows: int):
    """Partition every row once, retaining a fixed-height last template."""
    if not template_rows:
        return _plan_slabs(ny, rows_per_slab)
    tail = min(int(ny), max(1, int(template_rows)))
    if tail > int(rows_per_slab):
        raise PreparedStoreError(
            "the retained template exceeds the admitted slab height, "
            "which would allocate an unpriced device state")
    prefix = int(ny) - tail
    return (() if prefix == 0 else _plan_slabs(prefix, rows_per_slab)) + ((prefix, tail),)


def _store_boundaries(reader, metadata, boundary_source=None):
    """The host series, eager at a seal and lazy at a preparation head.

    Check the declared schedule without reading future intervals. A head
    contains only start-state arrays; opening its boundary arrays eagerly
    would wait for the whole preparation instead of the model's next seam.
    """
    lbc = metadata.get("lbc") or {}
    intervals = lbc.get("intervals")
    if boundary_source is None:
        if reader.header.get("status") == "HEAD" and intervals is not None:
            raise PreparedStoreError(
                "a prepared head's host store requires its streamed boundary "
                "source: later boundary arrays do not exist at the head")
        return (None if intervals is None else
                _boundaries_from_cache(reader, metadata))
    bounds = getattr(boundary_source.intervals, "bounds", ())
    if intervals is None or [list(map(float, row)) for row in bounds] != [
            [float(row["start_seconds"]), float(row["end_seconds"])]
            for row in intervals]:
        raise PreparedStoreError(
            "streamed boundary schedule differs from the prepared host "
            "store's declared intervals")
    for name in ("spec_bdy_width", "spec_zone", "relax_zone"):
        if int(getattr(boundary_source, name)) != int(lbc[name]):
            raise PreparedStoreError(
                f"streamed boundary {name} differs from the prepared host "
                "store, which would apply forcing to different edge cells")
    fields = getattr(boundary_source.intervals, "fields", None)
    if fields is not None and any(
            sorted(fields) != sorted(row["fields"]) for row in intervals):
        raise PreparedStoreError(
            "streamed boundary fields differ from the prepared host store, "
            "which would omit or replace its declared forcing carriers")
    return boundary_source


def _domain_lake_receipt(receipts):
    """Describe all rows loaded into the store, including an empty last slab."""
    from gpuwm.ingest.lake_state import publish_receipt

    active = [r for r in receipts if r.get("status") != "no_lake_cells"]
    if not active:
        return receipts[0]
    if len(active) == 1:
        return active[0]
    if all(r.get("status") == "outside_source_coverage" for r in active):
        # The loader partitions the domain without overlap. Outside source
        # coverage the per-source counts are all zero, even for the union.
        row = dict(active[0], target_cells=sum(r["target_cells"] for r in active))
        row.pop("receipt_path", None)
        return publish_receipt(row)
    if all("target_cells" not in r and r == active[0] for r in active):
        return active[0]
    # Analysis days, source choices and fallback reasons can differ by
    # slab. Preserve those records instead of assigning one to every lake.
    result = {"schema": "gpuwm.lake-init.v1", "status": "by_slab",
              "requested": active[0].get("requested"), "slabs": receipts}
    if all("target_cells" in r for r in active):
        result["target_cells"] = sum(r["target_cells"] for r in active)
    return result


def _own_rows(host: np.ndarray, south: int, rows: int, height: int):
    """The rows a slab owns, off an array built ``south`` rows further south.

    ``height`` is the slab state's own ny.  A slab built at exactly its own
    rows hands its array over whole.
    """
    if not south and int(height) == int(rows):
        return host
    staggered = int(host.shape[-2]) - int(height)
    return host[..., int(south):int(south) + int(rows) + staggered, :]


def _allocate_pinned_fields(requests, allocate, *, block_limit=512 << 20):
    """Group adjacent store fields without padding or changing their shapes.

    Many fields are single planes. Allocate the exact total already admitted,
    in bounded blocks, so a wide inventory needs far fewer hostAlloc calls.
    Views keep their PinnedBlock alive for DMA. A single larger field still
    occupies one allocation, as before.
    """
    pending = []
    size = 0

    def flush():
        block = allocate((size,), np.uint8)
        for offset, length, shape, dtype in pending:
            yield block[offset:offset + length].view(dtype).reshape(shape)

    for shape, dtype in requests:
        dtype = np.dtype(dtype)
        length = int(np.prod(shape)) * dtype.itemsize
        if not length or dtype.hasobject:
            raise PreparedStoreError("pinned store fields must be nonempty numeric arrays")
        if pending and (size + length > block_limit or size % dtype.alignment
                        or (size % 64 and length % 64 == 0)):
            yield from flush()
            pending.clear()
            size = 0
        pending.append((size, length, shape, dtype))
        size += length
    if pending:
        yield from flush()


def _download_to_store(runtime, stream, dst, src, j0, rows):
    """Copy a contiguous slab to its final pinned rows, one pitch per plane.

    Only called for a page-locked destination and a device source retained
    through the stream fence. Shared y-faces still use the checked seam path.
    No dtype conversion or unchecked pointer geometry is allowed here.
    """
    from tilestream.host_rows import pitched
    if (src.ndim < 2 or src.shape[:-2] != dst.shape[:-2]
            or src.shape[-1] != dst.shape[-1] or src.shape[-2] != rows
            or src.dtype != dst.dtype or not src.flags.c_contiguous
            or not (dst.flags.c_contiguous or pitched(dst)) or not dst.flags.writeable
            or not src.size or j0 < 0 or rows <= 0 or j0 + rows > dst.shape[-2]):
        return False
    row_bytes = src.shape[-1] * src.dtype.itemsize
    width = rows * row_bytes
    if not dst.flags.c_contiguous:
        stride = dst.strides[-2]
        for k in range(src.nbytes // width):
            runtime.memcpy2DAsync(
                dst.ctypes.data + (k * dst.shape[-2] + j0) * stride, stride,
                src.data.ptr + k * width, row_bytes, row_bytes, rows,
                runtime.memcpyDeviceToHost, stream.ptr)
        return True
    pitch = dst.shape[-2] * row_bytes
    runtime.memcpy2DAsync(dst.ctypes.data + j0 * row_bytes, pitch,
                          src.data.ptr, width, width, src.nbytes // width,
                          runtime.memcpyDeviceToHost, stream.ptr)
    return True


class _StoreFill:
    """Pinned full-domain host arrays, filled from slab-height states."""

    def __init__(self, nz, ny, nx, *, inventory_fn, budget_bytes, log, direct=False, padded=False):
        self.padded = padded
        self.direct = direct
        self.shape = (int(nz), int(ny), int(nx))
        self.inventory_fn = inventory_fn
        self.budget_bytes = budget_bytes
        self.log = log
        self.store: dict = {}
        self.geography: dict = {}
        self.scalars: dict = {}
        self.seen: set = set()
        self.seams: dict = {}
        self.allocated = False
        self.planned_bytes = 0
        self.fire_roughness = None      # of a fire that is started after the rows (gpuwm.core.fire_rows)

    def take(self, state, index: int, j0: int, rows: int, *, south: int = 0,
             height: int | None = None) -> None:
        """Keep rows ``[j0, j0 + rows)`` of the domain, off slab ``index``.

        ``state`` is ``height`` rows tall (default: exactly ``rows``) and
        its row ``south`` is the domain's row ``j0``: the rows around a
        slab's own only gave its stencils their neighbours.
        """
        from tilestream import driver as tdriver
        from tilestream import hoststore
        from tilestream import physics_inventory as physinv

        nz, ny, nx = self.shape
        rows = int(rows)
        height = rows if height is None else int(height)
        store, geo_store = self.store, self.geography
        seen, seams = self.seen, self.seams
        from gpuwm.core.fire_rows import FIRE_COMES_LATER
        fire_rows = FIRE_COMES_LATER.get()
        # The RUN's inventory rule, not the plain carrier one: the store and
        # the tile buffers have to be built by the same rule or TiledRun
        # refuses the pair, and REFL_10CM is the key the two disagreed on.
        # ``names=None`` because a slab reveals the manifest rather than
        # being asked for a known one -- streaming_inventory takes the
        # argument, carrier_inventory defaults it, and the call has to be
        # right for whichever rule a caller passes.
        inv = self.inventory_fn(state, None)
        ginv = tdriver.geography_inventory(state)
        # Sea ice is switched on by the DOMAIN's ocean ice (gpuwm.ocean.seaice
        # .initialize), but each slab initializes only its own rows: a slab
        # whose activation differs from slab 0's restarts the build with the
        # domain's answer (store_from_prepared_cache), so every slab carries
        # the carriers and values a whole-domain build gives every column.
        from gpuwm.ocean.seaice import DOMAIN_OCEAN_ICE
        slab_ice = "fields/ice_volume" in inv
        if index == 0:
            self.first_slab_ice = slab_ice
        elif slab_ice != self.first_slab_ice and not DOMAIN_OCEAN_ICE.get():
            raise _SlabIceDisagreement(
                f"slab {index} {'holds' if slab_ice else 'lacks'} ocean ice that slab 0 "
                f"{'lacks' if slab_ice else 'holds'}")
        if not self.allocated:
            self.allocated = True
            manifest = hoststore.manifest_from_arrays(
                inv, nz, height, nx, square_slab=True)
            geo_shapes = {
                name: (tuple(arr.shape[:-2])
                       + (ny + (int(arr.shape[-2]) - height),
                          int(arr.shape[-1])))
                for name, arr in ginv.items()}
            # THE WHOLE REQUEST, BEFORE THE FIRST BYTE OF IT IS TAKEN.
            from tilestream.host_rows import backing_shape, logical
            requests = [(spec.shape(nz, ny, nx), spec.dtype) for spec in manifest]
            if self.padded:
                requests = [
                    (shape if spec.name.startswith("fire/") or spec.fixed_shape is not None
                     else backing_shape(shape, dtype, ny, nx), dtype)
                    for spec, (shape, dtype) in zip(manifest, requests)]
            planned = sum(int(np.prod(shape)) * np.dtype(dtype).itemsize
                          for shape, dtype in requests)
            planned += sum(int(np.prod(shape))
                           * np.dtype(ginv[name].dtype).itemsize
                           for name, shape in geo_shapes.items())
            self.planned_bytes = planned
            mixed = hoststore.check_allocatable(
                planned, budget_bytes=self.budget_bytes, allow_pageable=True)

            def allocate(shape, dtype):
                if mixed:
                    from tilestream.gather import transfer_empty
                    return transfer_empty(shape, dtype)
                return hoststore.alloc_pinned_array(shape, dtype)

            self.log(f"    store: {planned / hoststore.GIB:.2f} GiB "
                f"{'mixed' if mixed else 'pinned'} "
                f"({len(manifest)} carriers + {len(geo_shapes)} geography), "
                "budget checked")
            requests.extend((shape, np.dtype(ginv[name].dtype))
                            for name, shape in geo_shapes.items())
            # Preserve per-field pin admission for mixed stores. Grouping
            # fields there could change which transfers need blocking copies.
            arrays = (_allocate_pinned_fields(requests, allocate)
                      if self.direct and not mixed else
                      (allocate(shape, dtype) for shape, dtype in requests))
            for spec in manifest:
                store[spec.name] = logical(next(arrays), spec.shape(nz, ny, nx))
            self.domain_carriers = {spec.name for spec in manifest
                                    if spec.fixed_shape is not None}
            for name in geo_shapes:
                geo_store[name] = next(arrays)
            self.scalars = physinv.carrier_scalars(state)

        stream = None
        if self.direct:
            import cupy as cp
            runtime = cp.cuda.runtime
            if not getattr(runtime, "is_hip", False) and hasattr(runtime, "memcpy2DAsync"):
                stream = cp.cuda.get_current_stream()

        def keep(name, arr, dst):
            if (stream is not None and isinstance(arr, cp.ndarray)
                    and hoststore.owning_block(dst) is not None
                    and _download_to_store(runtime, stream, dst, arr, j0, rows)):
                return
            host = _own_rows(_as_host(arr), south, rows, height)
            disagreed = _seam_disagreement(dst, host, j0, rows)
            if disagreed:
                seams[name] = seams.get(name, 0) + disagreed
            _scatter_rows(dst, host, j0)

        try:
            for name, arr in inv.items():
                if name not in store:
                    raise PreparedStoreError(
                        f"slab {index} produced carrier {name!r} that slab 0 did "
                        "not; the manifest is not slab-invariant")
                if name in self.domain_carriers:
                    _hold_domain_carrier(store[name], arr, name, index)
                else:
                    keep(name, arr, store[name])
                seen.add(name)
            for name, arr in ginv.items():
                keep(name, arr, geo_store[name])
            if fire_rows:
                if self.fire_roughness is None:
                    self.fire_roughness = np.empty((ny, nx), dtype=np.float32)
                _scatter_rows(self.fire_roughness, _own_rows(_as_host(fire_rows[-1]), south, rows, height), j0)
                fire_rows.clear()
        finally:
            # inv and ginv own the sources until the final DMA completes,
            # including on a validation error in a later carrier.
            if stream is not None:
                stream.synchronize()

    def require_agreeing_seams(self) -> None:
        seams = self.seams
        if seams:
            # Not a warning.  A carrier whose shared face disagrees between the
            # two slabs that own it is wrong in nslabs - 1 rows by construction,
            # and it is wrong by an amount that looks like weather rather than
            # like a bug -- which is precisely why it must stop the load rather
            # than annotate it.  The fix is a y-halo on the offending carrier,
            # not a smaller tolerance.
            detail = ", ".join(f"{name} ({count} values)"
                               for name, count in sorted(seams.items()))
            raise PreparedStoreError(
                "these y-staggered carriers disagree with themselves on the "
                f"faces two slabs share: {detail}.  A y-staggered field's first "
                "row is the previous slab's last row, so a carrier the physics "
                "COMPUTES rather than copies is written there twice -- once as "
                "one slab's top edge and once as the next slab's bottom edge, "
                "and neither is the interior value the whole domain would have "
                "produced.  Slabbing this cache needs a y-halo for those "
                "carriers before its store can be trusted.")

    def missing(self) -> tuple:
        return tuple(sorted(set(self.store) - self.seen))


def _store_from_prepared_cache_once(path, *, expected_identity, cfg, static,
                              landuse_attrs, grid, valid_time,
                              rows_per_slab: int | None = None,
                              budget_bytes: int | None = None,
                              verify_payload: bool = True,
                              center_lat=None, constant_glw_wm2=None,
                              inventory_fn=None, physics_initializer=None,
                              state_initializer=None,
                              reader=None, boundary_source=None,
                              cache_payload=None,
                              retain_template_rows: int | None = None,
                              column_chunk: int | None = None,
                              after_rows=None,
                              visit=None, template=None,
                              log=print) -> PreparedStore:
    """Load a prepared cache into pinned host arrays, slab by slab.

    ``after_rows(fill, template, log)`` adds what is laid over the whole
    domain (a fire's own grid) to the store its rows were kept in.

    With ``visit`` (:func:`walk_prepared_slabs`) nothing is loaded: each slab
    is built as ever and handed over, and ``template`` stands for the last.

    An omitted row count uses :func:`default_slab_rows`, whose bounded
    column count keeps a wide grid's initialization within the same memory
    contract its tiles are planned against. Explicit counts remain available
    to partition/parity probes and callers with their own priced policy.
    The last slab stays on the card as the template: one row, unless
    ``retain_template_rows`` names more (0: whatever the partition leaves).

    ``physics_initializer`` optionally initializes a caller's existing
    physics contract on each row window. It receives the same inputs as
    ``initialize_prepared_physics`` plus ``row_start`` and ``domain_rows``
    for windowing caller-owned setup fields. The default is unchanged.

    ``state_initializer`` optionally builds each slab's atmosphere in place
    of the cache's own rows: a nest born mid-run from its live parent
    (``gpuwm run --met-em`` with ``fine_input_stream = 2``) takes only its
    ground and its land surface from the cache.  It receives the slab's
    ``cfg``, the shared ``coord``, the slab's windowed ``base`` and
    ``static``, and ``row_start``, and returns a slab-height state on that
    ground.  The default reads the cache, unchanged.

    ``reader`` may be the checked start-state reader of a chained head.
    Its ``boundary_source`` is retained lazily on the host, so each tile
    takes a checked interval only when the model reaches that seam.

    ``cache_payload`` may retain a sealed direct preflight's already-hashed
    immutable mappings. Its reader, current header and file identities must
    still match. Other callers keep the ordinary verification path.

    No domain-shaped device array is ever allocated.  The peak device
    residency is one slab's state plus its physics; the peak HOST transient
    beyond the store itself is one full-domain array, because that is the
    unit ``PreparedCacheReader`` can verify against its digest.

    The budget guard is ``build_store_by_slabs``' and runs in the same place:
    the whole request is priced from the manifest the first slab reveals, and
    :func:`tilestream.hoststore.check_allocatable` refuses BEFORE the first
    ``alloc_pinned_array``.  A guard that fires on the way up has already
    taken most of what it is refusing, and pinned pages cannot be swapped.

    ``inventory_fn`` IS THE RULE THE TILE BUFFERS ARE BUILT BY, and it is a
    parameter rather than a literal so that the store and the buffers cannot
    be given two different ones.  It defaults to
    :func:`gpuwm.core.streaming.streamed_store_inventory` -- the exact
    callable ``store_domain_builder`` and ``prepared_domain_builder`` hand
    :func:`gpuwm.core.streaming.attach` -- and :class:`tilestream.driver.
    TiledRun` compares the two inventories key for key before it steps.
    Harvesting each slab with ``physics_inventory.carrier_inventory``
    instead cost the store exactly one carrier: ``scratch/refl_10cm`` is
    REBUILT scratch, excluded from the plain manifest BY CONSTRUCTION, so
    ``prime_lazy_carriers`` allocated it on every slab and nothing collected
    it.  MEASURED, before the first step: ``TiledRunError: tile state
    inventory [143] != store inventory [142] ... in TILE not in STORE:
    ['scratch/refl_10cm']``.
    """
    import cupy as cp

    from gpuwm.config import piece_of
    from gpuwm.core.streaming import (prime_lazy_carriers,
                                      streamed_store_inventory)
    from gpuwm.ingest.hrrr_physics import initialize_prepared_physics
    from gpuwm.ingest.prepared_cache import (CachedInitialResult,
                                             PreparedCacheReader,
                                             surface_as_read)
    from tilestream import realdata as _realdata

    nz, ny, nx = int(cfg.nz), int(cfg.ny), int(cfg.nx)
    if rows_per_slab is None:
        from gpuwm.core.resident_admission import device_free_bytes
        rows_per_slab = (default_slab_rows(nx, ny) if device_free_bytes() is None
                         else maximum_slab_rows(nx, ny))
        if retain_template_rows is None:
            retain_template_rows = 1
    # The template stays on the card for the whole run, and one row carries all that is read off it.  THE BREAKAGE: a
    # caller that named its slab height and no template kept its last slab. 777 x 697 x 49 in two tiles held 295 rows
    # of state and physics beside a plan of 12.0 GiB, and the run filled a 16 GB card.
    template_rows = 1 if retain_template_rows is None else retain_template_rows
    if cache_payload is not None:
        if boundary_source is not None:
            raise PreparedStoreError(
                "a streamed head cannot reuse a sealed retained payload")
        reader = cache_payload.require_binding(
            path, expected_identity, reader=reader)
    elif reader is None:
        reader = PreparedCacheReader(path, expected_identity=expected_identity)
    metadata = reader.header["metadata"]
    if boundary_source is not None or reader.header.get("status") == "HEAD":
        _store_boundaries(reader, metadata, boundary_source)

    from gpuwm.core.grid import BaseState, VerticalCoord

    cached = (cache_payload if cache_payload is not None
              else _CachePayload(reader, verify=False, log=log))
    coord_values = dict(metadata["coord_scalars"])
    for name in metadata["coord_arrays"]:
        coord_values[name] = cached.verified_array(f"coord/{name}")
    coord = VerticalCoord(**coord_values)
    base_values = dict(metadata["base_scalars"])
    for name in metadata["base_arrays"]:
        base_values[name] = cached.verified_array(f"base/{name}")
    base = BaseState(**base_values)

    state_names = list(metadata["state_names"])
    surface_names = list(metadata.get("surface_fields", []))
    met_names = list(metadata["met_fields"])

    # Resolved once, here, so every slab is harvested by the same object the
    # buffers will be built by; see the docstring for the one carrier the
    # plain carrier inventory silently left out of the store.
    inventory_fn = (streamed_store_inventory() if inventory_fn is None
                    else inventory_fn)

    # THE SLAB'S DEVICE PEAK, PRICED BEFORE ITS CONSTRUCTOR.  The budget
    # guard below prices the pinned HOST store; nothing priced the slab
    # state, its physics and its carriers on the card, so an explicit
    # rows_per_slab=1024 at 1792x1024x55 mp=18 built a full-size state on the
    # card and stopped in a CUDA out-of-memory.  The slab is priced as the
    # tile planner prices the loader, and a slab too tall for the card's
    # free memory is loaded in the tallest slab that fits (the height
    # partitions the same cache bytes and changes no operand), or refused by
    # name when not even one row fits.
    from gpuwm.core.resident_admission import admitted_slab_rows

    if retain_template_rows is not None:
        from gpuwm.core.resident_admission import device_free_bytes
        if device_free_bytes() is None:
            rows_per_slab = min(rows_per_slab, default_slab_rows(nx, ny))

    rows_per_slab = admitted_slab_rows(
        cfg, min(max(1, int(rows_per_slab)), ny), p_top=float(base.p_top),
        log=log, column_chunk=column_chunk)

    slabs = _plan_loader_slabs(ny, rows_per_slab, template_rows)
    log(f"    {len(slabs)} row slabs of <= {rows_per_slab} rows, "
        f"{len(state_names)} prognostics + {len(surface_names)} surface "
        f"+ {len(met_names)} met from the cache")
    if verify_payload:
        cached.verify_all(log=log)

    hydrometeors = MappingProxyType(
        dict(metadata.get("hydrometeor_initialization", {})))
    cen_lat = (float(getattr(grid, "cen_lat", grid.ref_lat))
               if center_lat is None else float(center_lat))

    from tilestream.host_rows import enabled, storage_bytes
    fill = _StoreFill(nz, ny, nx, inventory_fn=inventory_fn, padded=enabled(cfg),
                      budget_bytes=budget_bytes, log=log, direct=True)
    staged = frozenset()
    lake_receipts = []
    from gpuwm.core import sea_windows, wind_windows
    from gpuwm.hydro.windows import rows_of
    # The turbines are placed once, on the whole domain; every slab works those on its rows.
    wind_farm = wind_windows.place_farm(cfg, grid)
    from gpuwm.fddaobs import forecast as observations
    # So are the reports of observation nudging: the first slab brings the domain's corner.
    reports = observations.ComingInParts.of(cfg)
    # The sea temperature and ice of every forcing time are the whole domain's; every slab gives its rows of the start.
    sea = sea_windows.DomainSea.in_slabs(cfg)
    # One ocean for the domain, made once every slab's fields stand in the store.
    from gpuwm.ocean import windows as ocean_windows
    ocean = ocean_windows.awaited(cfg, grid.latlon_mass)

    for index, (j0, rows) in enumerate(slabs):
        t0 = time.perf_counter()
        if visit is not None and index == len(slabs) - 1:
            place = wind_windows.Place.rows(j0, int(rows), nx)
            with wind_windows.within(wind_farm, place), sea_windows.within(sea, place):
                visit(template, index, j0, rows)
            break
        cfg_slab = piece_of(cfg, ny=int(rows))
        static_slab = _window_mapping(static, j0, rows, ny)
        met_slab = SimpleNamespace(fields=MappingProxyType({
            name: _row_window(cached[f"met/{name}"], j0, rows, ny)
            for name in met_names}), water_temperature_receipt=metadata.get("water_temperature"))
        surface_slab = SimpleNamespace(fields=MappingProxyType(dict(surface_as_read(
            {name: _row_window(cached[f"surface/{name}"], j0, rows, ny) for name in surface_names},
            identity=reader.header["identity"], cfg=cfg, met_fields=met_slab.fields, static=static_slab))))
        grid_slab = _realdata.window_grid(grid, 0, j0, nx, int(rows))

        # The base state is windowed exactly as the statics are, and for
        # exactly the same reason: with terrain it is domain-SHAPED, so a
        # slab handed the whole thing dies inside load_base's dev[...]
        # assignment.  Built ONCE per slab and used twice -- the state and
        # the physics must agree about which rows the base describes.
        base_slab = _slab_base(base, j0, rows, ny)

        if state_initializer is None:
            state = _slab_state(
                cfg_slab, coord, base_slab, static_slab,
                lambda name: _row_window(
                    (fill.store if name in staged else cached)[f"state/{name}"], j0, rows, ny),
                state_names, staged=staged)
        else:
            state = state_initializer(cfg_slab, coord, base_slab, static_slab, row_start=j0)
        result = CachedInitialResult(
            state=state, coord=coord, base=base_slab,
            surface_pressure=_row_window(
                cached["result/surface_pressure"], j0, rows, ny),
            surface_qv=_row_window(
                cached["result/surface_qv"], j0, rows, ny),
            surface_temperature=(
                _row_window(cached["result/surface_temperature"], j0, rows, ny)
                if "result/surface_temperature" in reader.arrays else None),
            hydrometeor_initialization=hydrometeors)
        # center_lat is the DOMAIN's, passed rather than re-derived:
        # initialize_landuse reads it for the LANDUSE.TBL season, and a slab
        # that used its own centre would pick a different season for the same
        # column depending on which slab it landed in.
        physics_args = (
            result, cfg_slab, met_slab, surface_slab, static_slab,
            landuse_attrs, grid_slab, valid_time)
        physics_kwargs = dict(
            center_lat=cen_lat, constant_glw_wm2=constant_glw_wm2)
        place = wind_windows.Place.rows(j0, int(rows), nx)
        with (wind_windows.within(wind_farm, place), sea_windows.within(sea, place), observations.within(reports, place),
              rows_of(grid), ocean_windows.within(ocean, place)):
            if physics_initializer is None:
                initialize_prepared_physics(*physics_args, **physics_kwargs)
            else:
                physics_initializer(
                    *physics_args, **physics_kwargs,
                    row_start=j0, domain_rows=ny)
        lake = getattr(getattr(state, "physics", None), "lake_initialization_receipt", None)
        if lake is not None:
            lake_receipts.append(lake)
        _complete_slab_topo_wind(state, cfg, static, base, j0, rows, ny)
        # Do not retain result/state through this call tuple into the next slab.
        del physics_args
        # Exactly where the resident road primes the DOMAIN before attach
        # (prepared_domain_builder), and for the same reason: REFL_10CM and
        # the other lazily-allocated slots are absent from a state that has
        # never stepped, so a store built without them has nowhere for the
        # tiles' windows to join and the first due history frame is refused
        # an hour into an otherwise healthy forecast.  Primed per slab so
        # the full-domain store carries the slot the buffers carry.
        prime_lazy_carriers(state, cfg_slab)

        if visit is not None:
            with wind_windows.within(wind_farm, place), sea_windows.within(sea, place):
                visit(state, index, j0, rows)
        else:
            fill.take(state, index, j0, rows)
        if (visit is None and index == 0 and len(slabs) > 1 and verify_payload
                and state_initializer is None and not getattr(cp.cuda.runtime, "is_hip", False)
                and hasattr(cp.cuda.runtime, "memcpy2DAsync")):
            staged = _stage_prognostics(cached, state_names, fill.store, rows, ny)

        if index == len(slabs) - 1:
            # Kept, not rebuilt: the last slab already carries the scheme
            # adapters, the eta table and the ndim < 2 setup arrays that
            # prepared_tile_state_factory reads off "the domain", and every
            # one of those is the same at any height.  See PreparedStore.
            template = state
        else:
            del state
        del result
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        log(f"    slab {index + 1}/{len(slabs)} rows {j0}..{j0 + rows} "
            f"in {time.perf_counter() - t0:.1f}s")

    if visit is not None:
        cached.close()
        return None
    if lake_receipts:
        template.physics.lake_initialization_receipt = _domain_lake_receipt(lake_receipts)
    fill.require_agreeing_seams()
    if after_rows is not None:
        after_rows(fill, template, log)
    # Read the same mappings verified above. SideBoundary takes a private
    # immutable copy, so closing the mapping registry is safe. Recheck file
    # identities after the last consumer to reject a replacement mid-copy.
    boundaries = _store_boundaries(
        cached.read_only_reader() if verify_payload else reader, metadata, boundary_source)
    # A start prepared before 3.1.4 gets the numbers of its edge as it is read.
    from gpuwm.ingest.edge_numbers import number_sealed_edge
    boundaries = number_sealed_edge(cfg, boundaries, coord=coord, base=base)
    if verify_payload:
        cached.verify_all(log=lambda _: None)
    cached.close()
    store, geo_store, scalars = fill.store, fill.geography, fill.scalars
    if ocean is not None:
        latitude, longitude = grid.latlon_mass()
        ocean_windows.made_from_store(ocean, cfg, grid, store, geo_store, latitude=latitude, longitude=longitude,
                                      start_time=valid_time)
    missing = fill.missing()
    receipt = MappingProxyType({
        "schema": "gpuwm-prepared-store-v1",
        "status": "LOADED",
        "path": str(reader.path.resolve()),
        "content_sha256": reader.content_sha256,
        "payload_bytes": reader.payload_bytes,
        "slabs": len(slabs),
        "rows_per_slab": int(rows_per_slab),
        "template_rows": int(slabs[-1][1]),
        "carriers": len(store),
        "geography": len(geo_store),
        "store_bytes": int(sum(storage_bytes(a) for a in store.values())),
        "geography_bytes": int(sum(a.nbytes for a in geo_store.values())),
        "missing": missing,
    })
    return PreparedStore(
        store=store, geography=geo_store, scalars=scalars, template=template,
        # THE WHOLE-DOMAIN base, deliberately, and never a slab's: the
        # windowed copies exist only to build the slabs above, and a
        # consumer that reads bundle.base wants the domain's dry mass and
        # profiles -- publishing the last slab's would be a base state
        # silently one slab tall.
        coord=coord, base=base, boundaries=boundaries, missing=missing,
        receipt=receipt)


def walk_prepared_slabs(path, bundle, visit, **kwargs):
    """Build the row slabs of a loaded store from its prepared cache again, one after another.

    ``visit(state, index, j0, rows)`` gets each slab with its physics, as the
    loader held it before it kept its rows; ``bundle`` is what the loader
    returned and its template comes last, itself and not a second one.
    ``kwargs`` are the loader's own.  The store is not touched here.  The
    digital filter needs this: a domain in tiles has no state on the card
    that remembers what its physics was started with.  Returns what lays the
    domain's fire over its finished rows, as the loader's ``after_rows``;
    ``None`` without a fire.
    """
    from gpuwm.core.fire_rows import fire_after_rows
    from gpuwm.ocean.seaice import DOMAIN_OCEAN_ICE

    for name in ("budget_bytes", "cache_payload", "verify_payload", "retain_template_rows"):
        kwargs.pop(name, None)
    kwargs.setdefault("log", lambda line: None)
    # The payload was verified when the store was loaded; the sea ice model is on or off as it was then.
    token = DOMAIN_OCEAN_ICE.set("fields/ice_volume" in bundle.store)
    try:
        with fire_after_rows(kwargs.get("cfg"), kwargs.get("grid")) as lay_fire:
            _store_from_prepared_cache_once(
                path, visit=visit, template=bundle.template, verify_payload=False,
                retain_template_rows=int(bundle.receipt["template_rows"]), **kwargs)
    finally:
        DOMAIN_OCEAN_ICE.reset(token)
    return lay_fire


class _SlabIceDisagreement(PreparedStoreError):
    """Row slabs disagree on whether the sea ice model is on (see the loop)."""


def store_from_slab_states(cfg, *, coord, base, boundaries, slab_state,
                           halo_rows: int = 0, rows_per_slab: int | None = None,
                           budget_bytes: int | None = None, column_chunk=None,
                           inventory_fn=None, source: str = "",
                           after_rows=None, plan: list | None = None,
                           log=print) -> PreparedStore:
    """A pinned host store filled from slabs any input builds for itself.

    The road :func:`store_from_prepared_cache` takes, for an input that is
    not a prepared cache (a WRF input file).  ``slab_state(j0, rows)``
    returns a state of ``rows`` rows starting at the domain's row ``j0``
    with its physics attached; nothing of the domain's size is put on the
    card.  ``halo_rows`` builds each slab that many rows further on either
    side, where the domain has them, and keeps only its own; ``rows_per_slab``
    counts them.  A start that
    reads its neighbours (WRF's start-up vertical velocity) then gives every
    row the word a whole-domain build gives it.  ``after_rows`` is
    :func:`store_from_prepared_cache`'s.  ``plan`` receives the ``(j0, rows)``
    of the slabs, for :func:`walk_slab_states`.
    """
    from gpuwm.ocean.seaice import DOMAIN_OCEAN_ICE

    def build():
        return _store_from_slab_states_once(
            cfg, coord=coord, base=base, boundaries=boundaries,
            slab_state=slab_state, halo_rows=int(halo_rows),
            rows_per_slab=rows_per_slab, budget_bytes=budget_bytes,
            column_chunk=column_chunk, inventory_fn=inventory_fn,
            source=source, after_rows=after_rows, plan=plan, log=log)

    try:
        return build()
    except _SlabIceDisagreement:
        # Leave the handler before retrying. While the exception is active,
        # its traceback retains every slab local, including the entire pinned
        # store whose budget the retry is about to request again.
        pass
    gc.collect()
    token = DOMAIN_OCEAN_ICE.set(True)
    try:
        return build()
    finally:
        DOMAIN_OCEAN_ICE.reset(token)


def _store_from_slab_states_once(cfg, *, coord, base, boundaries, slab_state,
                                 halo_rows, rows_per_slab, budget_bytes,
                                 column_chunk, inventory_fn, source, after_rows, plan, log):
    import cupy as cp

    from gpuwm.config import piece_of
    from gpuwm.core.resident_admission import admitted_slab_rows
    from gpuwm.core.streaming import (prime_lazy_carriers,
                                      streamed_store_inventory)

    nz, ny, nx = int(cfg.nz), int(cfg.ny), int(cfg.nx)
    asked = default_slab_rows(nx, ny) if rows_per_slab is None else int(rows_per_slab)
    # The card holds the slab with the rows around it, so the height asked
    # for and priced is that one; what is kept is the rest.
    admitted = admitted_slab_rows(
        cfg, min(ny, max(asked, 1 + 2 * halo_rows)), p_top=float(base.p_top),
        log=log, column_chunk=column_chunk)
    slabs = _plan_loader_slabs(ny, max(1, admitted - 2 * halo_rows), 1)
    if plan is not None:
        plan[:] = slabs
    log(f"    {len(slabs)} row slabs of <= {max(rows for _, rows in slabs)} "
        f"rows{' from ' + source if source else ''}")
    from tilestream.host_rows import enabled, storage_bytes
    fill = _StoreFill(
        nz, ny, nx, budget_bytes=budget_bytes, log=log, padded=enabled(cfg),
        inventory_fn=(streamed_store_inventory() if inventory_fn is None
                      else inventory_fn))
    template = None
    lake_receipts = []
    for index, (j0, rows) in enumerate(slabs):
        t0 = time.perf_counter()
        first = max(0, j0 - halo_rows)
        height = min(ny, j0 + rows + halo_rows) - first
        state = slab_state(first, height)
        prime_lazy_carriers(state, piece_of(cfg, ny=height))
        lake = getattr(getattr(state, "physics", None),
                       "lake_initialization_receipt", None)
        if lake is not None:
            lake_receipts.append(lake)
        fill.take(state, index, j0, rows, south=j0 - first, height=height)
        if index == len(slabs) - 1:
            template = state
        del state
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        log(f"    slab {index + 1}/{len(slabs)} rows {j0}..{j0 + rows} "
            f"in {time.perf_counter() - t0:.1f}s")
    if lake_receipts:
        template.physics.lake_initialization_receipt = _domain_lake_receipt(
            lake_receipts)
    fill.require_agreeing_seams()
    if after_rows is not None:
        after_rows(fill, template, log)
    return PreparedStore(
        store=fill.store, geography=fill.geography, scalars=fill.scalars,
        template=template, coord=coord, base=base, boundaries=boundaries,
        missing=fill.missing(), receipt=MappingProxyType({
            "schema": "gpuwm-prepared-store-v1",
            "status": "LOADED",
            "path": source,
            "slabs": len(slabs),
            "halo_rows": halo_rows,
            "carriers": len(fill.store),
            "geography": len(fill.geography),
            "store_bytes": int(sum(storage_bytes(a) for a in fill.store.values())),
            "geography_bytes": int(sum(
                a.nbytes for a in fill.geography.values())),
            "missing": fill.missing(),
        }))


def walk_slab_states(cfg, bundle, visit, *, slab_state, halo_rows, plan) -> None:
    """:func:`walk_prepared_slabs` for a store that was filled by :func:`store_from_slab_states`.

    ``visit(state, index, j0, rows, south=, height=, halo=)``: the slab has
    ``height`` rows, its own begin ``south`` rows into it, and away from the
    domain's ends it was built with ``halo`` rows on either side.
    """
    import cupy as cp

    from gpuwm.config import piece_of
    from gpuwm.core.streaming import prime_lazy_carriers
    from gpuwm.ocean.seaice import DOMAIN_OCEAN_ICE

    token = DOMAIN_OCEAN_ICE.set("fields/ice_volume" in bundle.store)
    try:
        for index, (j0, rows) in enumerate(plan):
            first = max(0, j0 - halo_rows)
            height = min(int(cfg.ny), j0 + rows + halo_rows) - first
            if index == len(plan) - 1:
                state = bundle.template
            else:
                state = slab_state(first, height)
                prime_lazy_carriers(state, piece_of(cfg, ny=height))
            visit(state, index, j0, rows, south=j0 - first, height=height, halo=halo_rows)
            del state
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
    finally:
        DOMAIN_OCEAN_ICE.reset(token)


def _domain_ocean_ice_likely(path, kwargs) -> bool:
    """Whether the cache's sea ice lies on any non-lake column of the domain.

    Read before slab 0 from the cache's ``met/XICE`` and the land use's lake
    category (``LU_INDEX == ISLAKE``).  It only chooses which build runs
    first; :func:`store_from_prepared_cache` checks it against the slabs'
    own answer, so a wrong guess costs a second build and changes no word.
    Any read it cannot make answers False: the plain path then decides.
    """
    try:
        import numpy as np
        reader = kwargs.get("reader")
        if reader is None:
            from gpuwm.ingest.prepared_cache import PreparedCacheReader
            reader = PreparedCacheReader(path, expected_identity=kwargs["expected_identity"])
        cfg = kwargs.get("cfg")
        if cfg is None or not getattr(cfg, "seaice_prognostic", False)                 or not getattr(cfg, "sf_surface_physics", 0):
            return False
        # A sealed direct preflight has already hashed this plane. Reuse
        # only this reader's checked mapping. verified_array checks the
        # current file identity and the subsequent load still rebinds the
        # whole payload before any slab is built.
        payload = kwargs.get("cache_payload")
        if (isinstance(payload, _CachePayload) and payload._reader is reader
                and "met/XICE" in payload._verified):
            reader = payload.read_only_reader()
        from gpuwm.ingest.field_formula import count
        xice = np.asarray(reader.read_array("met/XICE"))
        static, attrs = kwargs.get("static"), kwargs.get("landuse_attrs")
        if static is not None and attrs is not None and "ISLAKE" in attrs:
            return count("(ice > 0) & (use != lake)", ice=xice, use=np.asarray(static["LU_INDEX"]), lake=int(attrs["ISLAKE"])) > 0
        return count("ice > 0", ice=xice) > 0
    except Exception:  # the plain path below is always correct
        return False


def store_from_prepared_cache(path, *args, **kwargs):
    """:func:`_store_from_prepared_cache_once`, with sea ice and a fire decided for the DOMAIN.

    A fire's own grid is laid over the finished rows
    (:mod:`gpuwm.core.fire_rows`).  THE BREAKAGE: every slab made a fire of
    its own, its terrain cut off at the slab's edges.
    """
    from gpuwm.core.fire_rows import fire_after_rows

    with fire_after_rows(kwargs.get("cfg"), kwargs.get("grid")) as after_rows:
        if after_rows is not None:
            kwargs["after_rows"] = after_rows
        return _store_with_domain_ice(path, *args, **kwargs)


def _store_with_domain_ice(path, *args, **kwargs):
    """:func:`_store_from_prepared_cache_once`, with sea ice decided for the DOMAIN.

    A domain whose ocean ice lies only in some row slabs is built a second
    time with ``gpuwm.ocean.seaice.DOMAIN_OCEAN_ICE`` set, so the ice model is
    on in every slab exactly as it is on every column of a whole-domain build
    (column-local kernels; ice-free columns keep the cold seed).
    """
    from gpuwm.ocean.seaice import DOMAIN_OCEAN_ICE, OCEAN_ICE_SEEN

    if not DOMAIN_OCEAN_ICE.get() and _domain_ocean_ice_likely(path, kwargs):
        # The pre-scan says the domain holds ocean ice, so a slab-by-slab build
        # would find slabs that disagree and start again with the domain's
        # answer: take that answer now and build once.  If no slab then finds
        # ocean ice in its own columns the pre-scan was wrong, and the build
        # is repeated without it, which is the store the plain path makes.
        seen: list = []
        token = DOMAIN_OCEAN_ICE.set(True)
        seen_token = OCEAN_ICE_SEEN.set(seen)
        try:
            store = _store_from_prepared_cache_once(path, *args, **kwargs)
        finally:
            OCEAN_ICE_SEEN.reset(seen_token)
            DOMAIN_OCEAN_ICE.reset(token)
        if seen:
            return store
        del store
    try:
        return _store_from_prepared_cache_once(path, *args, **kwargs)
    except _SlabIceDisagreement:
        # Leave the handler before retrying. While the exception is active,
        # its traceback retains every slab local, including the entire pinned
        # store whose budget the retry is about to request again.
        pass
    gc.collect()
    token = DOMAIN_OCEAN_ICE.set(True)
    try:
        return _store_from_prepared_cache_once(path, *args, **kwargs)
    finally:
        DOMAIN_OCEAN_ICE.reset(token)
