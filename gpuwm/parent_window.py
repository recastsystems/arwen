"""The part of a parent's history a nest takes, each frame read once.

THE BREAKAGE THIS PREVENTS (30 Dec 2026): a nest of 360 x 360 cells at a third of
its parent's spacing stands on 120 x 120 of the parent's 920 x 1000 columns, and
its start unpacked the first frame whole twice and the next one once, every value
as 8 bytes through a temporary folder: 48 of the 89 seconds before its first step.

Here the library reads the columns under the nest and no others, once a frame, and
the next frame beside the work on the one before.  Three things the interpolation
takes from the whole parent stay the whole parent's, so that no word changes:

* the horizontal fields are read whole and cut here (the longitudes' jump, the
  sign of the grid's rotation, the largest column mass);
* the peak of a mass field sets how much rounding below zero is taken back.  The
  peak under the nest is no larger, so a value it covers is cleared by both; for
  a value it does not cover that one field is read whole for its peak;
* a file this cannot serve (packed values, a missing or damaged field) goes the
  whole way as before, and is refused there in the words it always was.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping

import numpy as np

from gpuwm.io import ncdata

#: Horizontal dimensions of a WRF history, with the faces each has beyond its cells.
_FACES = {("south_north", "west_east"): (0, 0), ("south_north", "west_east_stag"): (0, 1),
          ("south_north_stag", "west_east"): (1, 0)}
#: Attributes that make a stored word something else than its value.
_PACKED = frozenset({"_FillValue", "missing_value", "scale_factor", "add_offset", "valid_min", "valid_max",
                     "valid_range", "_Unsigned"})
_PLAIN = {np.dtype("<f4"): ncdata.default_fillvals["f4"], np.dtype("<i4"): ncdata.default_fillvals["i4"]}


def donor_window(placement):
    """The smallest parent grid with the same donors: ``(placement on it, (first row, first column))``.

    One cell more on each side than the +-2 stencil takes, so that a face the
    stencil reads always lies between two masses of the window, as in the parent.
    """
    tables = [placement.registration(stagger, wrapper="interp") for stagger in ("", "x", "y")]

    def span(axis, cells):
        return (max(0, min(int(getattr(table, axis).min()) for table in tables) - 3),
                min(int(cells), max(int(getattr(table, axis).max()) for table in tables) + 4))

    (i0, i1), (j0, j1) = span("ci", placement.parent_nx), span("cj", placement.parent_ny)
    return replace(placement, parent_nx=i1 - i0, parent_ny=j1 - j0,
                   i_parent_start=int(placement.i_parent_start) - i0,
                   j_parent_start=int(placement.j_parent_start) - j0), (j0, i0)


def _values(words):
    """Stored words as the parent readers take them: a place nobody wrote is not a number."""
    from gpuwm.ingest import host_arrays

    fill = _PLAIN[words.dtype]
    if words.dtype.kind == "f" and not host_arrays.outside(words, -9e36, 9e36):
        return words
    nobody = words == words.dtype.type(fill)
    return np.where(nobody, np.nan, words).astype(np.float32 if words.dtype.kind == "f" else np.float64) \
        if nobody.any() else words


class _Field:
    def __init__(self, dataset, name):
        self._dataset, self._name = dataset, name

    @property
    def dimensions(self):
        return self._dataset._file.variables[self._name].dimensions

    @property
    def shape(self):
        return self._dataset._file.variables[self._name].shape

    def __getitem__(self, key):
        self._dataset.prefetch((self._name,))
        return self._dataset._held[self._name][key]


class ParentFile:
    """A parent file read by the library in this process.

    Answers what :func:`gpuwm.offline_child._read_record` and its callers ask of
    a dataset.  With a ``window`` (:func:`donor_window`) a field that has levels
    holds the columns of the window alone.
    """

    def __init__(self, path, window=None):
        self._held = {}
        self._window = window
        #: The columns a field with levels holds here: ((first row, rows), (first column, columns)); None: all.
        self.columns = None if window is None else tuple(
            (int(first), int(cells)) for first, cells in zip(window[1], (window[0].parent_ny, window[0].parent_nx)))
        self._file = ncdata.Dataset(path)
        self.variables = {name: _Field(self, name) for name in self._file.variables}

    def __getattr__(self, name):
        return getattr(self.__dict__["_file"], name)

    def __enter__(self):
        return self

    def __exit__(self, *_error):
        self._held.clear()
        self._file.close()
        return False

    def plain(self, names) -> bool:
        """Whether every one of ``names`` is there and stores its values as they are."""
        found = [self._file.variables.get(name) for name in names]
        return all(variable is not None and variable.dtype in _PLAIN and not _PACKED & set(variable.ncattrs())
                   for variable in found)

    def _part(self, name):
        dimensions = self._file.variables[name].dimensions
        faces = _FACES.get(tuple(dimensions[-2:]))
        if self._window is None or faces is None or not set(dimensions[:-2]) - {"Time"}:
            return Ellipsis
        grid, corner = self._window
        return (Ellipsis, *(slice(first, first + int(cells) + more) for first, cells, more in
                            zip(corner, (grid.parent_ny, grid.parent_nx), faces)))

    def prefetch(self, names) -> None:
        names = [name for name in dict.fromkeys(names) if name not in self._held]
        packed = [name for name in names if not self.plain((name,))]
        if packed:
            # Its stored words are not its values: the frame is read whole, by the reader that unpacks them.
            from gpuwm.offline_child import OfflineChildContractError
            raise OfflineChildContractError(f"{', '.join(packed)} cannot be read as stored")
        read = self._file.read_many(names, parts={name: self._part(name) for name in names})
        self._held.update((name, _values(words)) for name, words in read.items())


@dataclass(frozen=True)
class ParentPart:
    """One frame under the nest, and what the interpolation needs to know of the rest of it."""

    path: Path
    placement: object
    raw: Mapping[str, np.ndarray]
    moisture: Mapping[str, np.ndarray]
    vertical: tuple
    jumps: frozenset         #: longitude fields that jump somewhere in the parent
    column_mass: np.ndarray  #: MUB + MU of the whole parent


class ParentFrames:
    """The parent's frames of one start: each read once, for the first state and for the edges."""

    def __init__(self, contract, placement, cfg):
        from gpuwm.child_inputs import _stamp

        self.contract, self.grid = contract, placement
        self.window = donor_window(placement)
        self.moist = int(getattr(cfg, "use_theta_m", 0))
        self._infos = {Path(frame.path): (_stamp(Path(frame.path).stat()), frame) for frame in contract.frames}
        self._order = [Path(frame.path) for frame in contract.frames]
        self._ahead = {}
        self._last = None
        self._whole = {}
        self.whole_reads = []  #: for each field read whole for its peak: file, field, seconds
        self.below_zero = []  #: for each mass that landed below zero: file, field, for which use

    @classmethod
    def of(cls, contract, placement, cfg):
        """The frames, or None where a file holds something only the whole reader takes."""
        from gpuwm.offline_child import _initial_field_names, _scheme_wrf_to_state

        if contract.source_mp_physics is None:
            return None
        mp = int(contract.source_mp_physics)
        names = _initial_field_names(mp, int(getattr(cfg, "use_theta_m", 0)))
        names = {*names, "ZNU", "ZNW", "P_TOP"}
        try:
            for frame in contract.frames:
                with ParentFile(frame.path) as dataset:
                    species = {name for name in _scheme_wrf_to_state(mp) if name in dataset.variables}
                    # What a parent holds no moist temperature for is formed from the two fields beside it.
                    held = names - ({"THM"} - set(dataset.variables))
                    if not dataset.plain(held | species):
                        return None
            return cls(contract, placement, cfg)
        except OSError:
            return None

    @property
    def placement(self):
        """The nest on the grid of its window."""
        return self.window[0]

    def info(self, path):
        """The proof of a frame the contract already holds, while the file is the one it was made from."""
        from gpuwm.child_inputs import _stamp
        from gpuwm.offline_child import inspect_parent_history_frame

        stamp, frame = self._infos.get(Path(path), (None, None))
        if frame is not None and _stamp(Path(path).stat()) == stamp:
            return frame
        return inspect_parent_history_frame(path, source_mp_physics=self.contract.source_mp_physics)

    def _read(self, path):
        from gpuwm import offline_child as child

        mp = int(self.contract.source_mp_physics)
        # A later frame gives the edges alone; on the nest's own ground each frame is a whole state.
        with child._ParentHistory(path, lambda file: ParentFile(file, self.window)) as dataset:
            raw, moisture, vertical = child._initial_records(dataset, mp, self.moist)
        jumps = frozenset(name for name in raw if name.startswith("XLONG") and child.longitudes_are_cut(raw[name]))
        from gpuwm.ingest import host_arrays
        column_mass = host_arrays.plus(raw["MUB"], raw["MU"])
        raw = {name: self._cut(value, child._INITIAL_FIELD_STAGGER.get(name, "")) for name, value in raw.items()}
        return ParentPart(Path(path), self.placement, raw, moisture, vertical, jumps, column_mass)

    def _cut(self, value, stagger):
        """A horizontal field under the nest; one with levels was read so."""
        from gpuwm.ingest import host_arrays

        ny, nx = (int(cells) + (stagger == face) for cells, face in
                  ((self.grid.parent_ny, "y"), (self.grid.parent_nx, "x")))
        if value.shape != (ny, nx):
            return value
        grid, (j0, i0) = self.window
        part = value[j0:j0 + int(grid.parent_ny) + (stagger == "y"), i0:i0 + int(grid.parent_nx) + (stagger == "x")]
        return host_arrays.owned(part, np.float32)

    def start(self, path) -> None:
        """Read a frame beside the work of this thread, when the invocation has a pool for it."""
        from gpuwm.child_inputs import _settled, _stamp, read_beside

        path = Path(path)
        try:
            info = path.stat()
        except OSError:
            return
        if path not in self._ahead and _settled(info):
            reader = read_beside(self._read, path)
            if reader is not None:
                self._ahead[path] = _stamp(info), reader

    def take(self, path) -> ParentPart | None:
        """The nest's part of a frame, or None: the caller then reads the file whole, and refuses it if it must."""
        from gpuwm.child_inputs import _stamp
        from gpuwm.offline_child import OfflineChildContractError

        path = Path(path)
        try:
            stamp = _stamp(path.stat())
            if self._last is not None and self._last[:2] == (path, stamp):
                return self._last[2]
            self._last = None
            self._whole.clear()
            begun, reader = self._ahead.pop(path, (None, None))
            part = None
            if reader is not None and not reader.cancel() and begun == stamp:
                part = reader.result()
            if part is None:
                part = self._read(path)
        except (OfflineChildContractError, OSError, MemoryError):
            return None
        self._last = path, stamp, part
        if path in self._order:
            for later in self._order[self._order.index(path) + 1:][:1]:
                self.start(later)
        return part

    # ---------------------------------------------------------- what the clamp asks of the whole parent

    def _field(self, part, name):
        from gpuwm.offline_child import _ParentHistory, _read_record

        started = time.perf_counter()
        with _ParentHistory(part.path, ParentFile) as dataset:
            field = _read_record(dataset, name)
        self._read_whole(part, name, started)
        return field

    def greatest(self, part, name) -> float:
        """The largest value of a stored field, over the whole parent."""
        return float(np.max(self._field(part, name)))

    def _read_whole(self, part, name, started):
        self.whole_reads.append({"file": part.path.name, "field": name,
                                 "seconds": round(time.perf_counter() - started, 3)})

    def receipt(self) -> dict:
        grid = self.window[0]
        return {"columns": [int(grid.parent_nx), int(grid.parent_ny)],
                "of": [int(self.grid.parent_nx), int(self.grid.parent_ny)], "below_zero": list(self.below_zero),
                "read_whole": list(self.whole_reads)}

    def _converted(self, part, *, coupled, convert):
        if coupled not in self._whole:
            from gpuwm import offline_child as child

            started = time.perf_counter()
            mp = int(self.contract.source_mp_physics)
            with child._ParentHistory(part.path, ParentFile) as dataset:
                raw, moisture = child._raw_parent_state(dataset, mp, use_theta_m=self.moist, extra=("PHB", "P", "PB"))
                raw.update({name: child._read_record(dataset, name) for name in ("PHB", "P", "PB")})
            self._whole[coupled] = convert(raw, moisture, part.vertical[0]).fields
            self._read_whole(part, "every field, converted", started)
        return self._whole[coupled]

    def mass_scale(self, part) -> float:
        """The largest dry-air mass of a layer, over the whole parent."""
        from gpuwm.ingest import field_formula

        c1, c2 = (np.asarray(part.vertical[0][name], dtype=np.float32)[:, None, None] for name in ("c1h", "c2h"))
        return float(field_formula.greatest("abs(c1 * mass + c2)", c1=c1, c2=c2, mass=part.column_mass))

    def peaks(self, part, here, nest, *, coupled=False, convert=None):
        """For each mass the peak the clamp of ``nest``, its interpolation, takes for its scale.

        That of ``here``, the same mass under the nest, where it covers the most negative value: the whole
        parent's is no smaller, so both clear the same cells.  Else the whole parent's, read for it.
        """
        from gpuwm.ingest import field_formula
        from gpuwm.ingest.nest_init import positive_definite_clamp_tolerance
        from gpuwm.offline_child import _POSITIVE_MASS_FIELDS, _scheme_wrf_to_state

        stored = {state: name for name, state in _scheme_wrf_to_state(int(self.contract.source_mp_physics)).items()}

        def of(name):
            def peak(peak_of):
                near, values = peak_of(here[name]), nest[name]
                least = (field_formula.smallest("values", values=values) if isinstance(values, np.ndarray) else
                         float(values.min()))
                enough = least >= -positive_definite_clamp_tolerance(near, floor_scale=0.0)
                self.below_zero.append({"file": part.path.name, "field": name, "use": "edges" if coupled else "start",
                                        "peak_under_the_nest_covers_it": enough})
                if enough:
                    return near
                if convert is not None:
                    return peak_of(self._converted(part, coupled=coupled, convert=convert)[name])
                field = self._field(part, stored[name])
                if coupled:
                    c1, c2 = (np.asarray(part.vertical[0][key], dtype=np.float32)[:, None, None]
                              for key in ("c1h", "c2h"))
                    field = field_formula.compute("(c1 * mass + c2) * field", c1=c1, c2=c2, mass=part.column_mass,
                                                  field=field)
                return peak_of(field)
            return peak

        return {name: of(name) for name in _POSITIVE_MASS_FIELDS if name in here}
