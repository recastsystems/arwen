"""Host work every forecast start needs, done beside the restore instead of on the stepping thread.

THE COST THIS REMOVES.  With warm kernels the first microphysics call read, hashed and checked the 70 to 370 MB of
Thompson tables with the card waiting, the physics set-up hashed every table file before it, and the memory estimate
built the longwave coefficients: about 0.9 s one after another between the door and the first step.  The files are now read,
hashed and checked by threads of the project's library (gpuwm.io.files_ahead), which hold no lock of Python's, beside
the kernel plan, the disk census and the restore.  The coefficients are reduced in NumPy, on one Python thread.

NOTHING IS DECIDED HERE.  The run still asks for each answer in its own place: it takes the one under way, or makes it
again when a file moved since.  A failure here is dropped, and the run meets it by name where it always did.  No file
is fetched or written.
"""
from __future__ import annotations

import threading

_begun = False
_lock = threading.Lock()


def _digests(experiment) -> None:
    """The table files the physics set-up will check, hashed ahead (gpuwm.file_digest)."""
    from gpuwm import tables
    from gpuwm.file_digest import prefetch
    prefetch(*dict.fromkeys(item.path.resolve() for family, cfg in tables._requests(experiment)
                            for item in tables._files(family, cfg) if not item.canonical_lf and item.path.is_file()))


def _thompson(experiment) -> None:
    """The Thompson tables of the first microphysics call, and the rain-snow table an earlier start kept."""
    from gpuwm.core.thompson_runtime import read_ahead
    from gpuwm.physics_compat import thompson_fork_table_root, thompson_table_root
    wanted = set()
    for domain in experiment.domains:
        run = domain.run
        if run.mp_physics in (8, 28):
            wanted.add(run.thompson_version)
    from gpuwm.core.thompson_runtime import snow_moment_table
    from gpuwm.table_kernels import begin_kept_rain_snow
    for version in sorted(wanted):
        axis = 28 if version == "wrf_39_noaa" else 37
        if snow_moment_table(axis) is not None:
            begin_kept_rain_snow(axis)
        if version == "wrf_39_noaa":
            read_ahead(thompson_fork_table_root(), version)
        elif version == "wrf_461":
            read_ahead(thompson_table_root(), version)


def _longwave(experiment) -> None:
    """The legacy RRTMG coefficients that the memory estimate and the first radiation call share."""
    from gpuwm.config import radiation_scheme_ids
    if any(radiation_scheme_ids(domain.run)[0] == 4 and domain.run.ra_rrtmg_variant == "rrtmg_legacy"
           for domain in experiment.domains):
        from gpuwm.core.rrtmg_legacy import _lw_coeffs
        _lw_coeffs()


def begin(experiment) -> list[threading.Thread]:
    """Begin all of it, once in a process; the Python threads started (none on a second call)."""
    global _begun
    with _lock:
        if _begun:
            return []
        _begun = True
    if not getattr(experiment, "domains", None):
        return []

    def quiet(work):
        try:
            work(experiment)
        except Exception:  # noqa: BLE001 - the run asks again in its own place and meets the error there
            pass
    # The tables before the digests: their one reading gives both.
    quiet(_thompson)
    quiet(_digests)
    try:
        # Imported here: two threads in one ring of imports can hand each other a half-made module.
        from gpuwm.core import rrtmg_legacy  # noqa: F401
        from gpuwm.ingest import host_arrays, rrtmg_coeffs  # noqa: F401
    except Exception:  # noqa: BLE001 - the run imports them itself and names what is wrong
        return []
    thread = threading.Thread(target=quiet, args=(_longwave,), name="start-ahead_longwave", daemon=True)
    thread.start()
    return [thread]


__all__ = ["begin"]
