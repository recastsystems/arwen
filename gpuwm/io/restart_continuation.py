"""Which checkpoints of another release, or of a shorter forecast, go on here.

A checkpoint records the settings, grid, boundary series and schemes it was
written under, and every one of those is compared when it is read
(:mod:`gpuwm.io.restart`).  Beside them its outer identity also digests the
files of the program that wrote it and the preparation as a whole.  Both of
those move while the forecast is the same one: the first at every release,
the second when the same forecast is prepared for more hours.  Refusing on
them ended every saved forecast at an upgrade, and left a finished forecast
with no way to be run longer.

So the two are read for what they are.  What the model runs from is still
compared value for value, and :func:`said` states in one line each what
differs: the release, the schemes that are computed differently, the length.
One thing cannot match to the byte: a release that prepares its start and
boundaries again rounds some of their values differently.  Such a forecast
goes on over the new boundary data when it stands on the same base state.

A run that is carried on keeps the settings it began with (:func:`keep_settings`,
:func:`nest_settings`).  What its configuration names binds; what it does not
name is taken from the checkpoint and never from this release's defaults, and a
setting the earlier release did not have takes the value that means what that
release computed (:data:`gpuwm.io.restart.ECHO_ABSENT_RUN_VALUES`).  So a
default that moves between two releases changes new runs only.  Whoever writes
the new value into the configuration gets it: the restore says that the run
changes there.  The defaults of 3.1.2 ship beside this file, and a checkpoint
names each default of its own release that is another one, where its run reads
the setting or the user set it.

Strict numerics promises the bytes of one build, so there a checkpoint goes
on only under the build that wrote it; a longer run of that build keeps them,
because every interval it shares is the same to the byte.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import functools
import inspect
import json
from pathlib import Path
import re
from types import SimpleNamespace

#: In-memory only: what a member's own checks accepted as different.
NOTES_KEY = "_differs_from_writer"

#: In-memory only: the boundary series was prepared again by this release.
PREPARED_AGAIN_KEY = "_prepared_again"

#: In-memory only: (setting, earlier default, default now) of each default that moved.
MOVED_DEFAULTS_KEY = "_moved_defaults"

#: In-memory only: one sentence for each value WRF settles itself that the checkpoint ran otherwise.
SETTLED_KEY = "_settled_as_wrf"

#: Header entry: one digest for each boundary interval (:func:`boundary_intervals`).
INTERVALS_KEY = "boundary_intervals"

#: In-memory only: this run has the first part of the checkpoint's boundary series.
FEWER_INTERVALS_KEY = "_fewer_intervals"

#: Header entry: {setting: the writer's default}, where it is not the one of 3.1.2.
DEFAULTS_KEY = "defaults_since_3_1_2"

#: Header entry: the schemes of :data:`gpuwm.fp32_named.SCHEMES` the run computed in 32 bits.  Without it: none.
WIDTHS_KEY = "schemes_in_32_bits"

#: The defaults of 3.1.2, the first release whose checkpoints are read this way.
DEFAULTS_ON_RECORD = Path(__file__).parents[1] / "data" / "run_defaults_3_1_2.json"
ON_RECORD_FROM = (3, 1, 2)

#: Setting -> the option it belongs to, so a moved default names its scheme.
SCHEME_OF = {
    "scalar_pblmix": "mp_physics",
    "ysu_version": "bl_pbl_physics", "shinhong_version": "bl_pbl_physics",
    "shinhong_nonlocal_flux": "bl_pbl_physics", "shinhong_scu_mixing": "bl_pbl_physics",
    "shinhong_ke_dissipation": "bl_pbl_physics", "bl_mynn_version": "bl_pbl_physics",
    "cu_gf_version": "cu_physics", "gwdo_version": "gwd_opt",
    "ruc_hail_melt": "sf_surface_physics", "ruc_snow": "sf_surface_physics",
    "ruc_soilprop": "sf_surface_physics", "noahmp_snow_age": "sf_surface_physics",
    "noahmp_snow_tinit": "sf_surface_physics", "tempo_version": "mp_physics",
    "thompson_version": "mp_physics",
}

#: Entries of the radiation setup that say how many columns the card takes at
#: once.  They follow the card's free memory and the tiles, not the forecast.
RADIATION_LAYOUT = frozenset({"column_chunk", "chunk_workspace"})

#: What rounding leaves between two preparations of one base state, relative.
#: A terrain 0.2 m higher moves the lowest levels by more.
BASE_ROUND_OFF = 1.0e-6

#: Digests of the program's own files.  They name the build, not the forecast.
BUILD_COMPONENTS = frozenset({"runtime_source_identity", "schema"})

#: Digests of a preparation as a whole.  A preparation of the same start for
#: more hours has other digests; its start and its shared boundary intervals
#: are compared on their own (:func:`same_start_and_forcing`).
PREPARATION_COMPONENTS = frozenset({
    "prepared_content_sha256", "prepared_head_sha256", "authority_sha256",
    "preparation_receipt_sha256", "domain_cache_content_sha256"})


def _strict() -> bool:
    from gpuwm.numerics import is_strict

    return bool(is_strict())


def _this_version() -> str:
    from gpuwm import __version__

    return str(__version__)


def writer_version(header) -> str | None:
    producer = header.get("producer") if isinstance(header, Mapping) else None
    version = producer.get("version") if isinstance(producer, Mapping) else None
    return version if isinstance(version, str) and version else None


def other_release(header) -> bool:
    """Was this checkpoint written by another release, and may that differ?"""

    version = writer_version(header)
    return version is not None and version != _this_version() and not _strict()


def stored_run_seconds(header) -> float | None:
    config = header.get("config") if isinstance(header, Mapping) else None
    value = config.get("run_seconds") if isinstance(config, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def longer(header, cfg) -> bool:
    """Does the resuming run go on past the end the checkpoint's run had?"""

    before = stored_run_seconds(header)
    now = getattr(cfg, "run_seconds", None)
    return (before is not None and isinstance(now, (int, float))
            and before > 0 and float(now) > before)


def shorter(header, cfg) -> bool:
    """Does the resuming run end before the end the checkpoint's run was to have?"""

    before = stored_run_seconds(header)
    now = getattr(cfg, "run_seconds", None)
    return before is not None and isinstance(now, (int, float)) and 0 < float(now) < before


def _plain(value):
    """``value`` as a header gives it back."""

    return list(value) if isinstance(value, tuple) else value


def header_defaults(cfg, echo) -> dict:
    """The header entry that names this release's own defaults, or nothing.

    Left out are the settings this run does not read (``echo``, the header's
    ``config``, drops them) and the user did not set, so an ordinary run
    writes the bytes it wrote before.
    """

    from gpuwm.io import restart

    if _strict():  # goes on under this build alone; its defaults are WRF's
        return {}
    recorded, named = _recorded_defaults(), {}
    _rad_skip = frozenset({"rad_shade", "rad_shade_mode", "rad_shade_anvil_hops",
                           "rad_shade_terrain"}) if not getattr(cfg, "rad_shade", False) else frozenset()
    for field in dataclasses.fields(cfg):
        if field.name in _rad_skip:
            continue
        if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING:
            continue
        default = _plain(restart._run_config_default(field.name))
        if field.name in recorded and recorded[field.name] == default:
            continue
        if field.name in ("land_flux", "land_flux_use_urban_frac"):
            from gpuwm.core.land_flux import parse_bool_switch as _lsm_pb
            if not _lsm_pb(getattr(cfg, "land_flux", False), "land_flux"):
                continue
        if field.name in echo or _plain(getattr(cfg, field.name)) != default:
            named[field.name] = default
    return {DEFAULTS_KEY: named} if named else {}


def header_widths(cfg) -> dict:
    """The header entry that names the schemes this run computes in 32 bits, or nothing."""

    from gpuwm import fp32

    found = fp32.schemes_in_binary32(vars(cfg))
    return {WIDTHS_KEY: found} if found else {}


def _widths(headers) -> tuple[list[str], list[str]]:
    """The schemes of :data:`gpuwm.fp32_named.SCHEMES` the run of these checkpoints computed in 64 and in 32 bits."""

    from gpuwm.fp32_named import SCHEMES

    wide, narrow = {}, {}
    for header in headers:
        settings = header.get("config") if isinstance(header, Mapping) else None
        if not isinstance(settings, Mapping) or header.get("domain_lifecycle") == "NOT_STARTED":
            continue
        for name, scheme in SCHEMES.items():
            if settings.get(scheme.setting) == scheme.value:
                (narrow if name in (header.get(WIDTHS_KEY) or ()) else wide)[name] = None
    return sorted(wide), sorted(narrow)


def keep_widths(restart) -> None:
    """A run that goes on from the checkpoint ``restart`` computes each scheme in the width it began with; ``None`` is
    a new run, which computes them as this release does.

    THE BREAKAGE: Goddard, WSM7 and others were 64-bit up to 3.1.4, and a forecast begun there would have gone on in
    32 bits: two halves of one forecast in two widths, which nobody had chosen.  ``GPUWM_BINARY32=1`` chooses it.
    """

    from gpuwm import fp32
    from gpuwm.io import restart as files

    unread, headers = (OSError, ValueError, KeyError, RuntimeError), []
    if restart is not None:
        try:
            members = list(files.tree_restart_members(Path(restart)).values())
        except unread:
            members = [Path(restart)]       # a nest computed by itself names no tree
        try:
            headers = [files.read_restart_header(member) for member in members]
        except unread:
            pass                # the restore reads the same files and names what is wrong
    fp32.carry_on(_widths(headers)[0])


def other_widths(headers: Mapping) -> list[str]:
    """One line for the schemes that go on in 64 bits because their run began so, one for those that go on in 32 bits
    after 64, and one for those that go back."""

    from gpuwm import fp32
    from gpuwm.fp32_named import SCHEMES

    wide, narrow = _widths(headers.values())
    now = {name for name in (*wide, *narrow) if fp32.scheme_in_binary32(name)}

    def titles(names):
        return ", ".join(SCHEMES[name].title for name in names)

    begun = [name for name in wide if name in fp32.begun()]
    lines = []
    if begun:
        lines.append(f"Goes on in 64 bits, as the run began: {titles(begun)}.  A new run computes it in 32 bits, "
                     f"in a fraction of the time; {fp32.ENV}=1 goes on in 32 bits here too.")
    if narrower := [name for name in wide if name in now]:
        lines.append(f"Computed in 32 bits from here on and in 64 bits up to here: {titles(narrower)}.  "
                     f"{fp32.KEEP_ENV}={','.join(narrower)} keeps 64 bits.")
    if wider := [name for name in narrow if name not in now]:
        lines.append(f"Computed in 64 bits from here on and in 32 bits up to here: {titles(wider)}.")
    return lines


@functools.lru_cache(maxsize=1)
def _recorded_defaults() -> dict:
    return json.loads(DEFAULTS_ON_RECORD.read_text(encoding="utf-8"))


def _was_default(header, key: str, stored, absent) -> bool:
    """Did the checkpoint's run have ``key`` at its own release's default?

    ``stored`` is ``absent`` where the header does not name the setting and
    nothing says what its absence means: a value no scheme of that run read,
    or a setting that release did not have.
    """

    numbers = re.match(r"(\d+)\.(\d+)\.(\d+)", writer_version(header) or "")
    if numbers is None or tuple(map(int, numbers.groups())) < ON_RECORD_FROM:
        return False
    named = header.get(DEFAULTS_KEY)
    defaults = {**_recorded_defaults(), **(named if isinstance(named, Mapping) else {})}
    return key not in defaults or stored is absent or stored == defaults[key]


def only_a_default_moved(header, key: str, stored, live, absent) -> bool:
    """Is this difference this release's new default, and not the user's choice?"""

    from gpuwm.io import restart

    if not isinstance(header, Mapping) or not other_release(header) or live is absent:
        return False
    default = restart._run_config_default(key)
    if live != _plain(default):
        return False
    if not _was_default(header, key, stored, absent):
        return False
    header.setdefault(MOVED_DEFAULTS_KEY, []).append(
        (key, None if stored is absent else stored, live))
    return True


#: Settings a release runs as WRF settles them, whatever the file has: no earlier value to go back to.
SETTLED_AS_WRF = ("scalar_pblmix",)


def settled_as_wrf(header, key: str, stored, live, absent, live_config) -> bool:
    """Is this difference the value WRF runs, which releases before 3.1.4 did not set?

    THE BREAKAGE: a run with aerosol from the input that had scalar_pblmix = 0 was started before 3.1.4, runs 1 from
    then on, and its checkpoints were refused over a key its file cannot change."""

    if key not in SETTLED_AS_WRF or not isinstance(header, Mapping) or not other_release(header):
        return False
    from gpuwm.scheme_settings import WRF_MIXES_INPUT_AEROSOL, wrf_scalar_pblmix

    if live_config.get("mp_physics") not in WRF_MIXES_INPUT_AEROSOL:
        return False            # with every other scheme the run keeps the value it began with
    before = 0 if stored is absent else stored
    value, why = wrf_scalar_pblmix({**live_config, key: before})
    if live is absent or before == live or value != live:
        return False
    if why:         # without a boundary layer nothing is mixed at either value
        header.setdefault(SETTLED_KEY, []).append(f"{why}: {key} runs as {live} (the checkpoint ran {before})")
    return True


#: Settings no difference in which is refused, since no value of the forecast reads them, and which a run that is
#: carried on keeps all the same: the rain totals a nest starts new ground with.
KEPT_WITHOUT_A_REFUSAL = ("nest_accumulation_archive",)


def checkpoint_settings(path, runs: Mapping) -> tuple[str | None, dict[int, dict]]:
    """(the release of the checkpoint set ``path`` belongs to, {grid id: {setting: its value there}}).

    The settings are those of ``runs`` ({grid id: RunConfig}) that the checkpoint ran at another value, a default that
    moved since included, and only where that value is known.  What WRF settles itself (:func:`settled_as_wrf`) is left
    out.
    """

    from gpuwm.io import restart

    members = restart.tree_restart_members(path)
    version, found = None, {}
    for grid_id, run in runs.items():
        if grid_id not in members:
            continue
        header = restart.read_restart_header(members[grid_id])
        version = version or writer_version(header)
        found[grid_id] = _ran_otherwise(header, run, members[grid_id])
    return version, found


def _ran_otherwise(header, run, path) -> dict:
    """{setting: the value the checkpoint ran}, for each setting that is another one in ``run``.

    One the header does not name ran what its absence stands for: its release did not have the setting, or left out
    the value every file before it ran.  Where the checkpoint's schemes did not read it, it ran nothing.
    """

    from gpuwm.core.wrf_later import MOVED_IN_3_1_4
    from gpuwm.explain import muted_warnings
    from gpuwm.io import restart

    header = {**header, "config": dict(header["config"])}
    config, differing = header["config"], {}
    with muted_warnings():      # said when the checkpoint is read
        try:
            restart._require_config_match(dict(config), run, path, header=header)
        except restart.RestartMismatchError as refusal:
            differing = dict(getattr(refusal, "differing", {}))
    for key, was, _ in header.get(MOVED_DEFAULTS_KEY, ()):
        if key not in SETTLED_AS_WRF:           # WRF settles it (:func:`settled_as_wrf`)
            differing[key] = restart.ECHO_ABSENT_RUN_VALUES.get(key) if was is None else was
    for key in KEPT_WITHOUT_A_REFUSAL if getattr(run, "nested", False) else ():
        was = config.get(key, restart.ECHO_ABSENT_RUN_VALUES[key])
        if was != getattr(run, key):
            differing[key] = was

    def ran(key) -> bool:
        return key in config or key not in MOVED_IN_3_1_4 or any(
            config.get(option) in values for option, values in MOVED_IN_3_1_4[key])

    return {key: value for key, value in sorted(differing.items())
            if isinstance(value, (bool, int, float, str)) and ran(key)}


def _names(table) -> set[str]:
    """The settings one table of a configuration names; ``"auto"`` leaves the choice to the model and names nothing."""

    if not isinstance(table, Mapping):
        return set()
    return {key for key, value in table.items()
            if value != "auto" and not (isinstance(value, Mapping) and set(value) == {"auto"})}


def named_settings(tables: Mapping) -> dict[int, frozenset[str]]:
    """{grid id: the settings a configuration names for that domain}, from its parsed TOML as its user wrote it.

    What a loader fills in is not in it, so this reads the file and not the experiment built from it.
    """

    from gpuwm.config import _RUN_CONFIG_TABLES
    from gpuwm.wrf_reference import WRF_REFERENCE_KEY, reference_generations

    everywhere = set().union(*(_names(tables.get(name)) for name in ("shared", *_RUN_CONFIG_TABLES)))
    shared = tables.get("shared")
    if isinstance(shared, Mapping) and WRF_REFERENCE_KEY in shared:
        everywhere |= set(reference_generations(str(shared[WRF_REFERENCE_KEY])))
    return {int(row.get("grid_id", number)): frozenset(everywhere | _names(row))
            for number, row in enumerate(tables.get("domain") or ({},), 1)}


def named_in(path) -> dict[int, frozenset[str]]:
    """:func:`named_settings` of a configuration file, read as the loaders read it."""

    from gpuwm.config_authority import config_tables, read_config_authority

    return named_settings(config_tables(read_config_authority(path).payload))


def _at_values(run, values: Mapping, header):
    """``run`` at ``values``; a value this release no longer runs is refused by its own sentence."""

    from gpuwm.config import validate_run_config
    from gpuwm.explain import muted_warnings

    before = dataclasses.replace(run, **values)
    with muted_warnings():
        try:
            validate_run_config(before)
        except ValueError as error:
            try:
                validate_run_config(run)
            except ValueError:      # not over what was put back: the run's own checks say it
                return before
            add_way_out(error, header)
            raise
    return before


def keep_settings(experiment, restart, named: Mapping | None):
    """``experiment`` with the settings its run began with, for a run that goes on from the checkpoint ``restart``.

    ``named`` (:func:`named_settings`) is what its configuration names.  Those settings bind, and the restore refuses
    or announces them by name.  Every other one keeps the value the checkpoint ran.

    THE BREAKAGE: 3.1.4 took WRF 4.8.1's form of eight settings as its default, and a forecast begun with 3.1.2 went
    on with them from its checkpoint: two halves of one forecast, computed by two rules nobody had chosen.
    """

    keep_widths(restart)
    if restart is None or not named:
        return experiment
    from gpuwm.io.restart import read_restart_header

    runs = {domain.grid_id: domain.run for domain in experiment.domains}
    try:
        _, before = checkpoint_settings(restart, runs)
        header = read_restart_header(Path(restart))
    except (OSError, ValueError, KeyError, RuntimeError):
        return experiment       # the restore reads the same files and names what is wrong
    # What [experiment] physics_mode writes onto every domain is named by it.
    authored = set(getattr(getattr(experiment, "physics_mode", None), "settings", None) or ())
    chosen_by_the_ground = set(getattr(experiment, "auto_epssm", ()) or ())
    domains, kept = [], {}
    for domain in experiment.domains:
        grid_id, run = domain.grid_id, domain.run
        # A nest that has not begun has no file in the set: it follows the domain it stands in.
        ran = before[grid_id] if grid_id in before else kept.get(domain.parent_id, {})
        kept[grid_id] = values = {
            key: value for key, value in ran.items()
            if key not in named.get(grid_id, ()) and key not in authored
            and not (key == "epssm" and grid_id in chosen_by_the_ground)
            and getattr(run, key, None) not in (None, "auto")}      # the run itself settles those
        domains.append(dataclasses.replace(domain, run=_at_values(run, values, header)) if values else domain)
    return dataclasses.replace(experiment, domains=tuple(domains)) if any(kept.values()) else experiment


def nest_settings(checkpoint, cfg, config, *, leave=()) -> dict:
    """{setting: the value a nest computed by itself (``gpuwm downscale``) began with}, to go on from ``checkpoint``.

    The same rule as :func:`keep_settings` for one domain, whose configuration is the file ``config``.  An option of
    the command may have set a field the file does not name, so only what stands at this release's default is taken
    from the checkpoint.  ``leave`` names what the nest's place decides.
    """

    from gpuwm.io import restart

    keep_widths(checkpoint)

    try:
        header = restart.read_restart_header(Path(checkpoint))
    except (OSError, ValueError, KeyError, RuntimeError):
        return {}               # the admission that follows reads it too and says what is wrong
    named = frozenset().union(*named_in(config).values())
    values = {key: value for key, value in _ran_otherwise(header, cfg, checkpoint).items()
              if key not in named and key not in leave
              and _plain(getattr(cfg, key, None)) == _plain(restart._run_config_default(key))
              and getattr(cfg, key, None) not in (None, "auto")}
    _at_values(cfg, values, header)
    return values


def _scheme(key: str, run) -> str:
    """`` (mp_physics = 26)``: the option a version setting belongs to."""

    from gpuwm.core.wrf_later import READ_WHEN
    from gpuwm.mp_generations import MP_GENERATION_SELECTORS

    option = ("mp_physics" if key in MP_GENERATION_SELECTORS
              else READ_WHEN[key][0][0] if key in READ_WHEN else SCHEME_OF.get(key))
    value = getattr(run, option, None) if option else None
    return "" if value is None else f" ({option} = {int(value)})"


def moved_defaults(headers, run) -> tuple[str, str]:
    """(which defaults moved, the settings that keep the earlier ones), in words."""

    moved = list(dict.fromkeys(
        entry for header in headers for entry in header.get(MOVED_DEFAULTS_KEY, ())))
    return ("; ".join(f"{key} {'(new)' if was is None else repr(was)} -> {now!r}{_scheme(key, run)}"
                      for key, was, now in moved),
            ", ".join(f"{key} = {was!r}" for key, was, _ in moved if was is not None))


def without_radiation_layout(setup):
    """``setup`` (a physics setup identity) without the radiation's column chunk.

    Breakage: a run carried on by a release, or beside another load, that takes
    more columns at once was refused as "these components differ: radiation"
    with every table, gas and coordinate the same.  Each column is computed on
    its own, so how many go together is no part of the forecast.  That holds
    in strict numerics too: there a run in tiles was refused the checkpoint
    of the same run computed whole.
    """

    def bare(value):
        if isinstance(value, Mapping):
            return {key: bare(item) for key, item in value.items()
                    if key not in RADIATION_LAYOUT}
        return [bare(item) for item in value] if isinstance(value, list) else value

    if not isinstance(setup, Mapping) or "radiation" not in setup:
        return setup
    return {**setup, "radiation": bare(setup["radiation"])}


def where_they_differ(stored, live, limit: int = 3) -> str:
    """`` (tables table_set, ...)``: the entries inside a component that differ."""

    found = []

    def walk(one, two, at):
        if one == two:
            return
        if isinstance(one, Mapping) and isinstance(two, Mapping):
            for key in sorted(set(one) | set(two), key=str):
                walk(one.get(key), two.get(key), (*at, str(key)))
        elif at:
            found.append(" ".join(at[-2:]))

    walk(stored, live, ())
    more = f" and {len(found) - limit} more" if len(found) > limit else ""
    return f" ({', '.join(found[:limit])}{more})" if found else ""


def missing_arrays(header, names, run) -> str:
    """The sentence for arrays this release needs and the checkpoint does not hold."""

    moved, keep = moved_defaults((header,), run)
    return (f"  gpuwm {_this_version()} needs {', '.join(sorted(names))} for this run, and the "
            f"checkpoint of {writer_version(header)} does not hold it."
            + (f"  Defaults that changed since then: {moved}.  With {keep} the run may go on as it "
               "was started." if keep else ""))


def add_way_out(error, header) -> None:
    """Say in ``error`` how a forecast of another release can still be finished."""

    version = writer_version(header)
    if not other_release(header) or not error.args or "was started with gpuwm" in str(error):
        return
    this = _this_version()
    chosen = any(getattr(each, "settings_changed", False) for each in (error, error.__cause__))
    error.args = (f"{str(error).rstrip()}\nThis run was started with gpuwm {version}.  " + (
        "Set what is named above back to the value in the restart file to go on, finish the run with "
        f"gpuwm {version}, or start it again with {this}." if chosen else
        f"Finish it with gpuwm {version}, or start it again with {this}."),)


def says_the_way_out(validate):
    """Decorate a checkpoint validator: :func:`add_way_out` on what it refuses."""

    signature = inspect.signature(validate)

    @functools.wraps(validate)
    def checked(*args, **kwargs):
        try:
            return validate(*args, **kwargs)
        except (ValueError, RuntimeError) as error:
            from gpuwm.io import restart

            try:
                header = restart.read_restart_header(
                    signature.bind_partial(*args, **kwargs).arguments["path"])
            except Exception:  # the file itself is what was refused
                raise error
            add_way_out(error, header)
            raise

    return checked


def keep_notes(header, read) -> None:
    """Bring what the check of ``read``, a member's own copy, noted into ``header``."""

    if read is header:
        return
    for key in (NOTES_KEY, MOVED_DEFAULTS_KEY, SETTLED_KEY, PREPARED_AGAIN_KEY):
        if key in read:
            header[key] = read[key]


def note(header, words: str) -> None:
    """Keep ``words`` for :func:`said`.  ``header`` is the loaded copy."""

    header.setdefault(NOTES_KEY, []).append(str(words))


def same_start_and_forcing(header, state, elapsed) -> bool:
    """Is the live setup the checkpoint's, with boundary intervals added after it?

    The checkpoint's setup digest covers the base state, coordinates, map
    factors and every boundary interval its run had.  The same digest over
    the live state seen with only its first intervals is equal exactly when
    all of those are byte-identical, so what a longer preparation may add is
    intervals past the end, and nothing else.
    """

    from gpuwm.io import restart

    boundaries = getattr(state, "lateral_boundaries", None)
    intervals = getattr(boundaries, "intervals", None)
    before = stored_run_seconds(header)
    wanted = header.get("setup_fingerprint")
    if intervals is None or before is None or not isinstance(wanted, str):
        return False
    total = len(intervals)
    # A series whose tables are built as they are read says its times without that.
    bounds = getattr(intervals, "bounds", None)

    def end(index):
        return float(intervals[index].end_seconds if bounds is None else bounds[index][1])

    # The interval the shorter run ended in, then its neighbours: a source
    # may prepare one frame past the end, or have ended inside an interval.
    last = next((index for index in range(total) if end(index) >= before), total - 1)
    for count in dict.fromkeys((last + 1, last + 2, last)):
        if not 1 <= count < total:
            continue
        if end(count - 1) < float(elapsed):
            continue
        view = restart._ReadyPrefixState(state, intervals, count=count)
        if restart.setup_fingerprint_matches(view, wanted):
            return True
    return False


#: The last series digested here and its digests: no step changes an interval.
_DIGESTED = [None, ()]


def holds_its_intervals(state) -> bool:
    """Is this a domain with outside boundaries whose whole series is in memory?"""

    intervals = getattr(getattr(state, "lateral_boundaries", None), "intervals", None)
    return (isinstance(intervals, (tuple, list)) and len(intervals) > 0
            and getattr(state, "_nest_restart_classification", None) is None)


def boundary_intervals(state) -> dict | None:
    """The setup without its boundary series, and one digest for each interval of that.

    The setup digest covers the whole series, so with it alone a run that is
    given fewer boundary files cannot be compared.  Only a series held in
    memory, as made from met_em or a boundary file, comes shorter with the
    run; a prepared one is read as a whole.  None for every other domain.
    """

    from gpuwm.io import restart
    from gpuwm.state_serialization_contract import boundary_interval_sha256

    if not holds_its_intervals(state):
        return None
    boundaries, intervals = state.lateral_boundaries, state.lateral_boundaries.intervals
    if _DIGESTED[0] is not intervals:
        _DIGESTED[:] = intervals, [boundary_interval_sha256(interval) for interval in intervals]
    return {"setup": restart.setup_core_fingerprint(state),
            "rows": [int(boundaries.spec_bdy_width), int(boundaries.spec_zone), int(boundaries.relax_zone)],
            "sha256": list(_DIGESTED[1])}


def same_start_and_fewer_intervals(header, state, elapsed) -> bool:
    """Is the live setup the checkpoint's, with only the first part of its boundary series?

    What the run no longer has lies after its last interval, and the restore
    itself refuses a series that ends before the checkpoint.
    """

    stored = header.get(INTERVALS_KEY)
    if not isinstance(stored, Mapping):
        return False
    live = boundary_intervals(state)
    if live is None or float(state.lateral_boundaries.intervals[-1].end_seconds) < float(elapsed):
        return False
    count = len(live["sha256"])
    if count >= len(stored["sha256"]) or {**stored, "sha256": stored["sha256"][:count]} != live:
        return False
    header[FEWER_INTERVALS_KEY] = True
    return True


def prepared_again(header, stored, state) -> bool:
    """Does another release's forecast go on over this release's preparation?

    ``al`` and ``alt`` in the checkpoint differ by the base inverse density
    its perturbations stand on, which carries the terrain, the levels and the
    base profile of every column.  Where feedback from a nest has moved the
    base under that nest, the outermost columns, which no nest covers, are
    compared.
    """

    import numpy as np

    from gpuwm.io import restart

    if not other_release(header):
        return False
    al, alt = stored.get("state/al"), stored.get("state/alt")
    base = getattr(state, "alb", None)
    if al is None or alt is None or base is None:
        return False
    base = restart._host(base)
    if base.ndim == 1:  # one profile, over flat ground
        base = base[:, None, None]
    if alt.shape != al.shape or alt.ndim != 3 or base.shape[0] != alt.shape[0]:
        return False
    try:
        base = np.broadcast_to(base, alt.shape)
    except ValueError:
        return False
    sides = [np.s_[...]]
    if header.get("strict_feedback_base") is not None:
        sides = [np.s_[:, 0, :], np.s_[:, -1, :], np.s_[:, :, 0], np.s_[:, :, -1]]
    for side in sides:
        live = base[side].astype(np.float64)
        written = alt[side].astype(np.float64) - al[side]
        if not (np.abs(written - live) <= BASE_ROUND_OFF * np.abs(live)).all():
            return False
    header[PREPARED_AGAIN_KEY] = getattr(state, "lateral_boundaries", None) is not None
    return True


def _without_run_length(plan):
    if not isinstance(plan, Mapping):
        return plan
    return {name: value for name, value in plan.items()
            if name not in ("run_seconds", "total_steps", "forecast_seconds")}


def _leave_defaults_to_the_domains(one: dict, two: dict) -> None:
    """Take the settings that stand at this release's default out of both experiments.

    Each domain's own check compares every setting by name and knows whether
    the default moved or the user did (:func:`only_a_default_moved`), or
    whether WRF settles the value itself (:func:`settled_as_wrf`).
    """

    from gpuwm.io import restart
    from gpuwm.scheme_settings import wrf_scalar_pblmix

    sides = [side.get("experiment_identity") for side in (one, two)]
    if not all(isinstance(side, Mapping) and isinstance(side.get("domains"), (list, tuple))
               for side in sides):
        return
    sides = [json.loads(json.dumps(side, default=str)) for side in sides]
    for before, now in zip(*(side["domains"] for side in sides)):
        if not isinstance(before.get("run"), dict) or not isinstance(now.get("run"), dict):
            continue
        for key in SETTLED_AS_WRF:
            was, value = (run.get(key, restart._run_config_default(key)) for run in (before["run"], now["run"]))
            if was != value and wrf_scalar_pblmix({**now["run"], key: was})[0] == value:
                before["run"].pop(key, None)
                now["run"].pop(key, None)
        for key, value in list(now["run"].items()):
            # Or at what its absence stands for: a run that keeps the settings of a release that did not have the key.
            if value == _plain(restart._run_config_default(key)) or (
                    key not in before["run"] and key in restart.ECHO_ABSENT_RUN_VALUES
                    and value == restart.ECHO_ABSENT_RUN_VALUES[key]):
                del now["run"][key]
                before["run"].pop(key, None)
    one["experiment_identity"], two["experiment_identity"] = sides


def accepts(header, model, *, longer_run: bool | None = None) -> bool:
    """Do the named identity components differ only in build, or in length?

    Asked where the outer fingerprint does not match.  Each member's own
    settings, setup, boundary series and schemes have been compared before
    this, so a component dropped here is one those checks already cover.
    """

    from gpuwm.io import restart

    stored = header.get("experiment_fingerprint_components")
    live = restart._fingerprint_components(model)
    if longer_run is None:
        longer_run = longer(header, _root_run(model))
    # A run that ends earlier, or was given fewer boundary files, has another preparation as a whole too.
    less = not longer_run and (shorter(header, _root_run(model)) or bool(header.get(FEWER_INTERVALS_KEY)))
    released = other_release(header)
    if not isinstance(stored, Mapping) or not isinstance(live, Mapping):
        # A release that recorded the digest alone: what its members record
        # is what there is to compare, and that has been compared.
        return released and not isinstance(header.get("relocation"), Mapping)
    loose = set() if _strict() else set(BUILD_COMPONENTS)
    if longer_run or less or released:
        loose |= PREPARATION_COMPONENTS
    one = {name: value for name, value in stored.items() if name not in loose}
    two = {name: value for name, value in live.items() if name not in loose}
    if released:
        _leave_defaults_to_the_domains(one, two)
    if longer_run or less:
        for side in (one, two):
            if "execution_plan" in side:
                side["execution_plan"] = _without_run_length(side["execution_plan"])
        if (isinstance(one.get("input_catalog"), Mapping)
                and isinstance(two.get("input_catalog"), Mapping)
                and all(words.endswith(" is new" if longer_run else " is gone") for words in
                        restart._catalog_differences(one["input_catalog"], two["input_catalog"]))):
            one.pop("input_catalog"), two.pop("input_catalog")
    return restart._identity_matches_under_current_rules(
        {"experiment_fingerprint_components": one},
        SimpleNamespace(_experiment_fingerprint_components=two))


def _root_run(model):
    root = getattr(model, "root", None)
    return getattr(getattr(root, "cfg", None), "run", None)


def _hours(seconds: float) -> str:
    return f"{seconds / 3600.0:g} h"


def said(headers: Mapping, model) -> list[str]:
    """What differs between the checkpoint and this run, one plain line each."""

    header = next(iter(headers.values()), None)
    if header is None:
        return []
    lines = []
    version = writer_version(header)
    again = any(member.get(PREPARED_AGAIN_KEY) for member in headers.values())
    moved, keep = moved_defaults(headers.values(), _root_run(model))
    if other_release(header):
        lines.append(f"This run was started with gpuwm {version} and goes on with {_this_version()}.  "
                     + settings_words(version) + (", but for what is named below" if moved else "")
                     + ("; the grid matches, and the boundary data was prepared again by this release."
                        if again else "; the grid and the boundary data match.")
                     + "  What was mended in the program since then applies from here on.")
    if moved:
        lines.append(f"Another value from here on: {moved}."
                     + (f"  To keep the earlier one, set {keep} in its configuration file (TOML)." if keep else ""))
    # WRF's own rule and no default: the page called it one that moved, with a way back no file has.
    lines += dict.fromkeys(words + "." for member in headers.values() for words in member.get(SETTLED_KEY, ()))
    changed = list(dict.fromkeys(
        words for member in headers.values() for words in member.get(NOTES_KEY, ())))
    if changed:
        lines.append("Computed differently from here on: " + "; ".join(changed) + ".")
    lines += other_widths(headers)
    run = _root_run(model)
    if longer(header, run):
        lines.append(f"The forecast ran to {_hours(stored_run_seconds(header))} and goes on to "
                     f"{_hours(float(run.run_seconds))}: same start"
                     + ("." if again else ", same boundary data up to there."))
    elif shorter(header, run):
        lines.append(f"The forecast was to run to {_hours(stored_run_seconds(header))} and now ends at "
                     f"{_hours(float(run.run_seconds))}.")
    return lines


def settings_words(version) -> str:
    """The words every door says once when a run is carried on by another release."""

    return f"It goes on with the settings it began with ({version})"


def layout_words(note) -> str | None:
    """``whole``, ``in 4 tiles of 66x60 cells``, ``in 2 slabs on 2 cards``; None where the file does not say."""

    from gpuwm.io import restart

    mode = restart.header_written_mode({restart.WRITTEN_MODE_HEADER_KEY: note})
    if mode == restart.RESIDENT_WRITTEN_MODE:
        return "whole"
    if mode != restart.STREAMED_WRITTEN_MODE or not note.get("count"):
        return None
    parts, cards = str(note.get("parts", "tiles")), int(note.get("cards", 1))
    size = "" if parts != "tiles" else " of {1}x{0} cells".format(*note["tile"])
    over = f" on {cards} cards" if cards > 1 else " on one card" if parts != "tiles" else ""
    return f"in {int(note['count'])} {parts}{size}{over}"


def other_layout(headers: Mapping, domains: Mapping) -> str | None:
    """The line for domains that were computed in another layout up to here.

    ``domains`` is grid id -> the live state, or what steps it.
    """

    from gpuwm.io import restart

    moves = []
    for gid, domain in sorted(domains.items()):
        header = headers.get(gid)
        if domain is None or not isinstance(header, Mapping) or header.get("domain_lifecycle") == "NOT_STARTED":
            continue
        live = restart.layout_of(domain)
        before = layout_words(header.get(restart.WRITTEN_MODE_HEADER_KEY))
        now = layout_words({"mode": live["mode"], **live.get("layout", {})})
        if before and now and before != now:
            moves.append(f"d{int(gid):02d} was computed {before}, now {now}")
    return f"The run goes on in another layout: {'; '.join(moves)}." if moves else None


def announce(headers: Mapping, model, domains: Mapping | None = None) -> list[str]:
    """Say :func:`said` once and keep it on the model for the run's record.

    ``domains`` (:func:`other_layout`) adds the line for another layout.
    """

    import sys

    lines = said(headers, model)
    moved = other_layout(headers, domains or {})
    if moved:
        lines.append(moved)
    for line in lines:
        # "note:" is the form that ``gpuwm go`` hands on from the run to the terminal.
        print(f"note: {line}", file=sys.stderr, flush=True)
    if lines:
        model._restart_differs = tuple(lines)
    return lines
