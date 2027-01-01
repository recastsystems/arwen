"""One name for a whole physics suite: ``physics_suite = "hrrr_next"`` in [shared] or [run].

EXPERIMENTAL and off unless named (docs/hrrr-next.md).  The name stands for the rows below.  It is resolved where a
configuration's TOML is parsed (gpuwm.config_authority), so every reader sees the settings themselves.  A file written
for another suite spells that suite's schemes, so the rows replace them; only a stage the file sets to false itself
stays off.
"""
from __future__ import annotations

import re
import warnings
from collections.abc import MutableMapping

SUITE_KEY = "physics_suite"

#: The four stages the suite adds to its schemes, each a switch of its own.
MODULE_SWITCHES = ("wet_hail", "winter_pbl", "land_flux", "rad_shade")

SUITES = {
    "hrrr_next": {
        "mp_physics": 900, "tempo_ml_for_bl_nc": True,
        "bl_pbl_physics": 5, "bl_mynn_version": "mynn_v611", "bl_mynn_mixlength": 1, "bl_mynn_mixaerosols": 1,
        "scalar_pblmix": 0,
        "sf_sfclay_physics": 5, "mynn_sfclay_variant": "mynnsfc_v610", "sf_mynn_sfcflux_land": 1,
        "sf_mynn_sfcflux_water": 0,
        "sf_surface_physics": 3, "num_soil_layers": 9, "ruc_version": "ruc_8c9f1a8", "ruc_irrigation": "wrf_461",
        "ruc_snow": "wrf_461", "ruc_qvg_cold_start": "wrf", "ruc_2m_diagnostic": "flux", "alb_sol": 0,
        "rdlai2d": True,
        "ra_lw_physics": 4, "ra_sw_physics": 4, "ra_rrtmg_variant": "rrtmg_legacy", "swint_opt": 1,
        "gwd_opt": 3, "cu_physics": 0,
        **dict.fromkeys(MODULE_SWITCHES, True),
    },
}
#: Settings each [[domain]] row carries itself (an experiment file refuses them in [shared]); one it states stands.
PER_DOMAIN = ("cu_physics",)
#: The shipped suite whose file `gpuwm domain --physics-suite` starts from: the one with the same soil, start and dynamics.
BASE_PROFILE = {"hrrr_next": "thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1"}
#: What a domain of the suite runs, for the head of a file and the screen.
WORDS = {"hrrr_next": "HRRR-Next (experimental): TEMPO microphysics with wet hail, MYNN-EDMF 6.1.1 with the winter boundary "
                      "layer, RUC land surface with land flux, RRTMG with radiation shading, cumulus only where a domain names it"}


def catalog_rows() -> list[dict[str, object]]:
    """The suites by name as ``gpuwm physics-catalog`` lists them."""
    return [{"id": suite, "words": WORDS[suite], "experimental": True, "settings": dict(rows),
             "command": f"gpuwm domain ... --physics-suite {suite}", "file": f'{SUITE_KEY} = "{suite}" in [shared]',
             "page": "docs/hrrr-next.md"} for suite, rows in SUITES.items()]


def refuse_exact_numerics(cfg, *, starting: bool = True) -> None:
    """The suite's stages exist in 32-bit fast numerics alone: no WRF release has them to match.

    ``starting`` False asks about GPUWM_WRF_EXACT only: a file may be read and written in a strict process, not run."""
    on = [name for name in MODULE_SWITCHES if getattr(cfg, name, False) is True]
    if not on:
        return
    from gpuwm.numerics import strict_promised
    from gpuwm.wrf_exact import ENABLED
    if ENABLED or (starting and strict_promised()):
        raise ValueError(f"{', '.join(on)} (physics_suite = \"hrrr_next\") run in fast numerics only: no WRF release has these "
                         f"stages, so {'GPUWM_WRF_EXACT=1' if ENABLED else 'strict numerics (GPUWM_NUMERICS=strict)'} has nothing "
                         "to match. Leave the exact mode off, or name another suite")


def whole_only(cfg) -> str | None:
    """Why a domain with a scheme or stage of the suite does not run in tiles, or None."""
    on = [name for name in MODULE_SWITCHES if getattr(cfg, name, False) is True]
    on += [f"{key} = {SUITES['hrrr_next'][key]!r}" for key in ("bl_mynn_version", "ruc_version")
           if getattr(cfg, key, None) == SUITES["hrrr_next"][key]]
    return (f"runs {', '.join(on)} (physics_suite = \"hrrr_next\"), which runs with its domain whole on the card, or divided "
            "over several cards ([devices]), and not in tiles") if on else None


def _written(value) -> str:
    return str(value).lower() if isinstance(value, bool) else f'"{value}"' if isinstance(value, str) else str(value)


def named_in_text(text: str, suite: str) -> str:
    """The experiment file ``text`` running ``suite`` (``gpuwm domain --physics-suite``): its name as the first row of
    [shared], and its own values on the rows that spelled another suite's, so that whoever reads the file reads one set."""
    lines = text.splitlines(keepends=True)
    start = next((n for n, line in enumerate(lines) if line.strip() == "[shared]"), None)
    if start is None:
        raise ValueError("the emitted config has no [shared] table to carry --physics-suite")
    end = next((n for n in range(start + 1, len(lines)) if lines[n].lstrip().startswith("[")), len(lines))
    rows = {key: value for key, value in SUITES[suite].items() if key not in PER_DOMAIN}
    kept = [line for line in lines[start + 1:end] if line.split("=")[0].strip() not in rows]
    lines[start + 1:end] = [f"# {WORDS[suite]}.\n", "# The name sets the rows under it (docs/hrrr-next.md).\n",
                            f'{SUITE_KEY} = "{suite}"\n', *(f"{key} = {_written(value)}\n" for key, value in rows.items()), *kept]
    return re.sub(r"^# PHYSICS: .*$", lambda _: f"# PHYSICS: {WORDS[suite]}.", "".join(lines), count=1, flags=re.M)


def quick_shared_kernels(cfg) -> bool:
    """The domain runs a suite that takes the quick forms: hrrr_next alone.  The quick forms of the shared RRTMG and TEMPO kernels are taken there and nowhere else; every other
    suite keeps the source text, and so the words, it had.  The suite's own MYNN and RUC, which came with it, mark it as
    its four stages do, so a run with one stage switched off keeps its speed."""
    own = getattr(cfg, "bl_mynn_version", None) == "mynn_v611" and getattr(cfg, "ruc_version", None) == "ruc_8c9f1a8"
    return own or all(getattr(cfg, name, False) is True for name in MODULE_SWITCHES)


def suite_run(config: dict) -> str | None:
    """The suite a finished run's settings are, or None."""
    from types import SimpleNamespace

    return "hrrr_next" if quick_shared_kernels(SimpleNamespace(**config)) else None


#: The finest spacing (m) at which a downscaled child of the suite was run on the adaptive clock through a line of
#: storms: 1 km, 500 m and 333 m, three hours each.  A finer child keeps one fixed step unless --clock adaptive asks.
ADAPTIVE_CHILD_FROM_M = 333.0


def adaptive_child_by_default(cfg, dx_m: float) -> bool:
    """A child of ``gpuwm downscale`` on this suite follows its own Courant number when ``--clock`` is not given.

    THE BREAKAGE: on one step of 5 s per km a 1 km child took twice the time of a main domain of the suite."""
    return float(dx_m) >= ADAPTIVE_CHILD_FROM_M and quick_shared_kernels(cfg)


def with_named_suite(tables):
    """``tables`` with each named suite written out; without the key, the same object untouched."""
    if not isinstance(tables, MutableMapping):
        return tables
    for name in ("shared", "run"):
        table = tables.get(name)
        if not isinstance(table, MutableMapping) or SUITE_KEY not in table:
            continue
        suite = str(table[SUITE_KEY]).strip().lower()
        if suite not in SUITES:
            raise ValueError(f"{SUITE_KEY} = {table[SUITE_KEY]!r} in [{name}] is not a suite; known: {sorted(SUITES)}")
        rows = {k: v for k, v in SUITES[suite].items()
                if not (k in MODULE_SWITCHES and str(table.get(k, "")).strip(".").lower() in ("false", "0"))
                and not (k in PER_DOMAIN and k in table)}
        replaced = [f"{key} = {_written(value)} (the file: {_written(table[key])})" for key, value in rows.items()
                    if key in table and table[key] != value]
        if replaced:
            # BREAKAGE PREVENTED: a scheme edited by hand in such a file would not run, and nothing would say so.
            warnings.warn(f'physics_suite = "{suite}" sets {", ".join(replaced)}. To run another scheme, take the '
                          "suite's name out of the file", stacklevel=2)
        domains = tables.get("domain")
        if name == "shared" and isinstance(domains, list):
            for key in PER_DOMAIN:
                value = rows.pop(key, None)
                for row in domains:
                    if isinstance(row, MutableMapping) and value is not None:
                        row.setdefault(key, value)   # a coarse outer domain keeps the cumulus scheme it states
        out = {k: v for k, v in table.items() if k != SUITE_KEY}
        out.update(rows)
        tables = dict(tables, **{name: out})
    return tables
