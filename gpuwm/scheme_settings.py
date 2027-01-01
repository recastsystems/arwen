"""The settings one scheme reads and :func:`gpuwm.config.validate_run_config` refuses under any other.

A grid that runs another scheme, or none, than the grid it takes its settings from leaves them behind.  THE BREAKAGE:
an LES or storm-scale nest took its parent's (or its tree's ``[shared]``) bl_mynn_mixscalars, spp_pbl, kf_edrates or
grav_settling without the scheme that reads it, and the whole run was refused for a key its author never gave the nest.
``gpuwm downscale`` (:mod:`gpuwm.downscale`) and the experiment loader (:func:`gpuwm.experiment.build_experiment`) read
this one table.
"""
from __future__ import annotations

from types import SimpleNamespace


def _is(name, *wanted):
    return lambda run: getattr(run, name) in wanted


def scheme_settings() -> dict:
    """``{setting: does this run read it}``."""
    from gpuwm.config import (CUMULUS_PARAMETER_IDENTITY_RULES, G3_RUN_DEFAULTS, GRELL_3D_CU_PHYSICS,
                              GRELL_FAMILY_DEFAULTS, GRELL_FAMILY_READS, MYNN_PBL_OPTION_IDENTITY, MYNN_QN_MIX_KEYS,
                              SASE_FAIL_CLOSED_DEFAULTS, SASE_PBL_SCHEME, TOPO_WIND_PBL_SCHEMES, RunConfig,
                              carries_aerosol_numbers, is_p3)
    from gpuwm.core.mp_column_schemes import MP_COLUMN_SCHEMES
    from gpuwm.core.wdm6_constants import WDM_SCHEMES
    from gpuwm.lightning_contract import CLOUD_TOP_PROVIDERS, GRAUPEL_PROVIDERS, LIGHTNING_OPTIONS

    rows = {key: _is("cu_physics", *readers) for key, (_, readers) in CUMULUS_PARAMETER_IDENTITY_RULES.items() if readers}
    # Grell-Devenyi (93) reads the ensemble sizes; radiation feedback keeps Grell-Freitas' averaging length.
    rows.update(dict.fromkeys(G3_RUN_DEFAULTS, _is("cu_physics", GRELL_3D_CU_PHYSICS, 93)))
    rows["convtrans_avglen_m"] = lambda run: (run.cu_physics in {GRELL_3D_CU_PHYSICS, 93}
                                              or run.cu_physics == 3 and bool(run.cu_rad_feedback))
    rows.update({key: _is("cu_physics", *(cu for cu, keys in GRELL_FAMILY_READS.items() if key in keys))
                 for key in GRELL_FAMILY_DEFAULTS})
    rows.update(kfeta_trigger=_is("cu_physics", 1), bmj_rad_feedback=_is("cu_physics", 2),
                spp_conv=_is("cu_physics", 3))
    rows.update(dict.fromkeys(
        ("rad_shade", "rad_shade_mode", "rad_shade_anvil_hops", "rad_shade_terrain"),
        lambda run: (run.ra_sw_physics if getattr(run, "ra_sw_physics", -1) != -1 else getattr(run, "ra_physics", 0)) == 4))
    rows.update(dict.fromkeys(("bl_mynn_tkeadvect", *MYNN_QN_MIX_KEYS), _is("bl_pbl_physics", 5)))
    # WRF turns scalar_pblmix off domain by domain, where MYNN mixes its own numbers (share/module_check_a_mundo.F).
    rows["scalar_pblmix"] = lambda run: not (run.bl_pbl_physics == 5 and any(getattr(run, key) == 1
                                                                             for key in MYNN_QN_MIX_KEYS))
    # icloud_bl is taken off MYNN at either value, and Deng's shallow scheme needs its 0.
    rows.update(dict.fromkeys((key for key in MYNN_PBL_OPTION_IDENTITY if key != "icloud_bl"), _is("bl_pbl_physics", 5)))
    # 1 and 2 are taken under any scheme and stay as written; 0 is WRF 4.7.1's MYNN alone.
    rows["bl_mynn_mixlength"] = lambda run: run.bl_pbl_physics == 5 or run.bl_mynn_mixlength != 0
    rows.update(dict.fromkeys(("spp_pbl", "pbl3d_opt"),
                              lambda run: run.bl_pbl_physics == 5 and run.sf_sfclay_physics == 5))
    rows.update(dict.fromkeys(("winter_pbl",), _is("bl_pbl_physics", 5)))
    rows["topo_wind"] = _is("bl_pbl_physics", *TOPO_WIND_PBL_SCHEMES)
    rows["tc_horizontal_length_m"] = lambda run: run.km_opt in (3, 4) and run.diff_opt == 2
    # The prognostic TKE closure has a budget of its own.
    rows["tke_budget"] = lambda run: run.bl_pbl_physics == 5 or run.km_opt == 2
    rows.update(dict.fromkeys(SASE_FAIL_CLOSED_DEFAULTS, _is("bl_pbl_physics", SASE_PBL_SCHEME)))
    rows.update(dict.fromkeys(("sf_surface_mosaic", "opt_thcnd", "rdmaxalb", "ua_phys"), _is("sf_surface_physics", 2)))
    rows["spp_lsm"] = _is("sf_surface_physics", 3)
    rows.update(dict.fromkeys(("ruc_version", "land_flux", "land_flux_use_urban_frac"),
                              _is("sf_surface_physics", 3)))
    rows["noahmp_wetland"] = _is("sf_surface_physics", 4)
    rows["ifsnow"] = _is("sf_surface_physics", 1)
    # WRF's sea-ice column runs beside Noah and Noah-MP.
    rows.update(dict.fromkeys(("seaice_albedo_opt", "seaice_snowdepth_opt", "seaice_thickness_opt",
                               "seaice_thickness_default", "seaice_snowdepth_min", "seaice_snowdepth_max"),
                              _is("sf_surface_physics", 2, 4)))
    fields = RunConfig.__dataclass_fields__
    rows.update(dict.fromkeys((key for key in fields if key.startswith("nssl_")), _is("mp_physics", 18)))
    # tempo_version and tempo_hailhyperaware are taken under any scheme and stay as written.
    rows.update(dict.fromkeys(("tempo_ml_for_bl_nc", "tempo_surface_emission_before", "tempo_rain_snow_limiter",
                               "wet_hail", "wet_hail_refl_mode",
                               "wet_hail_refl_blend", "wet_hail_phys_frac",
                               "wet_hail_physics", "wet_hail_radar", "wet_hail_cloud_riming",
                               "tempo_precision", "tempo_inner_seconds", "tempo_sedi_semi", "tempo_decfl",
                               "tempo_profile"), _is("mp_physics", 900)))
    rows.update(dict.fromkeys(("wdm6_hail_opt", "wdm6_ccn_conc"), _is("mp_physics", *WDM_SCHEMES, 27)))
    rows.update(dict.fromkeys(("accum_mode", "aitken_mode", "coarse_mode"), _is("mp_physics", 11)))
    rows.update(dict.fromkeys(("force_read_thompson", "write_thompson_tables", "write_thompson_mp38table"),
                              _is("mp_physics", 38)))
    rows.update(dict.fromkeys(("p3_backend", "p3_wet_ice_refl"), lambda run: is_p3(run.mp_physics)))
    for scheme, row in MP_COLUMN_SCHEMES.items():
        rows.update(dict.fromkeys(row.switches, _is("mp_physics", scheme)))
    rows["use_rap_aero_icbc"] = lambda run: carries_aerosol_numbers(run.mp_physics)

    def flashes(run):
        option = LIGHTNING_OPTIONS.get(run.lightning_option, {})
        return ((not option.get("requires_cloud_top") or run.cu_physics in CLOUD_TOP_PROVIDERS)
                and (not option.get("requires_graupel") or run.mp_physics in GRAUPEL_PROVIDERS))

    rows["lightning_option"] = flashes
    rows["aercu_opt"] = lambda run: run.mp_physics == 40 and run.cu_physics == 11
    rows["satmedmf_options"] = rows["satmedmf_precision"] = _is("bl_pbl_physics", 901)
    rows["gfs_sas_precision"] = _is("cu_physics", 94)
    # The aerosol-aware Thompson schemes settle their cloud water themselves.
    rows["grav_settling"] = lambda run: run.mp_physics not in (28, 29)
    return rows


def _resolved(settings) -> SimpleNamespace:
    from gpuwm.config import RunConfig

    values = {name: field.default for name, field in RunConfig.__dataclass_fields__.items()}
    values.update({name: value for name, value in settings.items() if value is not None})
    if isinstance(values["mp_physics"], str):
        from gpuwm.microphysics_schemes import resolve_mp_physics
        values["mp_physics"] = resolve_mp_physics(values["mp_physics"])
    return SimpleNamespace(**values)


def read_by(settings) -> set[str]:
    """The scheme settings the schemes of ``settings`` read."""
    run = _resolved(settings)
    return {key for key, reads in scheme_settings().items() if reads(run)}


def unread_settings(settings, stated=()) -> dict:
    """``{setting: its default}`` for what ``settings`` holds off its default and its schemes do not read, less ``stated``."""
    run, unread = _resolved(settings), {}
    for key, reads in scheme_settings().items():
        default = _default(key)
        if key in settings and key not in stated and getattr(run, key) != default and not reads(run):
            unread[key] = default
    return unread


#: WRF's THOMPSONAERO and RCON_MP_SCHEME.
WRF_MIXES_INPUT_AEROSOL = (28, 29)


def aerosol_from_input(run) -> bool:
    """Whether the aerosol numbers come from the input: WRF's ``use_aero_icbc .or. use_rap_aero_icbc``.

    real.exe carries the first as aer_init_opt = 1 and the second as 2.  ``auto`` on a domain with lateral boundaries is
    the monthly climatology: such a run is refused where the data set is missing
    (:func:`gpuwm.config.mp28_aerosol_lateral_forcing_precondition`)."""
    source = run.mp28_aerosol_source or "auto"
    return bool(run.use_rap_aero_icbc or run.aer_init_opt in (1, 2) or source in ("climatology", "analysis")
                or source == "auto" and (run.specified or run.nested))


def wrf_scalar_pblmix(settings) -> tuple[int, str]:
    """``(scalar_pblmix as WRF runs one domain with these settings, why that is not the value they hold)``.

    share/module_check_a_mundo.F, domain by domain: mp_physics 28 and 29 with aerosol from the input run 1 whatever the
    namelist says and whatever the boundary layer is; MYNN that mixes the numbers itself then runs 0 (:2491-2526 in
    4.7.1; 4.8.1 counts bl_mynn_mixnumcon and bl_mynn_mixaerosols too).  THE BREAKAGE: at the stated 0 the aerosol
    numbers stayed in the lowest layer, 14 % from WRF's there after 90 minutes.

    A boundary layer called less often than every step (bldt) mixes no numbers here, so such a domain keeps its 0.
    The one rule of the loaders, the namelist importer, the HRRR route and ``gpuwm downscale``."""
    from gpuwm.config import MYNN_QN_MIX_KEYS, scalar_pblmix_exchange

    run = _resolved(settings)
    held = run.scalar_pblmix
    if type(held) is not int or held not in (0, 1):
        return held, ""         # validate_run_config names it
    itself = [key for key in MYNN_QN_MIX_KEYS if getattr(run, key) == 1]
    if run.bl_pbl_physics == 5 and itself:
        return 0, held and f"MYNN mixes the numbers itself there ({itself[0]} = 1), and WRF turns the other mixing off"
    if held or run.mp_physics not in WRF_MIXES_INPUT_AEROSOL or not aerosol_from_input(run):
        return held, ""
    exchange = scalar_pblmix_exchange(run)
    if exchange is None:
        return 0, ""            # a boundary layer WRF does not have
    if not exchange["writes_exch_h"]:
        return held, ""         # no boundary layer: nothing is mixed at either value, and the file's stands
    if run.bldt:
        return 0, (f"WRF mixes the aerosol, cloud and ice numbers in the boundary layer there, which needs bldt = 0 "
                   f"here (it is {run.bldt:g})")
    return 1, (f"WRF mixes the aerosol, cloud and ice numbers in the boundary layer where mp_physics = {run.mp_physics} "
               "takes its aerosol from the input")


def settle_scalar_pblmix(values: dict) -> str:
    """Give one domain's settings WRF's ``scalar_pblmix``, in place; the words for :func:`say_scalar_pblmix`."""
    try:
        value, why = wrf_scalar_pblmix(values)
    except (TypeError, ValueError):
        return ""               # validate_run_config names the bad key
    before = values.get("scalar_pblmix")
    if value != (before or 0):
        values["scalar_pblmix"] = value
    if not why:
        return ""
    written = "the file leaves it at 0" if before is None else f"the file has {before}"
    return f"scalar_pblmix {'stays' if value == (before or 0) else 'is'} {value}{{on}} ({written}): {why}"


def say_scalar_pblmix(settled: dict) -> None:
    """One line for each entry of ``{words: the domains, or none for a run without a tree}``.

    It names no file: each stage of a launch loads a copy of the configuration under a name of its own, and the terminal
    leaves out only a line it has shown word for word.  THE BREAKAGE: one preparation said this seven times."""
    from gpuwm.explain import warn

    for words, domains in settled.items():
        on = " on " + ", ".join(f"d{int(grid_id):02d}" for grid_id in domains) if domains else ""
        warn(words.format(on=on), once=True)


def _default(key):
    from gpuwm.config import RunConfig

    return RunConfig.__dataclass_fields__[key].default
