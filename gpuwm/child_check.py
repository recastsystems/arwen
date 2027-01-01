"""``gpuwm check CHILD.toml``: what a downscaled child needs of the card.

THE BREAKAGE (28 Dec 2026): ``gpuwm downscale`` writes a child's
configuration, and ``gpuwm check`` of that file stopped on "unknown
table(s)/top-level key(s) ['static']", the table that says which land the
child is built on.  A child is no root forecast: its boundaries come from its
parent one interval at a time.  So it is priced here by the function that
prices it for ``gpuwm downscale`` and for the run
(:func:`gpuwm.downscale_pricing.price_child`), and the answer is theirs.
"""
from __future__ import annotations

import json
from pathlib import Path
from gpuwm.config_authority import config_tables


def is_child_config(path) -> bool:
    """Whether ``path`` is a downscaled child's configuration.

    A RunConfig file with the ``[static]`` table, which only a child's
    carries (:func:`gpuwm.config.load_config`).
    """

    from gpuwm.config_authority import read_config_authority
    from gpuwm.experiment import is_experiment_toml_bytes

    payload = read_config_authority(path).payload
    if is_experiment_toml_bytes(payload):
        return False
    return "static" in config_tables(payload)


#: What this file alone cannot answer, and the command that does.
_NOT_CHECKED = (
    "not checked here: the parent it starts from, its place in it and the disk; "
    "gpuwm downscale with this file as --child-config and --dry-run checks them")

#: Options of ``gpuwm check`` that ask something a child is not priced by.
_ROOT_ONLY = (("prepared_root", "--prepared-root"),
              ("wps_namelist", "--wps-namelist"),
              ("column_chunk", "--column-chunk"),
              ("reserve_gib", "--reserve-gib"), ("rail_mib", "--rail-mib"),
              ("forcing_interval_s", "--forcing-interval-s"))


def _card(args):
    """``(free bytes, capacity in GiB or None, device profile, basis)``."""
    from gpuwm import downscale_pricing
    from gpuwm.core.preflight import EXTERNAL_MARGIN_BYTES, GIB, apply_check_card
    from gpuwm.domain_wizard import card_assumed_free_gib, resolve_sizing_budget

    apply_check_card(args)
    for option, value in (("--vram-gib", args.vram_gib),
                          ("--free-gib", args.free_gib),
                          ("--budget-gib", args.budget_gib)):
        if value is not None and not 0 < value < float("inf"):
            raise ValueError(f"{option} {value:g} is not a size: pass a finite "
                             "number of GiB above zero")
    declared = downscale_pricing.DECLARED_BASIS
    if args.free_gib is not None:
        free = int(args.free_gib * GIB)
    elif args.budget_gib is not None:
        free = int(args.budget_gib * GIB) + EXTERNAL_MARGIN_BYTES
    elif args.vram_gib is not None:
        free = int(card_assumed_free_gib(args.vram_gib) * GIB)
    else:
        sizing = resolve_sizing_budget(None, None)
        return (int(sizing.free_bytes), sizing.vram_gib, sizing.device_profile,
                downscale_pricing.MEASURED_BASIS)
    if args.vram_gib is not None:
        free = min(free, int(args.vram_gib * GIB))
    if getattr(args, "_declared_card_profile", None) is not None:
        return free, args.vram_gib, args._declared_card_profile, declared
    from gpuwm.core.preflight import card_local_memory_profile
    return free, args.vram_gib, (
        None if args.vram_gib is None else card_local_memory_profile(args.vram_gib)), declared


def child_check_main(args) -> int:
    """Price one child; 0 it runs, 4 the card is too small, 5 the computer's
    memory is, 2 it could not be priced (``gpuwm check``'s own codes)."""
    from gpuwm import downscale_pricing
    from gpuwm.downscale import what_the_run_does
    from gpuwm.offline_child import (resolve_child_device_options,
                                     resolve_child_run_config,
                                     resolve_child_streaming_options)
    from gpuwm.core.devices import tiles_beside_split
    from tilestream.autoplan import CannotPlan

    path = Path(args.config)
    given = [flag for name, flag in _ROOT_ONLY
             if getattr(args, name, None) is not None]
    if args.alloc:
        given.append("--alloc")
    if given:
        raise ValueError(
            f"{path} is a downscaled child's configuration, and "
            f"{', '.join(given)} is for a forecast of its own: give the card "
            "with --vram-gib or --free-gib, or none to use this computer's")
    cfg = resolve_child_run_config(path)
    from gpuwm.ingest.start_maps import child_maps_refusal
    lacking = child_maps_refusal(cfg)
    if lacking is not None:
        raise ValueError(lacking)
    tiles = resolve_child_streaming_options(path, getattr(args, "tiles", None),
                                            getattr(args, "tiles_vram_gib", None))
    devices = resolve_child_device_options(
        path, getattr(args, "devices", None), tiles=tiles)
    tiles, _ = tiles_beside_split(devices, tiles)
    free, vram_gib, profile, basis = _card(args)
    machine = downscale_pricing.declared_machine(
        free_bytes=free, device_profile=profile, measured=basis == downscale_pricing.MEASURED_BASIS,
        name=getattr(profile, "name", None) or "declared card")
    code, pricing = 0, None
    try:
        pricing = downscale_pricing.price_child(
            cfg, tiles, machine=machine, basis=basis, vram_gib=vram_gib,
            profile=profile, choose_road=not devices.enabled, review=True)
    except CannotPlan as error:
        answer = {"how": "refused", "tiles": None, "sentence": str(error),
                  "short_of": ("computer memory" if error.resource == "host"
                               else "card")}
    else:
        answer, _, _ = what_the_run_does(cfg, pricing, machine)
        answer.pop("exit_code")     # the run's own; this command has others
    if answer["how"] == "refused":
        code = 5 if answer["short_of"] == "computer memory" else 4
    elif answer["how"] == "unknown":
        code = 2                    # not priced here, or only some cards of this size hold it
    if args.json:
        print(json.dumps({
            "config": str(path), "kind": "downscaled_child",
            "child_grid": {"nx": int(cfg.nx), "ny": int(cfg.ny),
                           "nz": int(cfg.nz), "dx": float(cfg.dx),
                           "dt": float(cfg.dt)},
            "free_bytes": free, "basis": basis, "would_run": answer,
            "estimate": (downscale_pricing.ESTIMATE if basis == downscale_pricing.DECLARED_BASIS
                         else None),
            "peak_envelope_bytes": (None if pricing is None
                                    else pricing.peak_envelope_bytes),
            "streaming": None if pricing is None else pricing.plan_entry(),
            "not_checked": _NOT_CHECKED, "exit_code": code,
        }, indent=2, allow_nan=False))
        return code
    card = ("this computer's card" if basis == downscale_pricing.MEASURED_BASIS
            else "a card")
    print(f"gpuwm check: {path} is a downscaled child of {cfg.nx} x {cfg.ny} x "
          f"{cfg.nz} cells at {cfg.dx:g} m, priced as gpuwm downscale prices "
          f"it, for {card} with {free / 1024 ** 3:.2f} GiB free.")
    print(f"gpuwm check: {answer['sentence']}")
    if basis == downscale_pricing.DECLARED_BASIS and answer["how"] != "unknown":
        print(f"gpuwm check: {downscale_pricing.ESTIMATE}")
    from gpuwm.core.rrtmgp import ordinary_solver_line
    # The parent's own top is only known at the start; the price above assumes the same one.
    deep = ordinary_solver_line(cfg, 10000.0, top_words="a model top at 100 hPa")
    if deep:
        print(f"gpuwm check: {deep}")
    print(f"gpuwm check: {_NOT_CHECKED}")
    return code
