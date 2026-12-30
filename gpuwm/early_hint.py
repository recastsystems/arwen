"""Speculative compile shape for a local prepared forecast.

The live admission remains authoritative, including when terrain changes
the acoustic halo or the card's free memory changes after the preview.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import os
import re
import subprocess


def _capability(value):
    # Probe profiles store CuPy's decimal digits. The management tool
    # reports the two components separated by a dot.
    match = re.fullmatch(r"([1-9][0-9]?)\.?([0-9])", str(value))
    return "".join(match.groups()) if match else None


def _select_card(text, visible):
    rows = [tuple(part.strip() for part in line.split(","))
            for line in text.splitlines() if line.strip()]
    if not rows or any(len(row) != 4 for row in rows):
        return None
    if visible is not None:
        first = visible.split(",", 1)[0].strip()
        if re.fullmatch(r"[0-9]+", first):
            rows = [row for row in rows if row[0] == first]
        elif first.startswith("GPU-") and len(first) > 4:
            rows = [row for row in rows if row[1].startswith(first)]
        else:
            return None
    if len(rows) != 1:
        return None
    _, _, cap, free = rows[0]
    arch = _capability(cap)
    if arch is None or not free.isdecimal() or int(free) <= 0:
        return None
    return arch, int(free) << 20


def _host_sample():
    """Ask the management tool only. Do not initialize a CUDA context."""
    from gpuwm import gpu_smi
    from gpuwm.local_gpu import no_local_gpu

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if no_local_gpu() or gpu_smi.is_amd() or (visible is not None and visible.strip() in ("", "-1")):
        return None
    env = {key: os.environ[key] for key in ("PATH", "LD_LIBRARY_PATH", "SYSTEMROOT")
           if key in os.environ}
    try:
        sample = subprocess.run(
            [*gpu_smi.command(), "--query-gpu=index,uuid,compute_cap,memory.free",
             "--format=csv,noheader,nounits"],
            env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, check=True, timeout=1.5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None
    return _select_card(sample.stdout, visible)


def _field(obj, key):
    return obj.get(key) if isinstance(obj, Mapping) else getattr(obj, key, None)


def forecast_hint(exp, source, *, machine=None):
    """Return (decimal architecture string, (nz, ny, nx)) or None.

    Accept a Machine, a device probe, a go memory gate, or a run-plan
    estimate. A provided snapshot must describe the active card. Automatic
    planning always receives a concrete machine. Hint failures leave the
    ordinary first request in charge.
    """
    try:
        from gpuwm.core import streaming

        if (len(exp.domains) != 1 or _field(_field(exp, "devices"), "enabled")
                or _field(exp.root.run, "dfi_opt")):
            return None
        cfg = exp.root.run
        options = streaming.options_for_domain(exp.root, exp.tiles)
        if not options.enabled:
            return None
        gate = machine if isinstance(machine, Mapping) else {}
        estimate = gate.get("vram", gate)
        probe = gate.get("device_probe") or estimate
        profile = _field(probe, "profile") or _field(probe, "device_profile")
        if profile is None:
            profile = _field(machine, "device_profile")
        if _field(profile, "backend") == "hip":
            return None
        platform = _field(profile, "compile_platform")
        arch = _capability(platform[0] if platform else _field(probe, "arch"))
        free = _field(probe, "free_bytes") or _field(probe, "device_free_bytes")
        if arch is None:
            sample = _host_sample()
            if sample is None:
                return None
            arch, free = sample

        # A reviewed envelope already carries the exact compute window,
        # including the balanced edge widths. Never add the halo twice.
        window = _field(estimate, "streamed") or _field(gate.get("phases"), "streamed")
        if options.tile_nx is not None:
            decision = streaming.decide(cfg, options)
        elif window is not None:
            ny, nx = _field(window, "window_ny"), _field(window, "window_nx")
            if not all(type(n) is int and n > 0 for n in (ny, nx)):
                return None
            return arch, (int(cfg.nz), ny, nx)
        else:
            from gpuwm.core import preflight
            if isinstance(profile, Mapping):
                profile = preflight.profile_from_device_probe({"profile": dict(profile)})
            if machine is None or isinstance(machine, Mapping):
                if type(free) is not int or free <= 0:
                    return None
                machine = streaming.planner_machine(
                    vram_bytes=free, name="compile preview", device_profile=profile)
            if machine is None:
                return None
            if machine.device_profile is None:
                # In particular keep Noah-MP sizing off the live device.
                machine = replace(machine, device_profile=preflight.card_local_memory_profile(
                    machine.vram_bytes / 2**30))
            decision = streaming.cold_single_domain_decision(
                exp, machine=machine, cfg=cfg, options=options, source=source)
        if not decision.stream:
            return None
        first = streaming.tile_specs(cfg, decision)[0]
        return arch, (int(cfg.nz), int(first.cny), int(first.cnx))
    except Exception:
        # The real planner and compiler surface their own errors later.
        return None
