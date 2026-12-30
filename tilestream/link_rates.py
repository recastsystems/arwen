"""The copy rates of a card, kept from run to run.

A plan of tiles weighs windows by the rates of the link between the card and this computer.  It reads them at every
start, and another program on the bus or on the processors makes a reading slower, never faster.  So the best reading
of each rate is kept for a card in its slot, and a new one takes its place only where it is clearly faster: the same
command then weighs with the same numbers.  Another card, driver, slot width or row length has readings of its own.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

#: A reading this much faster than the kept one replaces it.
CLEARLY = 1.03


def store() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "gpuwm" / "link-rates.json"


def _slot_width(bus: str) -> str:
    """How many lanes the card's slot gives it now; empty where nobody says."""
    try:
        return Path(f"/sys/bus/pci/devices/{bus.lower()}/current_link_width").read_text().strip()
    except OSError:
        pass
    import subprocess
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=pcie.link.width.current", "--format=csv,noheader", f"--id={bus}"],
                              capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _text(value) -> str:
    return value.rstrip(b"\0").decode(errors="replace") if isinstance(value, bytes) else str(value)


def name_of(device: int, *shape) -> str:
    """The card, its driver, its slot and the length of the rows copied."""
    import cupy as cp
    seen = cp.cuda.runtime.getDeviceProperties(device)
    bus = f"{int(seen.get('pciDomainID', 0)):04x}:{int(seen.get('pciBusID', 0)):02x}:{int(seen.get('pciDeviceID', 0)):02x}.0"
    return " | ".join((_text(seen["name"]), seen["uuid"].hex() if isinstance(seen.get("uuid"), bytes) else bus,
                       f"driver {cp.cuda.runtime.driverGetVersion()}", f"slot {bus} x{_slot_width(bus)}",
                       *(str(int(n)) for n in shape)))


def _kept(path: Path) -> dict:
    try:
        kept = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return kept if isinstance(kept, dict) else {}


def best(name: str, reading: dict, path: Path | None = None) -> dict:
    """``reading`` with every rate at its kept value, or at the new one where that is clearly faster; and keep that."""
    path = store() if path is None else path
    kept = _kept(path)
    old = kept.get(name)
    if not isinstance(old, dict) or not all(isinstance(old.get(key), (int, float)) for key in reading):
        old = dict.fromkeys(reading, 0.)
    new = {key: value if value > CLEARLY * old[key] else old[key] for key, value in reading.items()}
    if new != old:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle, part = tempfile.mkstemp(dir=path.parent, prefix=".link-rates-")
            with os.fdopen(handle, "w") as stream:
                json.dump({**kept, name: new}, stream, indent=1, sort_keys=True)
            os.replace(part, path)
        except OSError:
            pass    # A folder that cannot be written costs the memory between runs, not the run.
    return new
