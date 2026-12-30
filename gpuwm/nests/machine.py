# SPDX-License-Identifier: Apache-2.0
"""The cards, processor halves and free memory of this machine, read without starting CUDA."""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from gpuwm.nests.schedule import Card, Memory, processor_shares

#: What stays free on the disk of the temporary files, for the nests' own output and everybody else (at most 5 % of it).
SCRATCH_RESERVE = 20 * 1024 ** 3

_SYSFS = Path("/sys")


def _smi_rows(fields: str) -> list[list[str]]:
    from gpuwm.supervisor import _run_nvidia_smi

    text = _run_nvidia_smi([f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
    return [[part.strip() for part in line.split(",")] for line in text.splitlines() if line.strip()]


def physical_cores(cpus, sysfs: Path = _SYSFS) -> list[tuple[int, ...]]:
    """``cpus`` as physical cores, each with its threads; a thread whose core cannot be read stands alone."""
    from tilestream.node_probe import _parse_cpulist

    allowed, cores, seen = set(cpus), [], set()
    for cpu in sorted(allowed):
        if cpu in seen:
            continue
        try:
            mates = _parse_cpulist((sysfs / f"devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text())
        except (OSError, ValueError):
            mates = [cpu]
        core = tuple(sorted(allowed.intersection(mates) | {cpu}))
        seen.update(core)
        cores.append(core)
    return cores


def card_half(bus_id: str, sysfs: Path = _SYSFS) -> tuple[int, list[int]] | None:
    """The NUMA node of a card and its threads; ``None`` where the machine does not say (one node, WSL, Windows)."""
    from tilestream.node_probe import _parse_cpulist

    domain, _, rest = bus_id.lower().partition(":")
    folder = sysfs / "bus/pci/devices" / f"{domain[-4:]}:{rest}"
    try:
        node = int((folder / "numa_node").read_text())
        cpus = _parse_cpulist((folder / "local_cpulist").read_text())
    except (OSError, ValueError):
        return None
    return (node, cpus) if node >= 0 and cpus else None


def cards(spec: str = "all") -> list[Card]:
    """The cards ``--cards`` names, as the ensemble door reads it: all, visible numbers (0,1) or UUIDs.

    On a machine with several halves each card gets whole cores of its own half. With one half and one card nothing is
    bound: a one-card machine runs a nest as ``gpuwm downscale`` typed by hand does.
    """
    from gpuwm.ensemble.mass_launcher import select_cards
    from gpuwm.supervisor import query_gpus

    chosen = select_cards(spec, query_gpus(), visibility=os.environ.get("CUDA_VISIBLE_DEVICES"))
    allowed = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else set()
    bus = {row[0]: row[1] for row in _smi_rows("uuid,pci.bus_id")} if allowed and len(chosen) > 1 else {}
    rows, cores = [], {}
    for number, gpu in enumerate(chosen):
        found = card_half(bus[gpu.uuid]) if gpu.uuid in bus else None
        node, cpus = found if found is not None else (0, sorted(allowed))
        rows.append((gpu.uuid, str(gpu.index if gpu.index is not None else number), node))
        if len(chosen) > 1 and node not in cores:
            cores[node] = physical_cores(allowed.intersection(cpus))
    return processor_shares(rows, cores)


def total_card_bytes(chosen) -> int | None:
    """The smallest of the chosen cards: what a nest is planned for."""
    totals = {row[0]: float(row[1]) for row in _smi_rows("uuid,memory.total")}
    held = [totals[card.key] for card in chosen if card.key in totals]
    return int(min(held) * 1024 ** 2) if held else None


def read_memory(chosen, own_pids) -> Memory:
    """Free memory now, and the cards on which some other program computes."""
    from gpuwm.supervisor import SupervisorError, _run_nvidia_smi

    keys = {card.key for card in chosen}
    try:
        free = {row[0]: int(float(row[1]) * 1024 ** 2) for row in _smi_rows("uuid,memory.free") if row[0] in keys}
        shared = set()
        for line in _run_nvidia_smi(["--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"]).splitlines():
            uuid, _, pid = (part.strip() for part in line.partition(","))
            if uuid in keys and pid.isdigit() and int(pid) not in own_pids:
                shared.add(uuid)
    except (SupervisorError, ValueError, OSError, IndexError):
        free, shared = {}, set()
    return Memory(free, host_free(), frozenset(shared), scratch_free())


def scratch_free() -> int | None:
    """Bytes the nests may take where the engine unpacks the parent's files (TMPDIR, else the system's folder)."""
    try:
        disk = shutil.disk_usage(tempfile.gettempdir())
    except OSError:
        return None
    return max(0, disk.free - min(SCRATCH_RESERVE, disk.total // 20))


def scratch_in_memory() -> bool:
    """Whether that folder is a memory disk, whose files take the computer's memory (Linux)."""
    folder, best = os.path.realpath(tempfile.gettempdir()), ("", "")
    try:
        for line in Path("/proc/mounts").read_text().splitlines():
            where, kind = line.split()[1:3]
            if (folder + "/").startswith(where.rstrip("/") + "/") and len(where) >= len(best[0]):
                best = (where, kind)
    except (OSError, ValueError, IndexError):
        return False
    return best[1] in ("tmpfs", "ramfs")


def host_free() -> int | None:
    from gpuwm.core.preflight import host_available_bytes

    return host_available_bytes()


def host_reserve() -> int:
    """What the engine's own host plans leave to the system on a machine of this size."""
    from gpuwm.core.preflight import host_available_bytes
    from tilestream.hoststore import host_memory, host_reserve_bytes

    try:
        return int(host_reserve_bytes(host_memory()["total"]))
    except (OSError, KeyError, RuntimeError, ValueError):
        return int((host_available_bytes() or 0) * 0.1)


def process_tree(pid: int) -> list[int]:
    """``pid`` and every process under it (Linux); only ``pid`` where /proc is not there."""
    children: dict[int, list[int]] = {}
    try:
        for entry in os.listdir("/proc"):
            if entry.isdigit():
                try:
                    parent = int(Path(f"/proc/{entry}/stat").read_text().rsplit(")", 1)[1].split()[1])
                except (OSError, IndexError, ValueError):
                    continue
                children.setdefault(parent, []).append(int(entry))
    except OSError:
        return [pid]
    found, todo = [], [pid]
    while todo:
        one = todo.pop()
        found.append(one)
        todo += children.get(one, [])
    return found


def host_used(pids) -> int:
    """The memory these processes hold, pages they share counted once (Linux; 0 elsewhere)."""
    total = 0
    for pid in pids:
        try:
            for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
                if line.startswith("Pss:"):
                    total += int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            continue
    return total
