# SPDX-License-Identifier: Apache-2.0
"""The NVIDIA cards in this machine, read from the driver's management library.

Nothing here starts CUDA, so the answer can be had before a run forks its workers, and in a process that must not touch
the card.  Every card in the machine is listed, whatever ``CUDA_VISIBLE_DEVICES`` says.
"""
from __future__ import annotations

import ctypes
import functools
import os
from typing import NamedTuple


class Card(NamedTuple):
    name: str
    #: The compute capability as the kernel packs spell it: ``sm_86`` for 8.6.
    architecture: str
    memory_bytes: int
    free_bytes: int = 0


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


def _library():
    if os.name == "nt":
        return ctypes.WinDLL("nvml.dll")
    try:
        return ctypes.CDLL("libnvidia-ml.so.1")
    except OSError:
        return ctypes.CDLL("/usr/lib/wsl/lib/libnvidia-ml.so.1")    # WSL keeps it outside the loader's folders


@functools.lru_cache(maxsize=1)
def installed_cards() -> tuple[Card, ...]:
    """Every readable card; empty where there is no driver, no card, or a driver that does not answer."""
    try:
        nvml = _library()
        if nvml.nvmlInit_v2():
            return ()
    except (OSError, AttributeError):
        return ()
    cards = []
    try:
        count = ctypes.c_uint()
        if nvml.nvmlDeviceGetCount_v2(ctypes.byref(count)):
            return ()
        for index in range(count.value):
            device, name = ctypes.c_void_p(), ctypes.create_string_buffer(96)
            major, minor = ctypes.c_int(), ctypes.c_int()
            if (nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(device))
                    or nvml.nvmlDeviceGetCudaComputeCapability(device, ctypes.byref(major), ctypes.byref(minor))):
                continue
            nvml.nvmlDeviceGetName(device, name, ctypes.c_uint(len(name)))
            memory = _card_memory(nvml, device)
            cards.append(Card(name.value.decode("utf-8", "replace") or "unnamed card",
                              f"sm_{major.value}{minor.value}", int(memory.total), int(memory.free)))
    except AttributeError:
        return ()
    finally:
        nvml.nvmlShutdown()
    return tuple(cards)


class _Rates(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


def in_use(bus_id: str) -> tuple[int, int | None] | None:
    """Bytes every program together holds on the card at this PCI address, and how busy it is in per cent.

    A matter of milliseconds and without a CUDA context.  None where the driver's library does not answer, and for a
    card split into instances (MIG): there these numbers count the neighbours' instances too.
    """
    try:
        nvml = _library()
        if nvml.nvmlInit_v2():
            return None
    except (OSError, AttributeError):
        return None
    try:
        device, memory, rates = ctypes.c_void_p(), _Memory(), _Rates()
        split, pending = ctypes.c_uint(), ctypes.c_uint()
        if (nvml.nvmlDeviceGetHandleByPciBusId_v2(str(bus_id).encode("ascii"), ctypes.byref(device))
                or nvml.nvmlDeviceGetMemoryInfo(device, ctypes.byref(memory))):
            return None
        if not nvml.nvmlDeviceGetMigMode(device, ctypes.byref(split), ctypes.byref(pending)) and split.value:
            return None
        busy = None if nvml.nvmlDeviceGetUtilizationRates(device, ctypes.byref(rates)) else int(rates.gpu)
        return int(memory.used), busy
    except (AttributeError, UnicodeEncodeError):
        return None
    finally:
        nvml.nvmlShutdown()


class _MemoryNow(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint)] + [
        (name, ctypes.c_ulonglong) for name in ("total", "reserved", "free", "used")]


def _card_memory(nvml, device):
    """Some drivers only answer one version. Zero total means unreadable."""
    memory = _Memory()
    read = getattr(nvml, "nvmlDeviceGetMemoryInfo", None)
    if read and not read(device, ctypes.byref(memory)) and memory.total:
        return memory
    newer = _MemoryNow(version=ctypes.sizeof(_MemoryNow) | 2 << 24)
    read = getattr(nvml, "nvmlDeviceGetMemoryInfo_v2", None)
    if read and not read(device, ctypes.byref(newer)) and newer.total:
        return newer
    return _Memory()


class _Pci(ctypes.Structure):
    _fields_ = [("old_bus_id", ctypes.c_char * 16), ("domain", ctypes.c_uint), ("bus", ctypes.c_uint),
                ("device", ctypes.c_uint), ("device_id", ctypes.c_uint), ("subsystem", ctypes.c_uint),
                ("bus_id", ctypes.c_char * 32)]


class Reading(NamedTuple):
    bus_id: str
    uuid: str
    used_mib: int
    total_mib: int
    #: How busy the card is in per cent, or None where the driver does not say.
    busy: int | None


@functools.lru_cache(maxsize=1)
def _held_open():
    """The library, opened once and left open until the process ends, or None where no driver answers.

    Opening it wakes every card of the machine: 0.13 to 1.2 s with eight cards, against 4 ms for the readings.
    """
    try:
        nvml = _library()
        return None if nvml.nvmlInit_v2() else nvml
    except (OSError, AttributeError):
        return None


def readings() -> tuple[Reading, ...] | None:
    """nvidia-smi's own numbers for every card, from the library it reads them in.

    THE COST THIS REMOVES: each move of a following nest asked nvidia-smi four times what the card holds, a program
    start each time, 20 to 130 ms on a quiet machine and up to 2.5 s beside programs that open and close cards.

    nvidia-smi rounds up to whole MiB, and so does this.  None where the library cannot give the same number for every
    card (a driver without the second memory call, a card split into instances, ROCm): then nvidia-smi is asked.
    """
    from gpuwm.gpu_smi import is_amd

    if is_amd():
        return None
    nvml = _held_open()
    if nvml is None:
        return None
    found = []
    try:
        count = ctypes.c_uint()
        if nvml.nvmlDeviceGetCount_v2(ctypes.byref(count)):
            return None
        for index in range(count.value):
            device, memory, pci, rates = ctypes.c_void_p(), _MemoryNow(), _Pci(), _Rates()
            uuid, split, pending = ctypes.create_string_buffer(96), ctypes.c_uint(), ctypes.c_uint()
            memory.version = ctypes.sizeof(_MemoryNow) | 2 << 24
            if (nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(device))
                    or nvml.nvmlDeviceGetMemoryInfo_v2(device, ctypes.byref(memory))
                    or nvml.nvmlDeviceGetPciInfo_v3(device, ctypes.byref(pci))
                    or nvml.nvmlDeviceGetUUID(device, uuid, ctypes.c_uint(len(uuid)))
                    or memory.total % (1 << 20)
                    or not nvml.nvmlDeviceGetMigMode(device, ctypes.byref(split), ctypes.byref(pending)) and split.value):
                return None
            silent = nvml.nvmlDeviceGetUtilizationRates(device, ctypes.byref(rates))
            found.append(Reading(pci.bus_id.decode("ascii"), uuid.value.decode("ascii"), -(-memory.used // (1 << 20)),
                                 memory.total >> 20, None if silent else int(rates.gpu)))
    except (AttributeError, UnicodeDecodeError):
        return None
    return tuple(found) or None


def _short(bus_id) -> str:
    return str(bus_id).strip().lower().lstrip("0")


def reading_of(card: str | None) -> Reading | None:
    """:func:`readings` of the card with this uuid or PCI address; with None of the first card, as nvidia-smi lists them."""
    listed = readings()
    if not listed:
        return None
    if card is None:
        return listed[0]
    named = [one for one in listed if card == one.uuid or _short(card) == _short(one.bus_id)]
    return named[0] if len(named) == 1 else None


def driver_version() -> str | None:
    """The NVIDIA driver's version (``580.95.05``), or None when no driver answers."""
    try:
        nvml = _library()
        if nvml.nvmlInit_v2():
            return None
    except (OSError, AttributeError):
        return None
    try:
        version = ctypes.create_string_buffer(96)
        failed = nvml.nvmlSystemGetDriverVersion(version, ctypes.c_uint(len(version)))
        return None if failed else version.value.decode("utf-8", "replace") or None
    finally:
        nvml.nvmlShutdown()


def installed_architectures() -> tuple[str, ...]:
    """Each card family in this machine once, sorted; empty when no card can be read."""
    return tuple(sorted({card.architecture for card in installed_cards()}))
