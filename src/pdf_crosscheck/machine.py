"""This computer: memory (total and free now), cores, and its video cards (any maker: NVIDIA, AMD, Intel) with their
own memory. Read through the Windows API (ctypes) and the registry, so nothing needs installing."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def memory_gb() -> tuple[float, float]:
    """(total, free now) physical memory in GB."""
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(_MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return 0.0, 0.0
    return round(status.ullTotalPhys / 2**30, 1), round(status.ullAvailPhys / 2**30, 1)


@dataclass
class Machine:
    total_gb: float
    free_gb: float
    cores: int
    gpu: str                               # its video cards and their memory ("" when none was found)

    def describe(self) -> str:
        return (f"{self.total_gb} GB of memory ({self.free_gb} GB free now), {self.cores} logical cores, "
                + graphics(self.gpu))


def graphics(gpu: str) -> str:
    """The video cards, as the engines page says them.

    >>> graphics("AMD Radeon RX 5700 XT, 8.0 GB of video memory"), graphics("")
    ('video card: AMD Radeon RX 5700 XT, 8.0 GB of video memory', 'no video card found')
    """
    return f"video card: {gpu}" if gpu else "no video card found"


# Windows' class of display adapters: one numbered key per card, with the driver's name for it and its memory.
_DISPLAY = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"


def _memory_bytes(value) -> int:
    """A card's memory as the registry holds it: a number, or (some drivers) its bytes, little-endian.

    >>> _memory_bytes(8573157376), _memory_bytes((2**31).to_bytes(4, "little")), _memory_bytes(None)
    (8573157376, 2147483648, 0)
    """
    if isinstance(value, bytes):
        return int.from_bytes(value[:8], "little")
    return int(value or 0)


def video_cards() -> list[tuple[str, float]]:
    """Every video card, whatever its maker, with its own memory in GB: [(name, GB)]. From the registry, where the
    driver writes both: the 64-bit size when there is one (the 32-bit one stops at 4 GB). Windows' own stand-ins
    (the basic display adapter, remote display) aren't cards. Empty when nothing can be read."""
    import winreg

    cards = []
    try:
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY)
    except OSError:
        return []
    with root:
        for i in range(winreg.QueryInfoKey(root)[0]):
            try:
                name = winreg.EnumKey(root, i)
                with winreg.OpenKey(root, name) as key:
                    title = str(winreg.QueryValueEx(key, "DriverDesc")[0]).strip()
                    size = 0
                    for value in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                        try:
                            size = _memory_bytes(winreg.QueryValueEx(key, value)[0])
                            break
                        except OSError:
                            continue
            except (OSError, ValueError):
                continue        # not a card ("Properties", "Configuration"), or one the driver says nothing of
            if title and not title.startswith("Microsoft"):
                cards.append((title, round(size / 2**30, 1)))
    return cards


def describe_cards(cards: list[tuple[str, float]]) -> str:
    """The cards in a few words ("" for none).

    >>> describe_cards([("AMD Radeon RX 5700 XT", 8.0), ("Intel UHD Graphics", 0.0)])
    'AMD Radeon RX 5700 XT, 8.0 GB of video memory; Intel UHD Graphics'
    """
    return "; ".join(f"{name}, {gb} GB of video memory" if gb else name for name, gb in cards)


def this_machine() -> Machine:
    total, free = memory_gb()
    return Machine(total, free, os.cpu_count() or 1, describe_cards(video_cards()))
