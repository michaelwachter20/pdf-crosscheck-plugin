"""This computer: memory (total and free now), cores, and an NVIDIA card if there is one. Read through the Windows API
(ctypes), so nothing needs installing."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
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
    gpu: str

    def describe(self) -> str:
        return (f"{self.total_gb} GB of memory ({self.free_gb} GB free now), {self.cores} logical cores, "
                + (f"graphics: {self.gpu}" if self.gpu else "no NVIDIA graphics card"))


def nvidia() -> str:
    """The NVIDIA card's name and memory ("" when there is none, or no driver tools)."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return ""
    try:
        done = subprocess.run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return done.stdout.strip().splitlines()[0] if done.returncode == 0 and done.stdout.strip() else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def this_machine() -> Machine:
    total, free = memory_gb()
    return Machine(total, free, os.cpu_count() or 1, nvidia())
