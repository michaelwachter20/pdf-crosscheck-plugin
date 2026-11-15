"""A memory cap on an engine's process, through a Windows job object (ctypes, nothing to install).

A process that tries to use more than its cap gets an out-of-memory error, and the whole job (the engine and any
program it started, like Tesseract) is ended when the job's handle closes. That is how one heavy engine can't take a
7 GB computer down, or Project Analyzer with it.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes

_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_LIMIT_PROCESS_MEMORY = 0x100
_LIMIT_JOB_MEMORY = 0x200
_LIMIT_KILL_ON_JOB_CLOSE = 0x2000


class _IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("ReadOperationCount", "WriteOperationCount",
                                                         "OtherOperationCount", "ReadTransferCount",
                                                         "WriteTransferCount", "OtherTransferCount")]


class _BasicLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD)]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _BasicLimits), ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


class MemoryCap:
    """`with MemoryCap(gb) as cap: cap.add(popen)`: the processes added share `gb` of memory between them, and are
    ended when the block is left. `peak_gb()` says how much they used at most (for the engines list)."""

    def __init__(self, gb: float):
        self.gb = gb
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self.handle = self.kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObject failed")
        info = _ExtendedLimits()
        info.BasicLimitInformation.LimitFlags = _LIMIT_JOB_MEMORY | _LIMIT_KILL_ON_JOB_CLOSE
        info.JobMemoryLimit = int(gb * 2**30)
        if not self.kernel.SetInformationJobObject(wintypes.HANDLE(self.handle), _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                                                   ctypes.byref(info), ctypes.sizeof(info)):
            raise OSError(ctypes.get_last_error(), "SetInformationJobObject failed")

    def add(self, process) -> None:
        """Put a subprocess.Popen in the job (its children follow it in)."""
        if not self.kernel.AssignProcessToJobObject(wintypes.HANDLE(self.handle), wintypes.HANDLE(int(process._handle))):
            raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject failed")

    def peak_gb(self) -> float:
        info = _ExtendedLimits()
        self.kernel.QueryInformationJobObject(wintypes.HANDLE(self.handle), _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                                              ctypes.byref(info), ctypes.sizeof(info), None)
        return round(info.PeakJobMemoryUsed / 2**30, 2)

    def __enter__(self) -> "MemoryCap":
        return self

    def __exit__(self, *exc) -> None:
        if self.handle:
            self.kernel.CloseHandle(wintypes.HANDLE(self.handle))
            self.handle = None
