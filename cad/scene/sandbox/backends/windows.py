"""
Windows OS-level sandbox backend using Win32 Job Objects & UI Restrictions.

Enforces kernel-level containment on the scene worker process:
- Hard process-count cap (blocks spawning cmd.exe / powershell.exe / child processes)
- Hard per-process memory cap (blocks RAM bombs / runaway SDF grids)
- Kill-on-job-close (zero orphaned workers if host exits or crashes)
- UI restrictions (blocks clipboard read/write, desktop access, window handle snooping)
- Combined with stripped environment, Python ``-I``, and defense-in-depth audit hooks.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

from .base import SandboxBackend, SandboxPolicy, SandboxedProcess, build_minimal_env


# Win32 Job Object constants
JobObjectBasicUIRestrictions = 4
JobObjectExtendedLimitInformation = 9

JOB_OBJECT_LIMIT_PROCESS_TIME = 0x00000002
JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

JOB_OBJECT_UILIMIT_HANDLES = 0x00000001
JOB_OBJECT_UILIMIT_READCLIPBOARD = 0x00000002
JOB_OBJECT_UILIMIT_WRITECLIPBOARD = 0x00000004
JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS = 0x00000008
JOB_OBJECT_UILIMIT_DISPLAYSETTINGS = 0x00000010
JOB_OBJECT_UILIMIT_GLOBALATOMS = 0x00000020
JOB_OBJECT_UILIMIT_DESKTOP = 0x00000040
JOB_OBJECT_UILIMIT_EXITWINDOWS = 0x00000080

JOB_OBJECT_UILIMIT_ALL = (
    JOB_OBJECT_UILIMIT_HANDLES
    | JOB_OBJECT_UILIMIT_READCLIPBOARD
    | JOB_OBJECT_UILIMIT_WRITECLIPBOARD
    | JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS
    | JOB_OBJECT_UILIMIT_DISPLAYSETTINGS
    | JOB_OBJECT_UILIMIT_GLOBALATOMS
    | JOB_OBJECT_UILIMIT_DESKTOP
    | JOB_OBJECT_UILIMIT_EXITWINDOWS
)

PROCESS_ALL_ACCESS = 0x1F0FFF
CREATE_NO_WINDOW = 0x08000000


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wt.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wt.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wt.DWORD),
        ("SchedulingClass", wt.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _JOBOBJECT_BASIC_UI_RESTRICTIONS(ctypes.Structure):
    _fields_ = [("UIRestrictionsClass", wt.DWORD)]


def _is_venv_trampoline() -> bool:
    """Return True if ``sys.executable`` is a Windows venv launcher trampoline."""
    base_exe = getattr(sys, "_base_executable", None)
    if not base_exe:
        return False
    try:
        return os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(os.path.abspath(base_exe))
    except Exception:
        return False


def _create_restricted_job(policy: SandboxPolicy) -> Optional[int]:
    """Create and configure a Win32 Job Object enforcing process, memory, and UI limits."""
    kernel32 = ctypes.windll.kernel32
    kernel32.CreateJobObjectW.restype = wt.HANDLE
    kernel32.CreateJobObjectW.argtypes = [wt.LPVOID, wt.LPCWSTR]
    kernel32.SetInformationJobObject.restype = wt.BOOL
    kernel32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, wt.LPVOID, wt.DWORD]

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None

    ext = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE

    if not policy.allow_subprocesses:
        # Windows venv launcher spawns the real python.exe as 1 child (2 total in job)
        extra = 1 if _is_venv_trampoline() else 0
        flags |= JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        ext.BasicLimitInformation.ActiveProcessLimit = max(1, int(policy.max_processes)) + extra

    if policy.max_memory_mb and policy.max_memory_mb > 0:
        flags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY
        ext.ProcessMemoryLimit = int(policy.max_memory_mb) * 1024 * 1024

    if policy.max_cpu_s is not None and policy.max_cpu_s > 0:
        flags |= JOB_OBJECT_LIMIT_PROCESS_TIME
        # Windows PerProcessUserTimeLimit uses 100-nanosecond ticks
        ext.BasicLimitInformation.PerProcessUserTimeLimit = int(float(policy.max_cpu_s) * 10_000_000)

    ext.BasicLimitInformation.LimitFlags = flags
    ok = kernel32.SetInformationJobObject(
        job,
        JobObjectExtendedLimitInformation,
        ctypes.byref(ext),
        ctypes.sizeof(ext),
    )
    if not ok:
        kernel32.CloseHandle(job)
        return None

    ui_rest = _JOBOBJECT_BASIC_UI_RESTRICTIONS()
    ui_rest.UIRestrictionsClass = JOB_OBJECT_UILIMIT_ALL
    kernel32.SetInformationJobObject(
        job,
        JobObjectBasicUIRestrictions,
        ctypes.byref(ui_rest),
        ctypes.sizeof(ui_rest),
    )
    return int(job)


class WindowsSandboxBackend(SandboxBackend):
    """Windows OS sandbox backend using Win32 Job Objects + UI restrictions."""

    name: str = "windows_job_object"

    @classmethod
    def is_available(cls) -> bool:
        return sys.platform == "win32"

    def spawn(
        self,
        cmd: Sequence[str],
        policy: SandboxPolicy,
        cwd: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> SandboxedProcess:
        worker_env = build_minimal_env(env, strict=policy.strict, scratch_dir=policy.scratch_dir)
        job_handle = _create_restricted_job(policy)

        popen = subprocess.Popen(
            list(cmd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd) if cwd else None,
            env=worker_env,
            creationflags=CREATE_NO_WINDOW,
        )

        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.restype = wt.HANDLE
        kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
        kernel32.AssignProcessToJobObject.restype = wt.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
        kernel32.CloseHandle.restype = wt.BOOL
        kernel32.CloseHandle.argtypes = [wt.HANDLE]

        if job_handle is not None:
            proc_handle = kernel32.OpenProcess(PROCESS_ALL_ACCESS, False, int(popen.pid))
            if proc_handle:
                try:
                    kernel32.AssignProcessToJobObject(wt.HANDLE(job_handle), proc_handle)
                finally:
                    kernel32.CloseHandle(proc_handle)

        def _cleanup() -> None:
            if job_handle is not None:
                try:
                    kernel32.CloseHandle(wt.HANDLE(job_handle))
                except Exception:
                    pass

        return SandboxedProcess(popen, backend_name=self.name, cleanup_fn=_cleanup)


__all__ = ["WindowsSandboxBackend"]
