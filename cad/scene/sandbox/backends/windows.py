"""
Windows OS-level sandbox backend using Win32 Hidden Desktop + Job Objects.

Enforces kernel-level containment on the scene worker process:
- Hidden Win32 Desktop (``CreateDesktopW`` + ``STARTUPINFOW.lpDesktop``) combined
  with ``JOB_OBJECT_UILIMIT_DESKTOP``: physically prevents ANY GUI library or raw
  Win32 API (``MessageBoxW``, ``CreateWindowExW``, ``tkinter``, ``PyQt``, etc.) from
  drawing on the user's visible desktop, stealing focus, or spoofing dialogs.
- ``CREATE_SUSPENDED`` + Job Object assignment before ``ResumeThread`` (zero race window).
- Hard process-count cap (blocks spawning ``cmd.exe`` / ``powershell.exe`` / child processes).
- Hard per-process memory cap and optional CPU time cap.
- Kill-on-job-close (zero orphaned workers if host exits or crashes).
- UI restrictions (blocks clipboard read/write, desktop switching, window handle snooping).
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import msvcrt
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Dict, Optional, Sequence

from cad.core.common.sandbox_config import resolve_cpu_limits
from .base import SandboxBackend, SandboxPolicy, SandboxedProcess, build_minimal_env


# Win32 Job Object constants
JobObjectBasicUIRestrictions = 4
JobObjectExtendedLimitInformation = 9
JobObjectCpuRateControlInformation = 15

JOB_OBJECT_LIMIT_PROCESS_TIME = 0x00000002
JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
JOB_OBJECT_LIMIT_PRIORITY_CLASS = 0x00000020
JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

JOB_OBJECT_CPU_RATE_CONTROL_ENABLE = 0x00000001
JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP = 0x00000004
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000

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
CREATE_SUSPENDED = 0x00000004
CREATE_UNICODE_ENVIRONMENT = 0x00000400
CREATE_NO_WINDOW = 0x08000000
STARTF_USESTDHANDLES = 0x00000100
HANDLE_FLAG_INHERIT = 0x00000001
DESKTOP_ALL_ACCESS = 0x01FF
STILL_ACTIVE = 259
WAIT_OBJECT_0 = 0x00000000
WAIT_TIMEOUT = 0x00000102
INFINITE = 0xFFFFFFFF


class _SECURITY_ATTRIBUTES(ctypes.Structure):
    _fields_ = [
        ("nLength", wt.DWORD),
        ("lpSecurityDescriptor", wt.LPVOID),
        ("bInheritHandle", wt.BOOL),
    ]


class _STARTUPINFOW(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("lpReserved", wt.LPWSTR),
        ("lpDesktop", wt.LPWSTR),
        ("lpTitle", wt.LPWSTR),
        ("dwX", wt.DWORD),
        ("dwY", wt.DWORD),
        ("dwXSize", wt.DWORD),
        ("dwYSize", wt.DWORD),
        ("dwXCountChars", wt.DWORD),
        ("dwYCountChars", wt.DWORD),
        ("dwFillAttribute", wt.DWORD),
        ("dwFlags", wt.DWORD),
        ("wShowWindow", wt.WORD),
        ("cbReserved2", wt.WORD),
        ("lpReserved2", ctypes.POINTER(ctypes.c_byte)),
        ("hStdInput", wt.HANDLE),
        ("hStdOutput", wt.HANDLE),
        ("hStdError", wt.HANDLE),
    ]


class _PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("hProcess", wt.HANDLE),
        ("hThread", wt.HANDLE),
        ("dwProcessId", wt.DWORD),
        ("dwThreadId", wt.DWORD),
    ]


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


class _JOBOBJECT_CPU_RATE_CONTROL_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("ControlFlags", wt.DWORD),
        ("CpuRate", wt.DWORD),
    ]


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
    """Create and configure a Win32 Job Object enforcing process, memory, CPU, and UI limits."""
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

    _, eff_cpu_pct = resolve_cpu_limits(policy.max_cpu_percent, policy.max_cpu_count)
    if 0.0 < eff_cpu_pct < 100.0:
        flags |= JOB_OBJECT_LIMIT_PRIORITY_CLASS
        ext.BasicLimitInformation.PriorityClass = BELOW_NORMAL_PRIORITY_CLASS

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

    if 0.0 < eff_cpu_pct < 100.0:
        cpu_rate = _JOBOBJECT_CPU_RATE_CONTROL_INFORMATION()
        cpu_rate.ControlFlags = JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP
        # Windows CpuRate is 1..10000 (in units of 0.01%)
        cpu_rate.CpuRate = max(1, min(10000, int(round(eff_cpu_pct * 100.0))))
        kernel32.SetInformationJobObject(
            job,
            JobObjectCpuRateControlInformation,
            ctypes.byref(cpu_rate),
            ctypes.sizeof(cpu_rate),
        )

    ui_rest = _JOBOBJECT_BASIC_UI_RESTRICTIONS()
    ui_rest.UIRestrictionsClass = JOB_OBJECT_UILIMIT_ALL
    kernel32.SetInformationJobObject(
        job,
        JobObjectBasicUIRestrictions,
        ctypes.byref(ui_rest),
        ctypes.sizeof(ui_rest),
    )
    return int(job)


def _create_hidden_desktop(name: str) -> Optional[int]:
    """Create a hidden Win32 Desktop that cannot display windows on the user's screen."""
    user32 = ctypes.windll.user32
    user32.CreateDesktopW.restype = wt.HANDLE
    user32.CreateDesktopW.argtypes = [wt.LPCWSTR, wt.LPCWSTR, wt.LPVOID, wt.DWORD, wt.DWORD, wt.LPVOID]
    h_desk = user32.CreateDesktopW(name, None, None, 0, DESKTOP_ALL_ACCESS, None)
    return int(h_desk) if h_desk else None


def _encode_env_block(env: Dict[str, str]) -> ctypes.Array:
    """Build a NUL-terminated UTF-16LE environment block for ``CreateProcessW``."""
    entries = [f"{k}={v}" for k, v in sorted(env.items(), key=lambda kv: kv[0].upper())]
    block = "\0".join(entries) + "\0\0"
    return ctypes.create_unicode_buffer(block)


class _Win32ProcessAdapter:
    """Minimal ``subprocess.Popen``-compatible wrapper around a Win32 ``CreateProcessW`` handle."""

    def __init__(self, h_process: int, pid: int, stdin, stdout, stderr, job_handle: Optional[int] = None) -> None:
        self._h_process = int(h_process)
        self._job_handle = job_handle
        self.pid = int(pid)
        self.stdin = stdin
        self.stdout = stdout
        self.stderr = stderr
        self.returncode: Optional[int] = None

    def poll(self) -> Optional[int]:
        if self.returncode is not None:
            return self.returncode
        kernel32 = ctypes.windll.kernel32
        code = wt.DWORD()
        if kernel32.GetExitCodeProcess(wt.HANDLE(self._h_process), ctypes.byref(code)):
            if int(code.value) != STILL_ACTIVE:
                self.returncode = int(code.value)
        return self.returncode

    def wait(self, timeout: Optional[float] = None) -> int:
        if self.returncode is not None:
            return self.returncode
        kernel32 = ctypes.windll.kernel32
        ms = INFINITE if timeout is None else max(0, int(float(timeout) * 1000))
        res = kernel32.WaitForSingleObject(wt.HANDLE(self._h_process), wt.DWORD(ms))
        if res == WAIT_TIMEOUT:
            raise subprocess.TimeoutExpired(cmd="sandbox_worker", timeout=timeout or 0.0)
        code = wt.DWORD()
        kernel32.GetExitCodeProcess(wt.HANDLE(self._h_process), ctypes.byref(code))
        self.returncode = int(code.value)
        return self.returncode

    def terminate(self) -> None:
        kernel32 = ctypes.windll.kernel32
        if self._job_handle is not None:
            try:
                kernel32.TerminateJobObject(wt.HANDLE(self._job_handle), wt.UINT(1))
            except Exception:
                pass
        if self.poll() is None:
            kernel32.TerminateProcess(wt.HANDLE(self._h_process), 1)

    def kill(self) -> None:
        self.terminate()

    def close_handle(self) -> None:
        if self._h_process:
            try:
                ctypes.windll.kernel32.CloseHandle(wt.HANDLE(self._h_process))
            except Exception:
                pass
            self._h_process = 0


def _spawn_on_hidden_desktop(
    cmd: Sequence[str],
    worker_env: Dict[str, str],
    cwd: Optional[Path],
    desktop_name: str,
    job_handle: Optional[int],
) -> _Win32ProcessAdapter:
    """Launch ``cmd`` suspended on ``desktop_name``, assign to ``job_handle``, then resume."""
    kernel32 = ctypes.windll.kernel32
    kernel32.CreatePipe.restype = wt.BOOL
    kernel32.CreatePipe.argtypes = [ctypes.POINTER(wt.HANDLE), ctypes.POINTER(wt.HANDLE), ctypes.POINTER(_SECURITY_ATTRIBUTES), wt.DWORD]
    kernel32.SetHandleInformation.restype = wt.BOOL
    kernel32.SetHandleInformation.argtypes = [wt.HANDLE, wt.DWORD, wt.DWORD]
    kernel32.CreateProcessW.restype = wt.BOOL
    kernel32.CreateProcessW.argtypes = [
        wt.LPCWSTR, wt.LPWSTR, wt.LPVOID, wt.LPVOID, wt.BOOL, wt.DWORD,
        wt.LPVOID, wt.LPCWSTR, ctypes.POINTER(_STARTUPINFOW), ctypes.POINTER(_PROCESS_INFORMATION),
    ]
    kernel32.AssignProcessToJobObject.restype = wt.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    kernel32.ResumeThread.restype = wt.DWORD
    kernel32.ResumeThread.argtypes = [wt.HANDLE]
    kernel32.CloseHandle.restype = wt.BOOL
    kernel32.CloseHandle.argtypes = [wt.HANDLE]

    sa = _SECURITY_ATTRIBUTES()
    sa.nLength = ctypes.sizeof(sa)
    sa.lpSecurityDescriptor = None
    sa.bInheritHandle = True

    def _make_pipe(child_reads: bool):
        h_read = wt.HANDLE()
        h_write = wt.HANDLE()
        if not kernel32.CreatePipe(ctypes.byref(h_read), ctypes.byref(h_write), ctypes.byref(sa), 0):
            raise ctypes.WinError()
        # Prevent parent's end from being inherited by child
        parent_end = h_write if child_reads else h_read
        kernel32.SetHandleInformation(parent_end, HANDLE_FLAG_INHERIT, 0)
        return h_read, h_write

    in_r, in_w = _make_pipe(child_reads=True)
    out_r, out_w = _make_pipe(child_reads=False)
    err_r, err_w = _make_pipe(child_reads=False)

    si = _STARTUPINFOW()
    si.cb = ctypes.sizeof(si)
    si.lpDesktop = desktop_name
    si.dwFlags = STARTF_USESTDHANDLES
    si.hStdInput = in_r
    si.hStdOutput = out_w
    si.hStdError = err_w

    pi = _PROCESS_INFORMATION()
    cmdline = ctypes.create_unicode_buffer(subprocess.list2cmdline(list(cmd)))
    env_block = _encode_env_block(worker_env)
    cwd_str = str(cwd) if cwd else None

    flags = CREATE_NO_WINDOW | CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT
    ok = kernel32.CreateProcessW(
        None,
        cmdline,
        None,
        None,
        True,
        flags,
        ctypes.byref(env_block),
        cwd_str,
        ctypes.byref(si),
        ctypes.byref(pi),
    )

    # Close child ends in parent regardless of success
    for h in (in_r, out_w, err_w):
        kernel32.CloseHandle(h)

    if not ok:
        err = ctypes.WinError()
        for h in (in_w, out_r, err_r):
            kernel32.CloseHandle(h)
        raise err

    if job_handle is not None:
        kernel32.AssignProcessToJobObject(wt.HANDLE(job_handle), pi.hProcess)

    kernel32.ResumeThread(pi.hThread)
    kernel32.CloseHandle(pi.hThread)

    stdin_f = os.fdopen(msvcrt.open_osfhandle(int(in_w.value), 0), "wb")
    stdout_f = os.fdopen(msvcrt.open_osfhandle(int(out_r.value), os.O_RDONLY), "rb")
    stderr_f = os.fdopen(msvcrt.open_osfhandle(int(err_r.value), os.O_RDONLY), "rb")

    return _Win32ProcessAdapter(
        int(pi.hProcess),
        int(pi.dwProcessId),
        stdin_f,
        stdout_f,
        stderr_f,
        job_handle=job_handle,
    )


class WindowsSandboxBackend(SandboxBackend):
    """Windows OS sandbox backend using Hidden Win32 Desktop + Job Objects + UI restrictions."""

    name: str = "windows_desktop_job"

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
        worker_env = build_minimal_env(
            env,
            strict=bool(policy.strict),
            scratch_dir=policy.scratch_dir,
            max_cpu_percent=policy.max_cpu_percent,
            max_cpu_count=policy.max_cpu_count,
        )
        job_handle = _create_restricted_job(policy)
        desktop_name = f"cad_sbx_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        desktop_handle = _create_hidden_desktop(desktop_name)

        kernel32 = ctypes.windll.kernel32
        user32 = ctypes.windll.user32
        user32.CloseDesktop.restype = wt.BOOL
        user32.CloseDesktop.argtypes = [wt.HANDLE]

        proc_adapter: Optional[_Win32ProcessAdapter] = None
        if desktop_handle is not None:
            try:
                proc_adapter = _spawn_on_hidden_desktop(
                    cmd=cmd,
                    worker_env=worker_env,
                    cwd=cwd,
                    desktop_name=desktop_name,
                    job_handle=job_handle,
                )
            except Exception:
                user32.CloseDesktop(wt.HANDLE(desktop_handle))
                desktop_handle = None
                proc_adapter = None

        if proc_adapter is not None:
            def _cleanup() -> None:
                proc_adapter.close_handle()
                if job_handle is not None:
                    try:
                        kernel32.CloseHandle(wt.HANDLE(job_handle))
                    except Exception:
                        pass
                if desktop_handle is not None:
                    try:
                        user32.CloseDesktop(wt.HANDLE(desktop_handle))
                    except Exception:
                        pass

            return SandboxedProcess(proc_adapter, backend_name=self.name, cleanup_fn=_cleanup)  # type: ignore[arg-type]

        # Fallback if hidden desktop creation is unavailable (e.g. non-interactive Windows service)
        popen = subprocess.Popen(
            list(cmd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd) if cwd else None,
            env=worker_env,
            creationflags=CREATE_NO_WINDOW,
        )
        if job_handle is not None:
            kernel32.OpenProcess.restype = wt.HANDLE
            kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
            kernel32.AssignProcessToJobObject.restype = wt.BOOL
            kernel32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
            proc_handle = kernel32.OpenProcess(PROCESS_ALL_ACCESS, False, int(popen.pid))
            if proc_handle:
                try:
                    kernel32.AssignProcessToJobObject(wt.HANDLE(job_handle), proc_handle)
                finally:
                    kernel32.CloseHandle(proc_handle)

        def _cleanup_fallback() -> None:
            if job_handle is not None:
                try:
                    kernel32.CloseHandle(wt.HANDLE(job_handle))
                except Exception:
                    pass

        return SandboxedProcess(popen, backend_name="windows_job_object", cleanup_fn=_cleanup_fallback)


__all__ = ["WindowsSandboxBackend"]
