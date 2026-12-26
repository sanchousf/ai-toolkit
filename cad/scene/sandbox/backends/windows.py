"""
Windows OS-level sandbox backend using Win32 AppContainer + Hidden Desktop + Job Objects.

Enforces kernel-level containment on the scene worker process:
- Zero-capability Win32 AppContainer (``CreateAppContainerProfile`` +
  ``PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES``): kernel-blocks ALL network
  sockets and unauthorized filesystem reads/writes (even from native DLLs / ``ctypes``).
- Hidden Win32 Desktop (``CreateDesktopW`` + ``STARTUPINFOW.lpDesktop``) combined
  with ``JOB_OBJECT_UILIMIT_DESKTOP``: physically prevents ANY GUI library or raw
  Win32 API from drawing on the user's visible desktop, stealing focus, or spoofing dialogs.
- ``CREATE_SUSPENDED`` + Job Object assignment before ``ResumeThread`` (zero race window).
- Hard process-count cap (blocks spawning ``cmd.exe`` / ``powershell.exe`` / child processes).
- Hard per-process memory cap, CPU rate cap, and optional CPU time cap.
- Kill-on-job-close (zero orphaned workers if host exits or crashes).
- Graceful fallback to Hidden Desktop + Job Object when a target path resides on a
  non-NTFS / virtual drive (e.g. Google Drive) that does not support AppContainer ACLs.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import msvcrt
import os
import site
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from cad.core.common.sandbox_config import resolve_cpu_limits
from .base import (
    SandboxBackend,
    SandboxPolicy,
    SandboxedProcess,
    build_minimal_env,
    collect_runtime_site_dirs,
)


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
EXTENDED_STARTUPINFO_PRESENT = 0x00080000
STARTF_USESTDHANDLES = 0x00000100
HANDLE_FLAG_INHERIT = 0x00000001
DESKTOP_ALL_ACCESS = 0x01FF
READ_CONTROL = 0x00020000
WRITE_DAC = 0x00040000
STILL_ACTIVE = 259
WAIT_OBJECT_0 = 0x00000000
WAIT_TIMEOUT = 0x00000102
INFINITE = 0xFFFFFFFF

# Win32 AppContainer & ACL constants
APPCONTAINER_PROFILE_NAME = "ai_toolkit.cad.sandbox.v1"
HRESULT_ALREADY_EXISTS = 0x800700B7
PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES = 0x00020009
SE_FILE_OBJECT = 1
SE_WINDOW_OBJECT = 7
DACL_SECURITY_INFORMATION = 0x00000004
GRANT_ACCESS = 1
TRUSTEE_IS_SID = 0
TRUSTEE_IS_UNKNOWN = 0
NO_INHERITANCE = 0x0
SUB_CONTAINERS_AND_OBJECTS_INHERIT = 0x3
FILE_GENERIC_READ = 0x00120089
FILE_GENERIC_EXECUTE = 0x001200A0
FILE_READ_EXECUTE = FILE_GENERIC_READ | FILE_GENERIC_EXECUTE
FILE_ALL_ACCESS = 0x001F01FF
ACCESS_ALLOWED_ACE_TYPE = 0
AclSizeInformation = 2

_CACHED_APPCONTAINER_SID: Optional[int] = None
_GRANTED_RUNTIME_PATHS: set[Tuple[str, bool, bool]] = set()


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


class _SECURITY_CAPABILITIES(ctypes.Structure):
    _fields_ = [
        ("AppContainerSid", wt.LPVOID),
        ("Capabilities", wt.LPVOID),
        ("CapabilityCount", wt.DWORD),
        ("Reserved", wt.DWORD),
    ]


class _STARTUPINFOEXW(ctypes.Structure):
    _fields_ = [
        ("StartupInfo", _STARTUPINFOW),
        ("lpAttributeList", wt.LPVOID),
    ]


class _TRUSTEE_W(ctypes.Structure):
    _fields_ = [
        ("pMultipleTrustee", wt.LPVOID),
        ("MultipleTrusteeOperation", ctypes.c_int),
        ("TrusteeForm", ctypes.c_int),
        ("TrusteeType", ctypes.c_int),
        ("ptstrName", wt.LPVOID),
    ]


class _EXPLICIT_ACCESS_W(ctypes.Structure):
    _fields_ = [
        ("grfAccessPermissions", wt.DWORD),
        ("grfAccessMode", ctypes.c_int),
        ("grfInheritance", wt.DWORD),
        ("Trustee", _TRUSTEE_W),
    ]


class _ACL_SIZE_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("AceCount", wt.DWORD),
        ("AclBytesInUse", wt.DWORD),
        ("AclBytesFree", wt.DWORD),
    ]


class _ACE_HEADER(ctypes.Structure):
    _fields_ = [
        ("AceType", ctypes.c_ubyte),
        ("AceFlags", ctypes.c_ubyte),
        ("AceSize", ctypes.c_ushort),
    ]


class _ACCESS_ALLOWED_ACE(ctypes.Structure):
    _fields_ = [
        ("Header", _ACE_HEADER),
        ("Mask", wt.DWORD),
        ("SidStart", wt.DWORD),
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


def _get_or_create_appcontainer_sid(profile_name: str = APPCONTAINER_PROFILE_NAME) -> Optional[int]:
    """Return a cached Win32 AppContainer SID pointer (int) for ``profile_name``, or ``None``."""
    global _CACHED_APPCONTAINER_SID
    if profile_name == APPCONTAINER_PROFILE_NAME and _CACHED_APPCONTAINER_SID is not None:
        return _CACHED_APPCONTAINER_SID
    try:
        userenv = ctypes.windll.userenv
        psid = wt.LPVOID()
        hr = userenv.CreateAppContainerProfile(
            profile_name,
            "AI-Toolkit CAD Sandbox",
            "Isolated CAD scene worker",
            None,
            0,
            ctypes.byref(psid),
        )
        if (hr & 0xFFFFFFFF) == HRESULT_ALREADY_EXISTS:
            hr = userenv.DeriveAppContainerSidFromAppContainerName(profile_name, ctypes.byref(psid))
        if hr != 0 or not psid.value:
            return None
        sid_int = int(psid.value)
        if profile_name == APPCONTAINER_PROFILE_NAME:
            _CACHED_APPCONTAINER_SID = sid_int
        return sid_int
    except Exception:
        return None


def _dacl_has_sid_access(
    dacl_ptr: int,
    psid: int,
    required_mask: int,
    required_inherit: int = 0,
) -> bool:
    """Fast in-memory check whether ``dacl_ptr`` already grants ``required_mask`` (and inheritance) to ``psid``."""
    if not dacl_ptr or not psid:
        return False
    try:
        advapi32 = ctypes.windll.advapi32
        info = _ACL_SIZE_INFORMATION()
        if not advapi32.GetAclInformation(
            wt.LPVOID(dacl_ptr), ctypes.byref(info), ctypes.sizeof(info), AclSizeInformation
        ):
            return False
        sid_offset = _ACCESS_ALLOWED_ACE.SidStart.offset
        for idx in range(int(info.AceCount)):
            ace_ptr = wt.LPVOID()
            if not advapi32.GetAce(wt.LPVOID(dacl_ptr), idx, ctypes.byref(ace_ptr)) or not ace_ptr.value:
                continue
            ace = ctypes.cast(ace_ptr, ctypes.POINTER(_ACCESS_ALLOWED_ACE)).contents
            if ace.Header.AceType != ACCESS_ALLOWED_ACE_TYPE:
                continue
            if (int(ace.Mask) & required_mask) != required_mask:
                continue
            if required_inherit and (int(ace.Header.AceFlags) & required_inherit) != required_inherit:
                continue
            ace_sid_ptr = wt.LPVOID(int(ace_ptr.value) + sid_offset)
            if advapi32.EqualSid(ace_sid_ptr, wt.LPVOID(psid)):
                return True
    except Exception:
        pass
    return False


def _grant_object_acl(
    target: Union[Path, str, int],
    obj_type: int,
    psid: int,
    perms: int,
    inherit: int,
    *,
    check_existing: bool = True,
) -> bool:
    """Grant ``perms`` to AppContainer ``psid`` on a file/dir/desktop. Returns True on success."""
    try:
        advapi32 = ctypes.windll.advapi32
        kernel32 = ctypes.windll.kernel32
        old_dacl = wt.LPVOID()
        sd = wt.LPVOID()
        if obj_type == SE_FILE_OBJECT:
            rc = advapi32.GetNamedSecurityInfoW(
                str(target),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION,
                None,
                None,
                ctypes.byref(old_dacl),
                None,
                ctypes.byref(sd),
            )
        else:
            rc = advapi32.GetSecurityInfo(
                wt.HANDLE(int(target)),
                obj_type,
                DACL_SECURITY_INFORMATION,
                None,
                None,
                ctypes.byref(old_dacl),
                None,
                ctypes.byref(sd),
            )
        if rc != 0:
            return False
        try:
            if check_existing and old_dacl.value and _dacl_has_sid_access(
                int(old_dacl.value), psid, perms, required_inherit=inherit
            ):
                return True
            ea = _EXPLICIT_ACCESS_W()
            ea.grfAccessPermissions = perms
            ea.grfAccessMode = GRANT_ACCESS
            ea.grfInheritance = inherit
            ea.Trustee.pMultipleTrustee = None
            ea.Trustee.MultipleTrusteeOperation = 0
            ea.Trustee.TrusteeForm = TRUSTEE_IS_SID
            ea.Trustee.TrusteeType = TRUSTEE_IS_UNKNOWN
            ea.Trustee.ptstrName = wt.LPVOID(psid)
            new_dacl = wt.LPVOID()
            rc2 = advapi32.SetEntriesInAclW(1, ctypes.byref(ea), old_dacl, ctypes.byref(new_dacl))
            if rc2 != 0:
                return False
            try:
                if obj_type == SE_FILE_OBJECT:
                    rc3 = advapi32.SetNamedSecurityInfoW(
                        str(target),
                        SE_FILE_OBJECT,
                        DACL_SECURITY_INFORMATION,
                        None,
                        None,
                        new_dacl,
                        None,
                    )
                else:
                    rc3 = advapi32.SetSecurityInfo(
                        wt.HANDLE(int(target)),
                        obj_type,
                        DACL_SECURITY_INFORMATION,
                        None,
                        None,
                        new_dacl,
                        None,
                    )
                return rc3 == 0
            finally:
                kernel32.LocalFree(new_dacl)
        finally:
            kernel32.LocalFree(sd)
    except Exception:
        return False


def _ensure_path_acl(path: Path, psid: int, *, write: bool = False, inherit: bool = True, cache_runtime: bool = False) -> bool:
    """Ensure ``path`` grants RX (or RW) to AppContainer ``psid``; caches runtime checks in memory."""
    resolved = path.resolve()
    if not resolved.exists():
        return True
    cache_key = (os.path.normcase(str(resolved)), write, inherit)
    if cache_runtime and cache_key in _GRANTED_RUNTIME_PATHS:
        return True
    perms = FILE_ALL_ACCESS if write else FILE_READ_EXECUTE
    inh_flag = SUB_CONTAINERS_AND_OBJECTS_INHERIT if (inherit and resolved.is_dir()) else NO_INHERITANCE
    ok = _grant_object_acl(resolved, SE_FILE_OBJECT, psid, perms, inh_flag, check_existing=True)
    if ok and cache_runtime:
        _GRANTED_RUNTIME_PATHS.add(cache_key)
    return ok


def _prepare_appcontainer(
    cmd: Sequence[str],
    policy: SandboxPolicy,
    cwd: Optional[Path],
) -> Optional[Tuple[List[str], int]]:
    """
    Prepare Win32 AppContainer SID, ACLs, and command line for kernel-enforced FS + network isolation.
    Returns ``(effective_cmd, psid)`` or ``None`` to fall back to Hidden Desktop + Job Object.
    """
    if policy.allow_network or os.environ.get("CAD_SANDBOX_DISABLE_APPCONTAINER") == "1":
        return None
    psid = _get_or_create_appcontainer_sid()
    if psid is None:
        return None

    # 1. Runtime read-only dirs (cached in-process + skipped if ACE already present)
    cad_pkg_dir = Path(__file__).resolve().parent.parent.parent.parent
    if not _ensure_path_acl(cad_pkg_dir, psid, write=False, inherit=True, cache_runtime=True):
        return None
    # Non-inherited RX on parent directory so Python's FileFinder can see the 'cad' package
    # (when installed directly in site-packages/dist-packages, inherited RX is granted below).
    if cad_pkg_dir.parent.name.lower() not in ("site-packages", "dist-packages"):
        if not _ensure_path_acl(cad_pkg_dir.parent, psid, write=False, inherit=False, cache_runtime=True):
            return None

    # Base Python installation (best-effort: Program Files / WindowsApps already grant
    # ALL APPLICATION PACKAGES RX and deny non-admin ACL edits, whereas custom/CI installs
    # like C:\hostedtoolcache\... or %LOCALAPPDATA%\Programs\Python need explicit RX).
    base_prefix_p = Path(sys.base_prefix).resolve()
    base_prefix_norm = os.path.normcase(str(base_prefix_p))
    if base_prefix_p.is_dir():
        _ensure_path_acl(base_prefix_p, psid, write=False, inherit=True, cache_runtime=True)

    # All installed site-packages (venv, user site-packages, and Microsoft Store Python's
    # LocalCache\local-packages\Python3xx\site-packages where cad + scipy/numpy live).
    for sp_p in collect_runtime_site_dirs(cad_pkg_dir):
        sp_norm = os.path.normcase(str(sp_p))
        in_base = sp_norm == base_prefix_norm or sp_norm.startswith(base_prefix_norm + os.sep)
        ok = _ensure_path_acl(sp_p, psid, write=False, inherit=True, cache_runtime=True)
        if not ok and not in_base:
            return None

    # 2. Scoped read-only & read-write policy paths (fails cleanly on non-NTFS / virtual drives)
    for ro_dir in (*policy.read_only_dirs, *policy.cache_ro_dirs):
        if not _ensure_path_acl(Path(ro_dir), psid, write=False, inherit=True):
            return None
    for ro_file in policy.read_only_files:
        ro_f = Path(ro_file)
        if not _ensure_path_acl(ro_f, psid, write=False, inherit=False):
            return None
        # Non-inherited traverse + read-attributes on parent dir so os.path.isdir(parent) works
        # (e.g. trimesh FilePathResolver) without granting directory listing or sibling file reads.
        if ro_f.parent.is_dir():
            if not _grant_object_acl(ro_f.parent, SE_FILE_OBJECT, psid, 0x001000A0, NO_INHERITANCE):
                return None
    for rw_dir in (
        *policy.read_write_dirs,
        *([policy.cache_rw_dir] if policy.cache_rw_dir is not None else []),
        *([policy.scratch_dir] if policy.scratch_dir is not None else []),
    ):
        Path(rw_dir).mkdir(parents=True, exist_ok=True)
        if not _ensure_path_acl(Path(rw_dir), psid, write=True, inherit=True):
            return None
    if cwd is not None and cwd.is_dir():
        if not _ensure_path_acl(cwd, psid, write=False, inherit=False):
            return None

    # 3. Bypass venv launcher trampoline (which reads AppData\Local\Microsoft\WindowsApps)
    eff_cmd = list(cmd)
    if eff_cmd and _is_venv_trampoline():
        base_exe = getattr(sys, "_base_executable", None)
        if base_exe and os.path.normcase(os.path.abspath(eff_cmd[0])) == os.path.normcase(os.path.abspath(sys.executable)):
            eff_cmd[0] = str(base_exe)

    return eff_cmd, psid


def _create_hidden_desktop(name: str) -> Optional[int]:
    """Create a hidden Win32 Desktop (with WRITE_DAC so AppContainer SID can be granted access)."""
    user32 = ctypes.windll.user32
    user32.CreateDesktopW.restype = wt.HANDLE
    user32.CreateDesktopW.argtypes = [wt.LPCWSTR, wt.LPCWSTR, wt.LPVOID, wt.DWORD, wt.DWORD, wt.LPVOID]
    h_desk = user32.CreateDesktopW(name, None, None, 0, DESKTOP_ALL_ACCESS | READ_CONTROL | WRITE_DAC, None)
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
    appcontainer_sid: Optional[int] = None,
) -> _Win32ProcessAdapter:
    """Launch ``cmd`` suspended on ``desktop_name`` (optionally inside AppContainer), assign to ``job_handle``, then resume."""
    kernel32 = ctypes.windll.kernel32
    kernel32.CreatePipe.restype = wt.BOOL
    kernel32.CreatePipe.argtypes = [ctypes.POINTER(wt.HANDLE), ctypes.POINTER(wt.HANDLE), ctypes.POINTER(_SECURITY_ATTRIBUTES), wt.DWORD]
    kernel32.SetHandleInformation.restype = wt.BOOL
    kernel32.SetHandleInformation.argtypes = [wt.HANDLE, wt.DWORD, wt.DWORD]
    kernel32.CreateProcessW.restype = wt.BOOL
    kernel32.CreateProcessW.argtypes = [
        wt.LPCWSTR, wt.LPWSTR, wt.LPVOID, wt.LPVOID, wt.BOOL, wt.DWORD,
        wt.LPVOID, wt.LPCWSTR, wt.LPVOID, ctypes.POINTER(_PROCESS_INFORMATION),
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

    pi = _PROCESS_INFORMATION()
    cmdline = ctypes.create_unicode_buffer(subprocess.list2cmdline(list(cmd)))
    env_block = _encode_env_block(worker_env)
    cwd_str = str(cwd) if cwd else None

    flags = CREATE_NO_WINDOW | CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT
    attr_buf = None
    sec_cap = None
    if appcontainer_sid is not None:
        kernel32.InitializeProcThreadAttributeList.restype = wt.BOOL
        kernel32.InitializeProcThreadAttributeList.argtypes = [
            wt.LPVOID, wt.DWORD, wt.DWORD, ctypes.POINTER(ctypes.c_size_t),
        ]
        kernel32.UpdateProcThreadAttribute.restype = wt.BOOL
        kernel32.UpdateProcThreadAttribute.argtypes = [
            wt.LPVOID, wt.DWORD, ctypes.c_size_t, wt.LPVOID, ctypes.c_size_t, wt.LPVOID, wt.LPVOID,
        ]
        kernel32.DeleteProcThreadAttributeList.restype = None
        kernel32.DeleteProcThreadAttributeList.argtypes = [wt.LPVOID]

        size = ctypes.c_size_t(0)
        kernel32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
        attr_buf = ctypes.create_string_buffer(size.value)
        attr_ptr = ctypes.cast(attr_buf, wt.LPVOID)
        if not kernel32.InitializeProcThreadAttributeList(attr_ptr, 1, 0, ctypes.byref(size)):
            for h in (in_r, in_w, out_r, out_w, err_r, err_w):
                kernel32.CloseHandle(h)
            raise ctypes.WinError()
        sec_cap = _SECURITY_CAPABILITIES(wt.LPVOID(appcontainer_sid), None, 0, 0)
        if not kernel32.UpdateProcThreadAttribute(
            attr_ptr,
            0,
            PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES,
            ctypes.cast(ctypes.byref(sec_cap), wt.LPVOID),
            ctypes.sizeof(sec_cap),
            None,
            None,
        ):
            kernel32.DeleteProcThreadAttributeList(attr_ptr)
            for h in (in_r, in_w, out_r, out_w, err_r, err_w):
                kernel32.CloseHandle(h)
            raise ctypes.WinError()
        siex = _STARTUPINFOEXW()
        siex.StartupInfo.cb = ctypes.sizeof(_STARTUPINFOEXW)
        siex.StartupInfo.lpDesktop = desktop_name
        siex.StartupInfo.dwFlags = STARTF_USESTDHANDLES
        siex.StartupInfo.hStdInput = in_r
        siex.StartupInfo.hStdOutput = out_w
        siex.StartupInfo.hStdError = err_w
        siex.lpAttributeList = attr_ptr
        si_ptr = ctypes.cast(ctypes.byref(siex), wt.LPVOID)
        flags |= EXTENDED_STARTUPINFO_PRESENT
    else:
        si = _STARTUPINFOW()
        si.cb = ctypes.sizeof(si)
        si.lpDesktop = desktop_name
        si.dwFlags = STARTF_USESTDHANDLES
        si.hStdInput = in_r
        si.hStdOutput = out_w
        si.hStdError = err_w
        si_ptr = ctypes.cast(ctypes.byref(si), wt.LPVOID)

    ok = kernel32.CreateProcessW(
        None,
        cmdline,
        None,
        None,
        True,
        flags,
        ctypes.byref(env_block),
        cwd_str,
        si_ptr,
        ctypes.byref(pi),
    )

    if attr_buf is not None:
        kernel32.DeleteProcThreadAttributeList(ctypes.cast(attr_buf, wt.LPVOID))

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
    """Windows OS sandbox backend using AppContainer + Hidden Win32 Desktop + Job Objects."""

    name: str = "windows_appcontainer"

    @classmethod
    def is_available(cls) -> bool:
        """Return True on Windows hosts."""
        return sys.platform == "win32"

    def spawn(
        self,
        cmd: Sequence[str],
        policy: SandboxPolicy,
        cwd: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> SandboxedProcess:
        """Launch the worker inside a Windows AppContainer, hidden desktop, and resource-capped Job Object."""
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
        active_backend_name = "windows_desktop_job"
        isolation_warning: Optional[str] = None
        if desktop_handle is not None:
            # 1. Try strongest isolation: AppContainer + Hidden Desktop + Job Object
            ac_disabled_env = os.environ.get("CAD_SANDBOX_DISABLE_APPCONTAINER", "").strip().lower() in ("1", "true", "yes", "on")
            ac_prep = _prepare_appcontainer(cmd, policy, cwd)
            if ac_prep is not None:
                ac_cmd, ac_sid = ac_prep
                if _grant_object_acl(desktop_handle, SE_WINDOW_OBJECT, ac_sid, DESKTOP_ALL_ACCESS, NO_INHERITANCE, check_existing=False):
                    ac_env = dict(worker_env)
                    if "LOCALAPPDATA" not in ac_env:
                        # Windows Store Python requires LOCALAPPDATA in the environment
                        # when spawned with EXTENDED_STARTUPINFO_PRESENT; point it strictly
                        # inside the worker's own isolated scratch/cwd directory.
                        ac_local = policy.scratch_dir or cwd or Path(tempfile.gettempdir())
                        ac_env["LOCALAPPDATA"] = str(ac_local.resolve())
                    # Windows Server / AppContainer redirects TEMP/TMP inside the container to
                    # <LOCALAPPDATA>\Packages\<APPCONTAINER_PROFILE_NAME>\AC\Temp; pre-create it
                    # so tempfile.gettempdir() inside the worker always finds a writable dir.
                    try:
                        (
                            Path(ac_env["LOCALAPPDATA"])
                            / "Packages"
                            / APPCONTAINER_PROFILE_NAME
                            / "AC"
                            / "Temp"
                        ).mkdir(parents=True, exist_ok=True)
                    except OSError:
                        pass
                    try:
                        proc_adapter = _spawn_on_hidden_desktop(
                            cmd=ac_cmd,
                            worker_env=ac_env,
                            cwd=cwd,
                            desktop_name=desktop_name,
                            job_handle=job_handle,
                            appcontainer_sid=ac_sid,
                        )
                        active_backend_name = "windows_appcontainer"
                    except Exception:
                        proc_adapter = None

            # 2. Fallback: Hidden Desktop + Job Object (e.g. non-NTFS / virtual drives)
            if proc_adapter is None:
                try:
                    proc_adapter = _spawn_on_hidden_desktop(
                        cmd=cmd,
                        worker_env=worker_env,
                        cwd=cwd,
                        desktop_name=desktop_name,
                        job_handle=job_handle,
                        appcontainer_sid=None,
                    )
                    active_backend_name = "windows_desktop_job"
                    if ac_disabled_env:
                        isolation_warning = (
                            "Reduced Safety Mode: Full Windows isolation was turned off "
                            "(CAD_SANDBOX_DISABLE_APPCONTAINER). Avoid opening untrusted scenes. "
                            "To fix: remove the CAD_SANDBOX_DISABLE_APPCONTAINER setting and restart."
                        )
                    elif policy.allow_network:
                        isolation_warning = (
                            "Reduced Safety Mode: Internet access was enabled for this scene, which weakens "
                            "Windows isolation. Avoid opening untrusted scenes in this mode."
                        )
                    else:
                        isolation_warning = (
                            "Reduced Safety Mode: Full Windows isolation isn't supported for this folder "
                            "(e.g. a cloud or network drive like Google Drive). Avoid opening untrusted scenes "
                            "from here. To fix: copy the project to a local drive (like C:\\) and reopen it."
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

            return SandboxedProcess(
                proc_adapter,  # type: ignore[arg-type]
                backend_name=active_backend_name,
                cleanup_fn=_cleanup,
                isolation_warning=isolation_warning,
            )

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

        return SandboxedProcess(
            popen,
            backend_name="windows_job_object",
            cleanup_fn=_cleanup_fallback,
            isolation_warning=(
                "Reduced Safety Mode: Full Windows isolation could not start in this session. "
                "Avoid opening untrusted scenes. To fix: run the app from a normal Windows desktop session."
            ),
        )


__all__ = ["WindowsSandboxBackend"]
