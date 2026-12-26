"""
Centralized, project-wide sandbox limits and runtime configuration.

Security rule:
    Sandbox configuration is NEVER read from inside a project or workspace folder
    (so untrusted projects cannot weaken or disable their own sandbox).

Profiles (all configurable in a single host-owned ``sandbox.json`` / TOML file):
    - ``trusted``   (Trusted Project Folders): 100% RAM (unlimited), unlimited timeout
    - ``untrusted`` (standalone ``.py``, ``.cadpkg``, static assets, ``push_code``): 25% RAM, 30 min timeout
    - ``strict``    (``--sandbox-strict``): 12.5% RAM, 5 min timeout

Layered resolution order (lowest -> highest precedence):
    1. Built-in per-profile defaults (``DEFAULT_SANDBOX_PROFILES``)
    2. Host-owned global app-data file (``CADPaths.sandbox_config_path()``)
    3. Explicit ``--sandbox-config <file>`` CLI parameter
    4. Environment variables (``CAD_SANDBOX_*``, ``CAD_UNSAFE_NO_SANDBOX``)
    5. Explicit CLI flags (``--sandbox-timeout``, ``--sandbox-max-memory``,
       ``--sandbox-max-cpu``, ``--sandbox-strict``, ``--unsafe-no-sandbox``)
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

from .paths import CADPaths

try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        tomllib = None  # type: ignore[assignment]


# ----------------------------------------------------------------------
# System RAM Detection & Percentage Helper
# ----------------------------------------------------------------------

PROFILE_TRUSTED = "trusted"
PROFILE_UNTRUSTED = "untrusted"
PROFILE_STRICT = "strict"
VALID_SANDBOX_PROFILES = (PROFILE_TRUSTED, PROFILE_UNTRUSTED, PROFILE_STRICT)

DEFAULT_TRUSTED_TIMEOUT_S: Optional[float] = None          # Unlimited
DEFAULT_TRUSTED_MEMORY_PERCENT: float = 100.0              # Unlimited (0 MiB cap)
DEFAULT_TRUSTED_CPU_PERCENT: float = 100.0                 # All logical CPUs (physical + HT)

DEFAULT_UNTRUSTED_TIMEOUT_S: float = 1800.0                # 30 minutes
DEFAULT_UNTRUSTED_MEMORY_PERCENT: float = 25.0             # 1/4 of system RAM
DEFAULT_UNTRUSTED_CPU_PERCENT: float = 50.0                # 50% logical CPUs (physical cores w/o HT, or half cores)
DEFAULT_UNTRUSTED_FALLBACK_MEMORY_MB: int = 2048

DEFAULT_STRICT_TIMEOUT_S: float = 300.0                    # 5 minutes
DEFAULT_STRICT_MEMORY_PERCENT: float = 12.5                # 1/8 of system RAM
DEFAULT_STRICT_CPU_PERCENT: float = 25.0                   # 25% logical CPUs
DEFAULT_STRICT_FALLBACK_MEMORY_MB: int = 1024

DEFAULT_SANDBOX_MAX_CPU_S: Optional[float] = None
DEFAULT_SANDBOX_MAX_PROCESSES: int = 1
DEFAULT_SANDBOX_STRICT: bool = False

DEFAULT_IPC_MAX_HEADER_BYTES: int = 16 * 1024 * 1024       # 16 MiB
DEFAULT_IPC_MAX_PAYLOAD_BYTES: int = 512 * 1024 * 1024     # 512 MiB

DEFAULT_CACHE_ENTRY_MAX_BYTES: int = 128 * 1024 * 1024     # 128 MiB
DEFAULT_CACHE_QUOTA_BYTES: int = 512 * 1024 * 1024         # 512 MiB

DEFAULT_PACKAGE_MAX_FILES: int = 2000
DEFAULT_PACKAGE_MAX_BYTES: int = 4 * 1024 * 1024 * 1024    # 4 GiB (0 = unlimited)


def get_total_system_memory_mb() -> Optional[int]:
    """Return total physical system RAM in MiB using stdlib only, or ``None`` if unavailable."""
    try:
        if sys.platform == "win32":
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_mb = int(stat.ullTotalPhys // (1024 * 1024))
                return total_mb if total_mb > 0 else None
        elif hasattr(os, "sysconf"):
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if isinstance(page_size, int) and isinstance(phys_pages, int) and page_size > 0 and phys_pages > 0:
                total_mb = int((page_size * phys_pages) // (1024 * 1024))
                return total_mb if total_mb > 0 else None
    except Exception:
        pass
    return None


def compute_memory_limit_mb(
    percent: float,
    *,
    total_mb: Optional[int] = None,
    fallback_mb: int = DEFAULT_UNTRUSTED_FALLBACK_MEMORY_MB,
) -> int:
    """
    Convert a RAM percentage into a MiB cap without arbitrary clamping.

    - ``percent <= 0`` or ``percent >= 100`` -> ``0`` (unlimited / no OS cap).
    - Otherwise returns ``max(1, round(total_mb * percent / 100))``, or
      ``fallback_mb`` when system RAM cannot be detected.

    Args:
        percent: Percentage of total system RAM or logical CPUs (``<= 0`` or ``>= 100`` means unlimited).
        total_mb: Optional explicit total system RAM in MiB (auto-detected when omitted).
        fallback_mb: Fallback memory cap in MiB when total system RAM cannot be detected.
    """
    pct = float(percent)
    if pct <= 0.0 or pct >= 100.0:
        return 0
    detected = total_mb if total_mb is not None else get_total_system_memory_mb()
    if detected is None or detected <= 0:
        return int(fallback_mb)
    return max(1, int(round(detected * (pct / 100.0))))


def get_logical_cpu_count() -> int:
    """Return the number of logical CPUs (physical cores + hyperthreading), minimum 1."""
    return max(1, int(os.cpu_count() or 1))


def compute_cpu_thread_limit(
    percent: Optional[float],
    *,
    max_cpu_count: Optional[int] = None,
    logical_cpus: Optional[int] = None,
) -> Optional[int]:
    """
    Resolve logical core / thread budget from ``max_cpu_count`` (priority) or ``percent``.

    - ``max_cpu_count == 0`` -> ``None`` (explicitly unlimited).
    - ``max_cpu_count > 0`` -> ``min(max_cpu_count, logical_cpus)`` (takes priority over ``percent``).
    - Otherwise uses ``percent``: ``None``, ``<= 0``, or ``>= 100`` -> ``None`` (all logical CPUs);
      ``0 < percent < 100`` -> ``max(1, round(logical_cpus * percent / 100))``.

    Args:
        percent: Percentage of total system RAM or logical CPUs (``<= 0`` or ``>= 100`` means unlimited).
        max_cpu_count: Optional explicit logical CPU count cap (takes priority over ``percent``).
        logical_cpus: Optional explicit logical CPU count (defaults to ``os.cpu_count()``).
    """
    total = max(1, int(logical_cpus if logical_cpus is not None else get_logical_cpu_count()))
    if max_cpu_count is not None:
        cnt = int(max_cpu_count)
        if cnt <= 0 or cnt >= total:
            return None
        return cnt
    if percent is None:
        return None
    pct = float(percent)
    if pct <= 0.0 or pct >= 100.0:
        return None
    return max(1, int(round(total * (pct / 100.0))))


def resolve_cpu_limits(
    max_cpu_percent: Optional[float],
    max_cpu_count: Optional[int] = None,
    *,
    logical_cpus: Optional[int] = None,
) -> tuple[Optional[int], float]:
    """
    Resolve ``(thread_limit, effective_cpu_percent)`` where ``max_cpu_count`` takes
    priority over ``max_cpu_percent``.

    Args:
        max_cpu_percent: Optional CPU percentage cap (``0–100``).
        max_cpu_count: Optional explicit logical CPU count cap (takes priority over ``percent``).
        logical_cpus: Optional explicit logical CPU count (defaults to ``os.cpu_count()``).
    """
    total = max(1, int(logical_cpus if logical_cpus is not None else get_logical_cpu_count()))
    if max_cpu_count is not None:
        cnt = int(max_cpu_count)
        if cnt <= 0 or cnt >= total:
            return None, 100.0
        eff_pct = max(0.01, min(100.0, (cnt / float(total)) * 100.0))
        return cnt, eff_pct
    if max_cpu_percent is None:
        return None, 100.0
    pct = float(max_cpu_percent)
    if pct <= 0.0 or pct >= 100.0:
        return None, 100.0
    return max(1, int(round(total * (pct / 100.0)))), pct


# Backwards-compatible canonical aliases (reflecting the default untrusted profile)
DEFAULT_SANDBOX_TIMEOUT_S: float = DEFAULT_UNTRUSTED_TIMEOUT_S
DEFAULT_SANDBOX_MAX_MEMORY_MB: int = compute_memory_limit_mb(
    DEFAULT_UNTRUSTED_MEMORY_PERCENT,
    fallback_mb=DEFAULT_UNTRUSTED_FALLBACK_MEMORY_MB,
)


def _parse_bool(val: Any) -> Optional[bool]:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return None


def _parse_timeout(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, str) and val.strip().lower() in ("", "none", "null", "unlimited", "inf"):
        return None
    f = float(val)
    return None if f <= 0.0 else max(0.5, f)


def load_sandbox_config_file(file_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load a standalone sandbox config file (JSON or TOML).
    Accepts either a flat dict, a nested ``{"sandbox": {...}}`` table, or
    profile sections (``"profiles": {"trusted": ..., "untrusted": ..., "strict": ...}``
    or top-level ``"trusted"`` / ``"untrusted"`` / ``"strict"`` keys).
    Returns ``{}`` if the file does not exist.

    Args:
        file_path: Path to a scene file, asset file, or config file.
    """
    p = Path(file_path).expanduser().resolve()
    if not p.is_file():
        return {}
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return {}

    parsed: Optional[Dict[str, Any]] = None
    if p.suffix.lower() == ".json" or text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                parsed = obj
        except Exception:
            pass

    if parsed is None and tomllib is not None:
        try:
            obj = tomllib.loads(text)
            if isinstance(obj, dict):
                parsed = obj
        except Exception:
            pass

    if not parsed:
        return {}

    if isinstance(parsed.get("sandbox"), dict):
        return dict(parsed["sandbox"])
    return dict(parsed)


@dataclass
class SandboxProfileLimits:
    """Resource limits for a single sandbox profile (``trusted``, ``untrusted``, or ``strict``)."""

    timeout_s: Optional[float] = DEFAULT_UNTRUSTED_TIMEOUT_S
    max_memory_percent: Optional[float] = DEFAULT_UNTRUSTED_MEMORY_PERCENT
    max_memory_mb: Optional[int] = None
    max_cpu_percent: Optional[float] = DEFAULT_UNTRUSTED_CPU_PERCENT
    max_cpu_count: Optional[int] = None
    max_cpu_s: Optional[float] = DEFAULT_SANDBOX_MAX_CPU_S
    max_processes: int = DEFAULT_SANDBOX_MAX_PROCESSES
    fallback_memory_mb: int = DEFAULT_UNTRUSTED_FALLBACK_MEMORY_MB

    def copy(self) -> SandboxProfileLimits:
        """Return a shallow copy of this profile's limits."""
        return SandboxProfileLimits(**self.__dict__)

    def effective_memory_mb(self, *, total_mb: Optional[int] = None) -> int:
        """
        Resolve effective MiB cap (``0`` = unlimited).

        Args:
            total_mb: Optional total system RAM in MiB override for deterministic testing.
        """
        if self.max_memory_mb is not None:
            return max(0, int(self.max_memory_mb))
        if self.max_memory_percent is not None:
            return compute_memory_limit_mb(
                self.max_memory_percent,
                total_mb=total_mb,
                fallback_mb=self.fallback_memory_mb,
            )
        return 0

    def apply_mapping(self, data: Mapping[str, Any]) -> None:
        """
        Update this profile's limits from a configuration mapping.

        Args:
            data: Configuration mapping (e.g. loaded from JSON or TOML).
        """
        if not isinstance(data, Mapping):
            return
        if "timeout_s" in data:
            self.timeout_s = _parse_timeout(data["timeout_s"])
        if "max_memory_percent" in data and data["max_memory_percent"] is not None:
            self.max_memory_percent = float(data["max_memory_percent"])
            self.max_memory_mb = None
        if "max_memory_mb" in data and data["max_memory_mb"] is not None:
            self.max_memory_mb = max(0, int(data["max_memory_mb"]))
        if "max_cpu_percent" in data and data["max_cpu_percent"] is not None:
            pct = float(data["max_cpu_percent"])
            self.max_cpu_percent = 100.0 if (pct <= 0.0 or pct >= 100.0) else pct
        if "max_cpu_count" in data:
            v_cnt = data["max_cpu_count"]
            self.max_cpu_count = None if v_cnt is None else max(0, int(v_cnt))
        if "max_cpu_time_s" in data:
            v = data["max_cpu_time_s"]
            self.max_cpu_s = None if (v is None or float(v) <= 0) else float(v)
        elif "max_cpu_s" in data:
            v = data["max_cpu_s"]
            self.max_cpu_s = None if (v is None or float(v) <= 0) else float(v)
        if data.get("max_processes") is not None:
            self.max_processes = max(1, int(data["max_processes"]))


def _default_profiles() -> Dict[str, SandboxProfileLimits]:
    return {
        PROFILE_TRUSTED: SandboxProfileLimits(
            timeout_s=DEFAULT_TRUSTED_TIMEOUT_S,
            max_memory_percent=DEFAULT_TRUSTED_MEMORY_PERCENT,
            max_memory_mb=None,
            max_cpu_percent=DEFAULT_TRUSTED_CPU_PERCENT,
            max_cpu_s=DEFAULT_SANDBOX_MAX_CPU_S,
            max_processes=DEFAULT_SANDBOX_MAX_PROCESSES,
            fallback_memory_mb=0,
        ),
        PROFILE_UNTRUSTED: SandboxProfileLimits(
            timeout_s=DEFAULT_UNTRUSTED_TIMEOUT_S,
            max_memory_percent=DEFAULT_UNTRUSTED_MEMORY_PERCENT,
            max_memory_mb=None,
            max_cpu_percent=DEFAULT_UNTRUSTED_CPU_PERCENT,
            max_cpu_s=DEFAULT_SANDBOX_MAX_CPU_S,
            max_processes=DEFAULT_SANDBOX_MAX_PROCESSES,
            fallback_memory_mb=DEFAULT_UNTRUSTED_FALLBACK_MEMORY_MB,
        ),
        PROFILE_STRICT: SandboxProfileLimits(
            timeout_s=DEFAULT_STRICT_TIMEOUT_S,
            max_memory_percent=DEFAULT_STRICT_MEMORY_PERCENT,
            max_memory_mb=None,
            max_cpu_percent=DEFAULT_STRICT_CPU_PERCENT,
            max_cpu_s=DEFAULT_SANDBOX_MAX_CPU_S,
            max_processes=DEFAULT_SANDBOX_MAX_PROCESSES,
            fallback_memory_mb=DEFAULT_STRICT_FALLBACK_MEMORY_MB,
        ),
    }


@dataclass(frozen=True)
class ResolvedSandboxLimits:
    """Concrete limits resolved for a specific scene tier and strictness."""

    profile: str
    timeout_s: Optional[float]
    max_memory_mb: int
    max_cpu_percent: float
    max_cpu_count: Optional[int]
    max_cpu_s: Optional[float]
    max_processes: int
    strict: bool


@dataclass
class SandboxConfig:
    """Active resource limits, per-profile settings, and containment flags for CAD sandboxes."""

    profiles: Dict[str, SandboxProfileLimits] = field(default_factory=_default_profiles)
    # Explicit global/CLI/env overrides (take precedence over per-profile values when set)
    _timeout_override_set: bool = False
    _timeout_override: Optional[float] = None
    _memory_override_mb: Optional[int] = None
    _cpu_percent_override: Optional[float] = None
    _cpu_count_override_set: bool = False
    _cpu_count_override: Optional[int] = None
    _cpu_override_set: bool = False
    _cpu_override: Optional[float] = None
    _processes_override: Optional[int] = None

    strict: bool = DEFAULT_SANDBOX_STRICT
    require_signed_packages: bool = False
    cache_quota_bytes: int = DEFAULT_CACHE_QUOTA_BYTES
    cache_entry_max_bytes: int = DEFAULT_CACHE_ENTRY_MAX_BYTES
    ipc_max_header_bytes: int = DEFAULT_IPC_MAX_HEADER_BYTES
    ipc_max_payload_bytes: int = DEFAULT_IPC_MAX_PAYLOAD_BYTES
    package_max_files: int = DEFAULT_PACKAGE_MAX_FILES
    package_max_bytes: int = DEFAULT_PACKAGE_MAX_BYTES

    def copy(self) -> SandboxConfig:
        """Return a deep copy of this sandbox configuration and all profiles."""
        return SandboxConfig(
            profiles={k: v.copy() for k, v in self.profiles.items()},
            _timeout_override_set=self._timeout_override_set,
            _timeout_override=self._timeout_override,
            _memory_override_mb=self._memory_override_mb,
            _cpu_percent_override=self._cpu_percent_override,
            _cpu_count_override_set=self._cpu_count_override_set,
            _cpu_count_override=self._cpu_count_override,
            _cpu_override_set=self._cpu_override_set,
            _cpu_override=self._cpu_override,
            _processes_override=self._processes_override,
            strict=self.strict,
            require_signed_packages=self.require_signed_packages,
            cache_quota_bytes=self.cache_quota_bytes,
            cache_entry_max_bytes=self.cache_entry_max_bytes,
            ipc_max_header_bytes=self.ipc_max_header_bytes,
            ipc_max_payload_bytes=self.ipc_max_payload_bytes,
            package_max_files=self.package_max_files,
            package_max_bytes=self.package_max_bytes,
        )

    def select_profile_name(self, tier: str = "untrusted_py", strict: Optional[bool] = None) -> str:
        """
        Choose the active profile name (``strict``, ``trusted``, or ``untrusted``).

        Args:
            tier: Sandbox trust tier (``"trusted_project"``, ``"untrusted_package"``, or ``"untrusted_py"``).
            strict: Optional strict-mode override (``None`` uses global sandbox configuration).
        """
        eff_strict = self.strict if strict is None else bool(strict)
        if eff_strict:
            return PROFILE_STRICT
        if tier == "trusted_project":
            return PROFILE_TRUSTED
        return PROFILE_UNTRUSTED

    def resolve_for(
        self,
        *,
        tier: str = "untrusted_py",
        strict: Optional[bool] = None,
        total_mb: Optional[int] = None,
    ) -> ResolvedSandboxLimits:
        """
        Resolve concrete limits for ``tier`` and ``strict`` with global/CLI/env overrides applied.

        Args:
            tier: Sandbox trust tier (``"trusted_project"``, ``"untrusted_package"``, or ``"untrusted_py"``).
            strict: Optional strict-mode override (``None`` uses global sandbox configuration).
            total_mb: Optional explicit total system RAM in MiB (auto-detected when omitted).
        """
        eff_strict = self.strict if strict is None else bool(strict)
        profile_name = self.select_profile_name(tier=tier, strict=eff_strict)
        prof = self.profiles.get(profile_name) or self.profiles[PROFILE_UNTRUSTED]

        timeout_s = self._timeout_override if self._timeout_override_set else prof.timeout_s
        max_memory_mb = (
            self._memory_override_mb
            if self._memory_override_mb is not None
            else prof.effective_memory_mb(total_mb=total_mb)
        )
        max_cpu_percent = (
            self._cpu_percent_override
            if self._cpu_percent_override is not None
            else (prof.max_cpu_percent if prof.max_cpu_percent is not None else 100.0)
        )
        max_cpu_count = (
            self._cpu_count_override
            if self._cpu_count_override_set
            else prof.max_cpu_count
        )
        max_cpu_s = self._cpu_override if self._cpu_override_set else prof.max_cpu_s
        max_processes = (
            self._processes_override if self._processes_override is not None else prof.max_processes
        )

        return ResolvedSandboxLimits(
            profile=profile_name,
            timeout_s=timeout_s,
            max_memory_mb=max_memory_mb,
            max_cpu_percent=max_cpu_percent,
            max_cpu_count=max_cpu_count,
            max_cpu_s=max_cpu_s,
            max_processes=max_processes,
            strict=eff_strict,
        )

    # Convenience properties reflecting the active default (untrusted/strict) view
    @property
    def timeout_s(self) -> Optional[float]:
        """Effective wall-clock timeout in seconds for the active default profile."""
        return self.resolve_for(tier="untrusted_py").timeout_s

    @timeout_s.setter
    def timeout_s(self, value: Optional[float]) -> None:
        self._timeout_override_set = True
        self._timeout_override = _parse_timeout(value)

    @property
    def max_memory_mb(self) -> int:
        """Effective memory limit in MiB (``0`` means unlimited) for the active default profile."""
        return self.resolve_for(tier="untrusted_py").max_memory_mb

    @max_memory_mb.setter
    def max_memory_mb(self, value: int) -> None:
        self._memory_override_mb = max(0, int(value))

    @property
    def max_cpu_percent(self) -> float:
        """Effective CPU percentage budget for the active default profile."""
        return self.resolve_for(tier="untrusted_py").max_cpu_percent

    @max_cpu_percent.setter
    def max_cpu_percent(self, value: float) -> None:
        pct = float(value)
        self._cpu_percent_override = 100.0 if (pct <= 0.0 or pct >= 100.0) else pct

    @property
    def max_cpu_count(self) -> Optional[int]:
        """Effective logical CPU count cap (or ``None`` for percentage-based budgeting)."""
        return self.resolve_for(tier="untrusted_py").max_cpu_count

    @max_cpu_count.setter
    def max_cpu_count(self, value: Optional[int]) -> None:
        self._cpu_count_override_set = True
        self._cpu_count_override = None if value is None else max(0, int(value))

    @property
    def max_cpu_s(self) -> Optional[float]:
        """Effective cumulative CPU time cap in seconds (or ``None`` for unlimited)."""
        return self.resolve_for(tier="untrusted_py").max_cpu_s

    @max_cpu_s.setter
    def max_cpu_s(self, value: Optional[float]) -> None:
        self._cpu_override_set = True
        self._cpu_override = None if (value is None or float(value) <= 0) else float(value)

    @property
    def max_processes(self) -> int:
        """Maximum number of processes allowed inside the sandbox container."""
        return self.resolve_for(tier="untrusted_py").max_processes

    @max_processes.setter
    def max_processes(self, value: int) -> None:
        self._processes_override = max(1, int(value))

    def apply_mapping(self, data: Mapping[str, Any]) -> None:
        """
        Apply values from a host-owned sandbox config dict (supports per-profile sections & flat keys).

        Args:
            data: Configuration mapping (e.g. loaded from JSON or TOML).
        """
        if not isinstance(data, Mapping):
            return

        # 1. Per-profile sections: either under "profiles": {...} or top-level "trusted"/"untrusted"/"strict"
        profiles_block = data.get("profiles")
        if isinstance(profiles_block, Mapping):
            for pname in VALID_SANDBOX_PROFILES:
                section = profiles_block.get(pname)
                if isinstance(section, Mapping):
                    self.profiles[pname].apply_mapping(section)
        for pname in VALID_SANDBOX_PROFILES:
            section = data.get(pname)
            if isinstance(section, Mapping):
                self.profiles[pname].apply_mapping(section)

        # 2. Optional top-level flat overrides (override all profiles)
        if "timeout_s" in data:
            self.timeout_s = _parse_timeout(data["timeout_s"])
        if data.get("max_memory_percent") is not None:
            pct = float(data["max_memory_percent"])
            self.max_memory_mb = compute_memory_limit_mb(pct)
        if data.get("max_memory_mb") is not None:
            self.max_memory_mb = max(0, int(data["max_memory_mb"]))
        if data.get("max_cpu_percent") is not None:
            self.max_cpu_percent = float(data["max_cpu_percent"])
        if "max_cpu_count" in data:
            v_cnt = data["max_cpu_count"]
            self.max_cpu_count = None if v_cnt is None else max(0, int(v_cnt))
        if "max_cpu_time_s" in data:
            v = data["max_cpu_time_s"]
            self.max_cpu_s = None if (v is None or float(v) <= 0) else float(v)
        elif "max_cpu_s" in data:
            v = data["max_cpu_s"]
            self.max_cpu_s = None if (v is None or float(v) <= 0) else float(v)
        if data.get("max_processes") is not None:
            self.max_processes = max(1, int(data["max_processes"]))
        if "strict" in data:
            b = _parse_bool(data["strict"])
            if b is not None:
                self.strict = b
        if "require_signed_packages" in data:
            b = _parse_bool(data["require_signed_packages"])
            if b is not None:
                self.require_signed_packages = b
        if data.get("cache_quota_mb") is not None:
            self.cache_quota_bytes = max(1, int(float(data["cache_quota_mb"]) * 1024 * 1024))
        elif data.get("cache_quota_bytes") is not None:
            self.cache_quota_bytes = max(1, int(data["cache_quota_bytes"]))
        if data.get("package_max_mb") is not None:
            mb = float(data["package_max_mb"])
            self.package_max_bytes = 0 if mb <= 0 else int(mb * 1024 * 1024)
        elif data.get("package_max_bytes") is not None:
            self.package_max_bytes = max(0, int(data["package_max_bytes"]))

    def apply_env(self) -> None:
        """Apply ``CAD_SANDBOX_*`` environment variable overrides."""
        if os.environ.get("CAD_SANDBOX_TIMEOUT_S") is not None and os.environ.get("CAD_SANDBOX_TIMEOUT_S") != "":
            try:
                self.timeout_s = _parse_timeout(os.environ["CAD_SANDBOX_TIMEOUT_S"])
            except ValueError:
                pass
        if os.environ.get("CAD_SANDBOX_MAX_MEMORY_MB"):
            try:
                self.max_memory_mb = max(0, int(os.environ["CAD_SANDBOX_MAX_MEMORY_MB"]))
            except ValueError:
                pass
        if os.environ.get("CAD_SANDBOX_MAX_CPU_PERCENT"):
            try:
                self.max_cpu_percent = float(os.environ["CAD_SANDBOX_MAX_CPU_PERCENT"])
            except ValueError:
                pass
        if os.environ.get("CAD_SANDBOX_MAX_CPU_COUNT") is not None and os.environ.get("CAD_SANDBOX_MAX_CPU_COUNT") != "":
            try:
                self.max_cpu_count = max(0, int(os.environ["CAD_SANDBOX_MAX_CPU_COUNT"]))
            except ValueError:
                pass
        raw_cpu_time = os.environ.get("CAD_SANDBOX_MAX_CPU_TIME_S") or os.environ.get("CAD_SANDBOX_MAX_CPU_S")
        if raw_cpu_time:
            try:
                val = float(raw_cpu_time)
                self.max_cpu_s = None if val <= 0 else val
            except ValueError:
                pass
        if os.environ.get("CAD_SANDBOX_MAX_PROCESSES"):
            try:
                self.max_processes = max(1, int(os.environ["CAD_SANDBOX_MAX_PROCESSES"]))
            except ValueError:
                pass
        if os.environ.get("CAD_SANDBOX_STRICT") is not None:
            b = _parse_bool(os.environ.get("CAD_SANDBOX_STRICT"))
            if b is not None:
                self.strict = b
        if os.environ.get("CAD_SANDBOX_REQUIRE_SIGNED") is not None:
            b = _parse_bool(os.environ.get("CAD_SANDBOX_REQUIRE_SIGNED"))
            if b is not None:
                self.require_signed_packages = b
        if os.environ.get("CAD_SANDBOX_PACKAGE_MAX_MB"):
            try:
                mb = float(os.environ["CAD_SANDBOX_PACKAGE_MAX_MB"])
                self.package_max_bytes = 0 if mb <= 0 else int(mb * 1024 * 1024)
            except ValueError:
                pass


_ACTIVE_SANDBOX_CONFIG: SandboxConfig = SandboxConfig()


def get_sandbox_config() -> SandboxConfig:
    """Return the active project-wide ``SandboxConfig`` (with live env var overrides applied)."""
    cfg = _ACTIVE_SANDBOX_CONFIG.copy()
    cfg.apply_env()
    return cfg


def configure_sandbox(
    *,
    config_file: Optional[Union[str, Path]] = None,
    load_global: bool = False,
    timeout_s: Optional[float] = None,
    max_memory_mb: Optional[int] = None,
    max_cpu_percent: Optional[float] = None,
    max_cpu_count: Optional[int] = None,
    max_cpu_s: Optional[float] = None,
    max_processes: Optional[int] = None,
    strict: Optional[bool] = None,
    require_signed_packages: Optional[bool] = None,
    package_max_mb: Optional[float] = None,
) -> SandboxConfig:
    """
    Update the project-wide ``SandboxConfig`` from host app-data, explicit file, and/or overrides.

    Args:
        config_file: Optional path to a standalone sandbox config file (JSON or TOML).
        load_global: If ``True``, load the host-owned global sandbox config file before applying overrides.
        timeout_s: Optional wall-clock timeout in seconds (``None`` uses the active sandbox profile).
        max_memory_mb: Optional explicit memory limit override in MiB (``0`` = unlimited).
        max_cpu_percent: Optional CPU percentage cap (``0–100``).
        max_cpu_count: Optional explicit logical CPU count cap (takes priority over ``percent``).
        max_cpu_s: Optional cumulative CPU time cap in seconds.
        max_processes: Optional maximum process count allowed inside the sandbox.
        strict: Optional strict-mode override (``None`` uses global sandbox configuration).
        require_signed_packages: If ``True``, refuse to open unsigned or untrusted ``.cadpkg`` archives.
        package_max_mb: Optional maximum uncompressed package size in MiB (``0`` = unlimited).
    """
    global _ACTIVE_SANDBOX_CONFIG
    if load_global:
        global_data = load_sandbox_config_file(CADPaths.sandbox_config_path())
        if global_data:
            _ACTIVE_SANDBOX_CONFIG.apply_mapping(global_data)
    if config_file is not None:
        file_data = load_sandbox_config_file(config_file)
        if file_data:
            _ACTIVE_SANDBOX_CONFIG.apply_mapping(file_data)
    if timeout_s is not None:
        _ACTIVE_SANDBOX_CONFIG.timeout_s = _parse_timeout(timeout_s)
    if max_memory_mb is not None:
        _ACTIVE_SANDBOX_CONFIG.max_memory_mb = max(0, int(max_memory_mb))
    if max_cpu_percent is not None:
        _ACTIVE_SANDBOX_CONFIG.max_cpu_percent = float(max_cpu_percent)
    if max_cpu_count is not None:
        _ACTIVE_SANDBOX_CONFIG.max_cpu_count = max(0, int(max_cpu_count))
    if max_cpu_s is not None:
        _ACTIVE_SANDBOX_CONFIG.max_cpu_s = None if float(max_cpu_s) <= 0 else float(max_cpu_s)
    if max_processes is not None:
        _ACTIVE_SANDBOX_CONFIG.max_processes = max(1, int(max_processes))
    if strict is not None:
        _ACTIVE_SANDBOX_CONFIG.strict = bool(strict)
    if require_signed_packages is not None:
        _ACTIVE_SANDBOX_CONFIG.require_signed_packages = bool(require_signed_packages)
    if package_max_mb is not None:
        mb = float(package_max_mb)
        _ACTIVE_SANDBOX_CONFIG.package_max_bytes = 0 if mb <= 0 else int(mb * 1024 * 1024)
    return get_sandbox_config()


def reset_sandbox_config() -> SandboxConfig:
    """Reset the active ``SandboxConfig`` back to built-in defaults."""
    global _ACTIVE_SANDBOX_CONFIG
    _ACTIVE_SANDBOX_CONFIG = SandboxConfig()
    return get_sandbox_config()


def add_sandbox_cli_args(parser: Any) -> None:
    """
    Register shared sandbox containment & resource-limit CLI flags on an argparse parser.

    Args:
        parser: ``argparse.ArgumentParser`` instance to populate with sandbox CLI flags.
    """
    parser.add_argument(
        "--sandbox-config",
        dest="sandbox_config",
        type=str,
        default=None,
        help=f"Path to a host-owned sandbox config file (JSON/TOML; default global: {str(CADPaths.sandbox_config_path()).replace('%', '%%')}).",
    )
    parser.add_argument(
        "--sandbox-strict",
        dest="sandbox_strict",
        action="store_true",
        default=False,
        help="Strict sandbox isolation: contain all temp/env/cache files inside .cad/tmp, mount project dirs read-only, and apply strict resource limits (12.5%% RAM, 5 min timeout).",
    )
    parser.add_argument(
        "--sandbox-timeout",
        dest="sandbox_timeout",
        type=float,
        default=None,
        help="Wall-clock timeout in seconds (0 = unlimited; defaults: trusted=unlimited, untrusted=1800s, strict=300s).",
    )
    parser.add_argument(
        "--sandbox-max-memory",
        dest="sandbox_max_memory",
        type=int,
        default=None,
        help="Maximum worker memory in MiB (0 = unlimited; defaults: trusted=100%%, untrusted=25%%, strict=12.5%% of RAM).",
    )
    parser.add_argument(
        "--sandbox-max-cpu-percent",
        dest="sandbox_max_cpu_percent",
        type=float,
        default=None,
        help="Maximum worker CPU utilization percentage (100 or 0 = unlimited; defaults: trusted=100%%, untrusted=50%%, strict=25%%).",
    )
    parser.add_argument(
        "--sandbox-max-cpu-count",
        dest="sandbox_max_cpu_count",
        type=int,
        default=None,
        help="Maximum worker logical CPU / thread count (0 = unlimited; takes priority over --sandbox-max-cpu-percent).",
    )
    parser.add_argument(
        "--sandbox-max-cpu-time",
        dest="sandbox_max_cpu_time",
        type=float,
        default=None,
        help="Maximum worker CPU time in seconds (0 = unlimited; default: unlimited).",
    )
    parser.add_argument(
        "--sandbox-max-package-size",
        dest="sandbox_max_package_size",
        type=float,
        default=None,
        help="Maximum uncompressed .cadpkg size in MiB (0 = unlimited; default: 4096 MiB).",
    )
    parser.add_argument(
        "--sandbox-require-signed",
        dest="sandbox_require_signed",
        action="store_true",
        default=False,
        help="Refuse to open any .cadpkg archive unless its Ed25519 signature is verified by a key in your host keyring.",
    )
    parser.add_argument(
        "--unsafe-no-sandbox",
        dest="unsafe_no_sandbox",
        action="store_true",
        default=False,
        help="Disable OS-level sandboxing and run scene code in-process (unsafe; off by default).",
    )


def apply_sandbox_cli_args(
    args: Any,
    *,
    sandbox_config_file: Optional[Union[str, Path]] = None,
) -> SandboxConfig:
    """
    Resolve host-owned global app-data config + explicit ``--sandbox-config`` + env vars
    + CLI flags and activate sandbox mode & limits. Never reads project/workspace configs.

    Args:
        args: Parsed ``argparse.Namespace`` containing sandbox CLI flags.
        sandbox_config_file: Optional explicit sandbox config file path overriding ``args.sandbox_config``.
    """
    from cad.scene.loader import set_sandbox_mode, set_sandbox_strict

    explicit_file = sandbox_config_file or getattr(args, "sandbox_config", None)

    reset_sandbox_config()
    cfg = configure_sandbox(
        load_global=True,
        config_file=explicit_file,
        timeout_s=getattr(args, "sandbox_timeout", None),
        max_memory_mb=getattr(args, "sandbox_max_memory", None),
        max_cpu_percent=getattr(args, "sandbox_max_cpu_percent", None),
        max_cpu_count=getattr(args, "sandbox_max_cpu_count", None),
        max_cpu_s=getattr(args, "sandbox_max_cpu_time", None),
        strict=True if getattr(args, "sandbox_strict", False) else None,
        require_signed_packages=True if getattr(args, "sandbox_require_signed", False) else None,
        package_max_mb=getattr(args, "sandbox_max_package_size", None),
    )

    # Check if host-owned global or explicit --sandbox-config sets enabled=false
    host_enabled: Optional[bool] = None
    global_data = load_sandbox_config_file(CADPaths.sandbox_config_path())
    if "enabled" in global_data:
        host_enabled = _parse_bool(global_data["enabled"])
    if explicit_file is not None:
        explicit_data = load_sandbox_config_file(explicit_file)
        if "enabled" in explicit_data:
            host_enabled = _parse_bool(explicit_data["enabled"])

    unsafe_flag = bool(getattr(args, "unsafe_no_sandbox", False))
    sandbox_on = (not unsafe_flag) if host_enabled is None else (host_enabled and not unsafe_flag)

    set_sandbox_mode(sandbox_on)
    set_sandbox_strict(cfg.strict)
    if not sandbox_on:
        from cad.scene.sandbox.backends.base import emit_sandbox_warning
        emit_sandbox_warning(
            "Safety sandbox is OFF (--unsafe-no-sandbox / config). Scenes have full access to your files "
            "and internet. Avoid opening downloaded or untrusted scenes. "
            "To fix: restart without --unsafe-no-sandbox (or re-enable sandbox in your settings)."
        )
    return cfg


__all__ = [
    "PROFILE_TRUSTED",
    "PROFILE_UNTRUSTED",
    "PROFILE_STRICT",
    "VALID_SANDBOX_PROFILES",
    "DEFAULT_TRUSTED_TIMEOUT_S",
    "DEFAULT_TRUSTED_MEMORY_PERCENT",
    "DEFAULT_TRUSTED_CPU_PERCENT",
    "DEFAULT_UNTRUSTED_TIMEOUT_S",
    "DEFAULT_UNTRUSTED_MEMORY_PERCENT",
    "DEFAULT_UNTRUSTED_CPU_PERCENT",
    "DEFAULT_UNTRUSTED_FALLBACK_MEMORY_MB",
    "DEFAULT_STRICT_TIMEOUT_S",
    "DEFAULT_STRICT_MEMORY_PERCENT",
    "DEFAULT_STRICT_CPU_PERCENT",
    "DEFAULT_STRICT_FALLBACK_MEMORY_MB",
    "DEFAULT_SANDBOX_TIMEOUT_S",
    "DEFAULT_SANDBOX_MAX_MEMORY_MB",
    "DEFAULT_SANDBOX_MAX_CPU_S",
    "DEFAULT_SANDBOX_MAX_PROCESSES",
    "DEFAULT_SANDBOX_STRICT",
    "DEFAULT_IPC_MAX_HEADER_BYTES",
    "DEFAULT_IPC_MAX_PAYLOAD_BYTES",
    "DEFAULT_CACHE_ENTRY_MAX_BYTES",
    "DEFAULT_CACHE_QUOTA_BYTES",
    "DEFAULT_PACKAGE_MAX_FILES",
    "DEFAULT_PACKAGE_MAX_BYTES",
    "get_total_system_memory_mb",
    "compute_memory_limit_mb",
    "get_logical_cpu_count",
    "compute_cpu_thread_limit",
    "resolve_cpu_limits",
    "SandboxProfileLimits",
    "ResolvedSandboxLimits",
    "SandboxConfig",
    "load_sandbox_config_file",
    "get_sandbox_config",
    "configure_sandbox",
    "reset_sandbox_config",
    "add_sandbox_cli_args",
    "apply_sandbox_cli_args",
]
