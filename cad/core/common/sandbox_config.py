"""
Centralized, project-wide sandbox limits and runtime configuration.

Security rule:
    Sandbox configuration is NEVER read from inside a project or workspace folder
    (so untrusted projects cannot weaken or disable their own sandbox).

Layered resolution order (lowest -> highest precedence):
    1. Built-in default constants (``DEFAULT_SANDBOX_*``)
    2. Host-owned global app-data file (``CADPaths.sandbox_config_path()``)
    3. Explicit ``--sandbox-config <file>`` CLI parameter
    4. Environment variables (``CAD_SANDBOX_*``, ``CAD_UNSAFE_NO_SANDBOX``)
    5. Explicit CLI flags (``--sandbox-timeout``, ``--sandbox-max-memory``,
       ``--sandbox-max-cpu``, ``--sandbox-strict``, ``--unsafe-no-sandbox``)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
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
# Canonical Default Constants
# ----------------------------------------------------------------------

DEFAULT_SANDBOX_TIMEOUT_S: float = 120.0
DEFAULT_SANDBOX_MAX_MEMORY_MB: int = 2048
DEFAULT_SANDBOX_MAX_CPU_S: Optional[float] = None
DEFAULT_SANDBOX_MAX_PROCESSES: int = 1
DEFAULT_SANDBOX_STRICT: bool = False

DEFAULT_IPC_MAX_HEADER_BYTES: int = 16 * 1024 * 1024       # 16 MiB
DEFAULT_IPC_MAX_PAYLOAD_BYTES: int = 512 * 1024 * 1024     # 512 MiB

DEFAULT_CACHE_ENTRY_MAX_BYTES: int = 128 * 1024 * 1024     # 128 MiB
DEFAULT_CACHE_QUOTA_BYTES: int = 512 * 1024 * 1024         # 512 MiB

DEFAULT_PACKAGE_MAX_FILES: int = 2000
DEFAULT_PACKAGE_MAX_BYTES: int = 512 * 1024 * 1024         # 512 MiB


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


def load_sandbox_config_file(file_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load a standalone sandbox config file (JSON or TOML).
    Accepts either a flat dict (``{"timeout_s": 60, ...}``) or a nested
    ``{"sandbox": {...}}`` table. Returns ``{}`` if the file does not exist.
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
class SandboxConfig:
    """Active resource limits and containment settings for CAD scene sandboxes."""

    timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S
    max_memory_mb: int = DEFAULT_SANDBOX_MAX_MEMORY_MB
    max_cpu_s: Optional[float] = DEFAULT_SANDBOX_MAX_CPU_S
    max_processes: int = DEFAULT_SANDBOX_MAX_PROCESSES
    strict: bool = DEFAULT_SANDBOX_STRICT
    cache_quota_bytes: int = DEFAULT_CACHE_QUOTA_BYTES
    cache_entry_max_bytes: int = DEFAULT_CACHE_ENTRY_MAX_BYTES
    ipc_max_header_bytes: int = DEFAULT_IPC_MAX_HEADER_BYTES
    ipc_max_payload_bytes: int = DEFAULT_IPC_MAX_PAYLOAD_BYTES
    package_max_files: int = DEFAULT_PACKAGE_MAX_FILES
    package_max_bytes: int = DEFAULT_PACKAGE_MAX_BYTES

    def copy(self) -> SandboxConfig:
        return SandboxConfig(**self.__dict__)

    def apply_mapping(self, data: Mapping[str, Any]) -> None:
        """Apply values from a host-owned sandbox config dict."""
        if not isinstance(data, Mapping):
            return
        if data.get("timeout_s") is not None:
            self.timeout_s = max(0.5, float(data["timeout_s"]))
        if data.get("max_memory_mb") is not None:
            self.max_memory_mb = max(0, int(data["max_memory_mb"]))
        if "max_cpu_s" in data:
            v = data["max_cpu_s"]
            self.max_cpu_s = None if (v is None or float(v) <= 0) else float(v)
        if data.get("max_processes") is not None:
            self.max_processes = max(1, int(data["max_processes"]))
        if "strict" in data:
            b = _parse_bool(data["strict"])
            if b is not None:
                self.strict = b
        if data.get("cache_quota_mb") is not None:
            self.cache_quota_bytes = max(1, int(float(data["cache_quota_mb"]) * 1024 * 1024))
        elif data.get("cache_quota_bytes") is not None:
            self.cache_quota_bytes = max(1, int(data["cache_quota_bytes"]))

    def apply_env(self) -> None:
        """Apply ``CAD_SANDBOX_*`` environment variable overrides."""
        if os.environ.get("CAD_SANDBOX_TIMEOUT_S"):
            try:
                self.timeout_s = max(0.5, float(os.environ["CAD_SANDBOX_TIMEOUT_S"]))
            except ValueError:
                pass
        if os.environ.get("CAD_SANDBOX_MAX_MEMORY_MB"):
            try:
                self.max_memory_mb = max(0, int(os.environ["CAD_SANDBOX_MAX_MEMORY_MB"]))
            except ValueError:
                pass
        if os.environ.get("CAD_SANDBOX_MAX_CPU_S"):
            try:
                val = float(os.environ["CAD_SANDBOX_MAX_CPU_S"])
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
    max_cpu_s: Optional[float] = None,
    max_processes: Optional[int] = None,
    strict: Optional[bool] = None,
) -> SandboxConfig:
    """Update the project-wide ``SandboxConfig`` from host app-data, explicit file, and/or overrides."""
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
        _ACTIVE_SANDBOX_CONFIG.timeout_s = max(0.5, float(timeout_s))
    if max_memory_mb is not None:
        _ACTIVE_SANDBOX_CONFIG.max_memory_mb = max(0, int(max_memory_mb))
    if max_cpu_s is not None:
        _ACTIVE_SANDBOX_CONFIG.max_cpu_s = None if float(max_cpu_s) <= 0 else float(max_cpu_s)
    if max_processes is not None:
        _ACTIVE_SANDBOX_CONFIG.max_processes = max(1, int(max_processes))
    if strict is not None:
        _ACTIVE_SANDBOX_CONFIG.strict = bool(strict)
    return get_sandbox_config()


def reset_sandbox_config() -> SandboxConfig:
    """Reset the active ``SandboxConfig`` back to built-in defaults."""
    global _ACTIVE_SANDBOX_CONFIG
    _ACTIVE_SANDBOX_CONFIG = SandboxConfig()
    return get_sandbox_config()


def add_sandbox_cli_args(parser: Any) -> None:
    """Register shared sandbox containment & resource-limit CLI flags on an argparse parser."""
    parser.add_argument(
        "--sandbox-config",
        dest="sandbox_config",
        type=str,
        default=None,
        help=f"Path to a host-owned sandbox config file (JSON/TOML; default global: {CADPaths.sandbox_config_path()}).",
    )
    parser.add_argument(
        "--sandbox-strict",
        dest="sandbox_strict",
        action="store_true",
        default=False,
        help="Strict sandbox isolation: contain all temp/env/cache files inside .cad/tmp and mount project dirs read-only.",
    )
    parser.add_argument(
        "--sandbox-timeout",
        dest="sandbox_timeout",
        type=float,
        default=None,
        help=f"Wall-clock timeout in seconds for sandboxed scene evaluation (default: {DEFAULT_SANDBOX_TIMEOUT_S:g}s).",
    )
    parser.add_argument(
        "--sandbox-max-memory",
        dest="sandbox_max_memory",
        type=int,
        default=None,
        help=f"Maximum worker memory in MiB (0 = unlimited; default: {DEFAULT_SANDBOX_MAX_MEMORY_MB} MiB).",
    )
    parser.add_argument(
        "--sandbox-max-cpu",
        dest="sandbox_max_cpu",
        type=float,
        default=None,
        help="Maximum worker CPU time in seconds (default: unlimited beyond wall-clock timeout).",
    )
    parser.add_argument(
        "--unsafe-no-sandbox",
        dest="unsafe_no_sandbox",
        action="store_true",
        default=False,
        help="Disable OS-level scene sandboxing (UNSAFE: runs scene code directly in-process).",
    )


def apply_sandbox_cli_args(
    args: Any,
    *,
    sandbox_config_file: Optional[Union[str, Path]] = None,
) -> SandboxConfig:
    """
    Resolve host-owned global app-data config + explicit ``--sandbox-config`` + env vars
    + CLI flags and activate sandbox mode & limits. Never reads project/workspace configs.
    """
    from cad.scene.loader import set_sandbox_mode, set_sandbox_strict

    explicit_file = sandbox_config_file or getattr(args, "sandbox_config", None)

    reset_sandbox_config()
    cfg = configure_sandbox(
        load_global=True,
        config_file=explicit_file,
        timeout_s=getattr(args, "sandbox_timeout", None),
        max_memory_mb=getattr(args, "sandbox_max_memory", None),
        max_cpu_s=getattr(args, "sandbox_max_cpu", None),
        strict=True if getattr(args, "sandbox_strict", False) else None,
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
    return cfg


__all__ = [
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
    "SandboxConfig",
    "load_sandbox_config_file",
    "get_sandbox_config",
    "configure_sandbox",
    "reset_sandbox_config",
    "add_sandbox_cli_args",
    "apply_sandbox_cli_args",
]
