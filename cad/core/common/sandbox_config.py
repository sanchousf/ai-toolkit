"""
Centralized, project-wide sandbox limits and runtime configuration.

Provides:
- Canonical default constants for timeouts, memory/CPU/process caps, IPC framing,
  geometry cache quotas, and ``.cadpkg`` archive safety limits.
- ``SandboxConfig`` dataclass with layered resolution:
  1. Built-in defaults
  2. External workspace config (``sandbox`` section in ``.cadrc`` / ``cad.config.json`` / ``pyproject.toml``)
  3. Environment variables (``CAD_SANDBOX_*``, ``CAD_UNSAFE_NO_SANDBOX``)
  4. Explicit CLI arguments (``--sandbox-timeout``, ``--sandbox-max-memory``,
     ``--sandbox-max-cpu``, ``--sandbox-strict``, ``--unsafe-no-sandbox``)
- Shared ``add_sandbox_cli_args(parser)`` and ``apply_sandbox_cli_args(args, workspace_cfg)``
  helpers used consistently across ``cad-view``, ``cad-save``, and ``cad-check``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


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
        """Apply values from a ``sandbox`` config dict (e.g. ``cad.config.json`` or ``.cadrc``)."""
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
    timeout_s: Optional[float] = None,
    max_memory_mb: Optional[int] = None,
    max_cpu_s: Optional[float] = None,
    max_processes: Optional[int] = None,
    strict: Optional[bool] = None,
    workspace_cfg: Optional[Mapping[str, Any]] = None,
) -> SandboxConfig:
    """Update the project-wide ``SandboxConfig`` from workspace config and/or explicit overrides."""
    global _ACTIVE_SANDBOX_CONFIG
    if workspace_cfg is not None:
        sbx_section = workspace_cfg.get("sandbox")
        if isinstance(sbx_section, Mapping):
            _ACTIVE_SANDBOX_CONFIG.apply_mapping(sbx_section)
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
    config_dir: Optional[Any] = None,
    config_file: Optional[Any] = None,
    workspace_cfg: Optional[Mapping[str, Any]] = None,
) -> SandboxConfig:
    """
    Resolve external workspace config + env vars + CLI flags and activate sandbox mode & limits.
    """
    from cad.scene.loader import set_sandbox_mode, set_sandbox_strict

    ws_cfg = workspace_cfg
    if ws_cfg is None:
        try:
            from cad.core.config import load_workspace_config
            ws_cfg = load_workspace_config(
                config_dir=config_dir or getattr(args, "config_dir", None),
                config_file=config_file or getattr(args, "config", None),
            )
        except Exception:
            ws_cfg = {}

    reset_sandbox_config()
    cfg = configure_sandbox(
        workspace_cfg=ws_cfg,
        timeout_s=getattr(args, "sandbox_timeout", None),
        max_memory_mb=getattr(args, "sandbox_max_memory", None),
        max_cpu_s=getattr(args, "sandbox_max_cpu", None),
        strict=True if getattr(args, "sandbox_strict", False) else None,
    )

    unsafe_flag = bool(getattr(args, "unsafe_no_sandbox", False))
    sbx_section = ws_cfg.get("sandbox") if isinstance(ws_cfg, Mapping) else None
    ws_enabled = _parse_bool(sbx_section.get("enabled")) if isinstance(sbx_section, Mapping) else None
    sandbox_on = (not unsafe_flag) if ws_enabled is None else (ws_enabled and not unsafe_flag)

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
    "get_sandbox_config",
    "configure_sandbox",
    "reset_sandbox_config",
    "add_sandbox_cli_args",
    "apply_sandbox_cli_args",
]
