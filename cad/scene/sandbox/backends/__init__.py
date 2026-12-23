"""OS-level sandbox backends registry and auto-selection."""

from __future__ import annotations

import sys
from typing import Optional

from .base import (
    ProcessFallbackBackend,
    SandboxBackend,
    SandboxPolicy,
    SandboxedProcess,
    build_minimal_env,
    emit_sandbox_warning,
)


def get_default_backend() -> SandboxBackend:
    """Return the strongest available OS sandbox backend for the current platform."""
    if sys.platform == "win32":
        try:
            from .windows import WindowsSandboxBackend
            if WindowsSandboxBackend.is_available():
                return WindowsSandboxBackend()
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        try:
            from .linux import LinuxBubblewrapBackend
            if LinuxBubblewrapBackend.is_available():
                return LinuxBubblewrapBackend()
        except Exception:
            pass
    elif sys.platform == "darwin":
        try:
            from .macos import MacOSSandboxBackend
            if MacOSSandboxBackend.is_available():
                return MacOSSandboxBackend()
        except Exception:
            pass
    return ProcessFallbackBackend()


__all__ = [
    "SandboxPolicy",
    "SandboxedProcess",
    "SandboxBackend",
    "ProcessFallbackBackend",
    "build_minimal_env",
    "emit_sandbox_warning",
    "get_default_backend",
]
