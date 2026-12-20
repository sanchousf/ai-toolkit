"""
Abstract OS sandbox backend interface and ``SandboxPolicy`` definition.
"""

from __future__ import annotations

import os
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class SandboxPolicy:
    """Containment policy enforced on an isolated scene worker process."""

    tier: str = "untrusted_py"  # "untrusted_py" | "static_asset" | "package" | "trusted_project"
    read_only_dirs: Tuple[Path, ...] = field(default_factory=tuple)
    read_only_files: Tuple[Path, ...] = field(default_factory=tuple)
    read_write_dirs: Tuple[Path, ...] = field(default_factory=tuple)
    allow_network: bool = False
    allow_subprocesses: bool = False
    max_memory_mb: int = 2048
    timeout_s: float = 120.0
    max_processes: int = 1
    project_root: Optional[Path] = None
    cache_ro_dirs: Tuple[Path, ...] = field(default_factory=tuple)
    cache_rw_dir: Optional[Path] = None

    def to_worker_dict(self) -> Dict[str, object]:
        return {
            "tier": self.tier,
            "read_only_dirs": [str(p.resolve()) for p in self.read_only_dirs],
            "read_only_files": [str(p.resolve()) for p in self.read_only_files],
            "read_write_dirs": [str(p.resolve()) for p in self.read_write_dirs],
            "allow_network": bool(self.allow_network),
            "allow_subprocesses": bool(self.allow_subprocesses),
            "project_root": str(self.project_root.resolve()) if self.project_root else None,
            "cache_ro_dirs": [str(p.resolve()) for p in self.cache_ro_dirs],
            "cache_rw_dir": str(self.cache_rw_dir.resolve()) if self.cache_rw_dir else None,
        }


def build_minimal_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """
    Construct a stripped environment for the worker process.
    Excludes user tokens, cloud credentials, HOME/USERPROFILE secrets, etc.
    """
    env: Dict[str, str] = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
        "CAD_SANDBOX_WORKER": "1",
    }
    # Preserve minimal OS/runtime variables required for Python & DLL loading on Windows/POSIX
    for key in (
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "PROGRAMDATA",
        "COMSPEC",
        "PATH",
        "PATHEXT",
        "OS",
        "NUMBER_OF_PROCESSORS",
    ):
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    if extra:
        env.update(extra)
    return env


class SandboxedProcess:
    """Wrapper around a launched worker ``subprocess.Popen`` plus OS cleanup hooks."""

    def __init__(
        self,
        popen: subprocess.Popen,
        backend_name: str = "process",
        cleanup_fn: Optional[object] = None,
    ) -> None:
        self.popen = popen
        self.backend_name = backend_name
        self._cleanup_fn = cleanup_fn

    @property
    def stdin(self):
        return self.popen.stdin

    @property
    def stdout(self):
        return self.popen.stdout

    @property
    def stderr(self):
        return self.popen.stderr

    def poll(self) -> Optional[int]:
        return self.popen.poll()

    def terminate(self) -> None:
        try:
            if self.popen.poll() is None:
                self.popen.terminate()
                try:
                    self.popen.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self.popen.kill()
                    self.popen.wait(timeout=2.0)
        except Exception:
            pass
        finally:
            self.cleanup()

    def kill(self) -> None:
        try:
            if self.popen.poll() is None:
                self.popen.kill()
                self.popen.wait(timeout=2.0)
        except Exception:
            pass
        finally:
            self.cleanup()

    def cleanup(self) -> None:
        fn = self._cleanup_fn
        self._cleanup_fn = None
        if callable(fn):
            try:
                fn()
            except Exception:
                pass


class SandboxBackend(ABC):
    """Abstract interface for platform-specific OS sandbox backends."""

    name: str = "base"

    @classmethod
    @abstractmethod
    def is_available(cls) -> bool:
        """Return True if this backend can be used on the current OS/environment."""
        ...

    @abstractmethod
    def spawn(
        self,
        cmd: Sequence[str],
        policy: SandboxPolicy,
        cwd: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> SandboxedProcess:
        """Spawn the worker command under OS-level containment."""
        ...


class ProcessFallbackBackend(SandboxBackend):
    """
    Fallback process-isolation backend using stripped env + Python ``-I`` + audit hooks.
    Used when no stronger OS sandbox backend is available on the host.
    """

    name: str = "process_fallback"

    @classmethod
    def is_available(cls) -> bool:
        return True

    def spawn(
        self,
        cmd: Sequence[str],
        policy: SandboxPolicy,
        cwd: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> SandboxedProcess:
        worker_env = build_minimal_env(env)
        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        popen = subprocess.Popen(
            list(cmd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd) if cwd else None,
            env=worker_env,
            creationflags=creationflags,
        )
        return SandboxedProcess(popen, backend_name=self.name)


__all__ = [
    "SandboxPolicy",
    "SandboxedProcess",
    "SandboxBackend",
    "ProcessFallbackBackend",
    "build_minimal_env",
]
