"""
Abstract OS sandbox backend interface and ``SandboxPolicy`` definition.
"""

from __future__ import annotations

import os
import site
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from cad.core.common.sandbox_config import compute_cpu_thread_limit, get_sandbox_config


@dataclass
class SandboxPolicy:
    """Containment policy enforced on an isolated scene worker process."""

    tier: str = "untrusted_py"  # "untrusted_py" | "static_asset" | "package" | "trusted_project"
    read_only_dirs: Tuple[Path, ...] = field(default_factory=tuple)
    read_only_files: Tuple[Path, ...] = field(default_factory=tuple)
    read_write_dirs: Tuple[Path, ...] = field(default_factory=tuple)
    allow_network: bool = False
    allow_subprocesses: bool = False
    max_memory_mb: Optional[int] = None
    timeout_s: Optional[float] = None
    max_cpu_percent: Optional[float] = None
    max_cpu_count: Optional[int] = None
    max_cpu_s: Optional[float] = None
    max_processes: Optional[int] = None
    project_root: Optional[Path] = None
    cache_ro_dirs: Tuple[Path, ...] = field(default_factory=tuple)
    cache_rw_dir: Optional[Path] = None
    strict: Optional[bool] = None
    scratch_dir: Optional[Path] = None

    def __post_init__(self) -> None:
        cfg = get_sandbox_config()
        if self.strict is None:
            self.strict = cfg.strict
        resolved = cfg.resolve_for(tier=self.tier, strict=self.strict)
        if self.max_memory_mb is None:
            self.max_memory_mb = resolved.max_memory_mb
        if self.timeout_s is None:
            self.timeout_s = resolved.timeout_s
        elif self.timeout_s <= 0:
            self.timeout_s = None
        if self.max_cpu_percent is None:
            self.max_cpu_percent = resolved.max_cpu_percent
        if self.max_cpu_count is None:
            self.max_cpu_count = resolved.max_cpu_count
        if self.max_cpu_s is None:
            self.max_cpu_s = resolved.max_cpu_s
        if self.max_processes is None:
            self.max_processes = resolved.max_processes

    def to_worker_dict(self) -> Dict[str, object]:
        """Serialize this sandbox policy into a JSON-safe dictionary for the worker process."""
        return {
            "tier": self.tier,
            "read_only_dirs": [str(p.resolve()) for p in self.read_only_dirs],
            "read_only_files": [str(p.resolve()) for p in self.read_only_files],
            "read_write_dirs": [str(p.resolve()) for p in self.read_write_dirs],
            "allow_network": bool(self.allow_network),
            "allow_subprocesses": bool(self.allow_subprocesses),
            "max_cpu_percent": self.max_cpu_percent,
            "max_cpu_count": self.max_cpu_count,
            "max_cpu_s": self.max_cpu_s,
            "project_root": str(self.project_root.resolve()) if self.project_root else None,
            "cache_ro_dirs": [str(p.resolve()) for p in self.cache_ro_dirs],
            "cache_rw_dir": str(self.cache_rw_dir.resolve()) if self.cache_rw_dir else None,
            "strict": bool(self.strict),
            "scratch_dir": str(self.scratch_dir.resolve()) if self.scratch_dir else None,
        }


def collect_runtime_site_dirs(cad_pkg_dir: Path) -> List[Path]:
    """
    Return existing Python ``site-packages`` / ``dist-packages`` directories
    required to import ``cad`` and its installed dependencies inside an isolated
    worker (covering venvs, ``pip install --user``, and Microsoft Store Python's
    ``LocalCache\\local-packages\\Python3xx\\site-packages``).
    """
    candidates: List[Path] = []
    parent = cad_pkg_dir.resolve().parent
    if parent.name.lower() in ("site-packages", "dist-packages") and parent.is_dir():
        candidates.append(parent)
    try:
        for sp in site.getsitepackages():
            p = Path(sp)
            if p.is_dir():
                candidates.append(p)
    except Exception:
        pass
    try:
        us = site.getusersitepackages()
        if us:
            p = Path(us)
            if p.is_dir():
                candidates.append(p)
    except Exception:
        pass

    result: List[Path] = []
    seen: set[str] = set()
    for p in candidates:
        try:
            res = p.resolve()
        except OSError:
            res = p
        key = os.path.normcase(str(res))
        if key not in seen:
            seen.add(key)
            result.append(res)
    return result


def build_minimal_env(
    extra: Optional[Dict[str, str]] = None,
    *,
    strict: bool = False,
    scratch_dir: Optional[Path] = None,
    max_cpu_percent: Optional[float] = None,
    max_cpu_count: Optional[int] = None,
) -> Dict[str, str]:
    """
    Construct a stripped environment for the worker process.
    Excludes user tokens, cloud credentials, HOME/USERPROFILE secrets, etc.

    When ``strict=True`` and ``scratch_dir`` is provided, redirects ``TEMP``, ``TMP``,
    ``PROGRAMDATA``, ``LOCALAPPDATA``, ``APPDATA``, ``USERPROFILE``, and ``HOME``
    inside ``scratch_dir`` so native DLLs and C++ libraries cannot touch host dirs.
    """
    env: Dict[str, str] = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
        "CAD_SANDBOX_WORKER": "1",
    }
    base_keys = (
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "COMSPEC",
        "PATH",
        "PATHEXT",
        "OS",
        "NUMBER_OF_PROCESSORS",
    )
    if not strict:
        base_keys = (*base_keys, "PROGRAMDATA")

    for key in base_keys:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val

    if scratch_dir is not None:
        sd = Path(scratch_dir).resolve()
        sd.mkdir(parents=True, exist_ok=True)
        sd_str = str(sd)
        env["TEMP"] = sd_str
        env["TMP"] = sd_str
        env["TMPDIR"] = sd_str
        if strict:
            env["PROGRAMDATA"] = sd_str
            env["LOCALAPPDATA"] = sd_str
            env["APPDATA"] = sd_str
            env["USERPROFILE"] = sd_str
            env["HOME"] = sd_str
            env["CAD_SANDBOX_STRICT"] = "1"

    thread_limit = compute_cpu_thread_limit(max_cpu_percent, max_cpu_count=max_cpu_count)
    if thread_limit is not None:
        t_str = str(thread_limit)
        env["OMP_NUM_THREADS"] = t_str
        env["OPENBLAS_NUM_THREADS"] = t_str
        env["MKL_NUM_THREADS"] = t_str
        env["VECLIB_MAXIMUM_THREADS"] = t_str
        env["NUMEXPR_NUM_THREADS"] = t_str
        env["CAD_SANDBOX_MAX_THREADS"] = t_str

    if extra:
        env.update(extra)
    return env


def emit_sandbox_warning(message: str) -> None:
    """Emit a visible sandbox isolation warning to stderr."""
    try:
        sys.stderr.write(f"[WARN] [Sandbox] {message}\n")
        sys.stderr.flush()
    except Exception:
        pass


class SandboxedProcess:
    """Wrapper around a launched worker ``subprocess.Popen`` plus OS cleanup hooks."""

    def __init__(
        self,
        popen: subprocess.Popen,
        backend_name: str = "process",
        cleanup_fn: Optional[object] = None,
        isolation_warning: Optional[str] = None,
    ) -> None:
        self.popen = popen
        self.backend_name = backend_name
        self._cleanup_fn = cleanup_fn
        self.isolation_warning = isolation_warning

    @property
    def stdin(self):
        """Standard input stream of the sandboxed worker process."""
        return self.popen.stdin

    @property
    def stdout(self):
        """Standard output stream of the sandboxed worker process."""
        return self.popen.stdout

    @property
    def stderr(self):
        """Standard error stream of the sandboxed worker process."""
        return self.popen.stderr

    def poll(self) -> Optional[int]:
        """Return the worker's exit code if terminated, or ``None`` if still running."""
        return self.popen.poll()

    def _close_pipes(self) -> None:
        for stream in (self.popen.stdin, self.popen.stdout, self.popen.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    def terminate(self) -> None:
        """Gracefully terminate the worker process (falling back to kill) and run cleanup hooks."""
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
            self._close_pipes()

    def kill(self) -> None:
        """Force-kill the worker process and run cleanup hooks."""
        try:
            if self.popen.poll() is None:
                self.popen.kill()
                try:
                    self.popen.wait(timeout=2.0)
                except Exception:
                    pass
        except Exception:
            pass
        finally:
            self.cleanup()
            self._close_pipes()

    def cleanup(self) -> None:
        """Invoke and clear any OS resource cleanup callback attached to this process."""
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
        """Return True (the process fallback backend is always available)."""
        return True

    def spawn(
        self,
        cmd: Sequence[str],
        policy: SandboxPolicy,
        cwd: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> SandboxedProcess:
        """Launch the worker using stripped environment isolation without an OS container."""
        worker_env = build_minimal_env(
            env,
            strict=bool(policy.strict),
            scratch_dir=policy.scratch_dir,
            max_cpu_percent=policy.max_cpu_percent,
            max_cpu_count=policy.max_cpu_count,
        )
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
        if sys.platform.startswith("linux"):
            warn = (
                "Reduced Safety Mode: Full system isolation isn't installed on this computer. "
                "Avoid opening downloaded or untrusted scenes. "
                "To fix: install 'bubblewrap' (bwrap) using your package manager and restart."
            )
        elif sys.platform == "darwin":
            warn = (
                "Reduced Safety Mode: Full macOS isolation ('sandbox-exec') was not found. "
                "Avoid opening downloaded or untrusted scenes."
            )
        else:
            warn = (
                "Reduced Safety Mode: Full system isolation isn't supported on this operating system. "
                "Avoid opening downloaded or untrusted scenes."
            )
        return SandboxedProcess(popen, backend_name=self.name, isolation_warning=warn)


__all__ = [
    "SandboxPolicy",
    "SandboxedProcess",
    "SandboxBackend",
    "ProcessFallbackBackend",
    "build_minimal_env",
    "collect_runtime_site_dirs",
]
