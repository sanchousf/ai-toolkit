"""
macOS OS-level sandbox backend using Seatbelt (``sandbox-exec``).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .base import SandboxBackend, SandboxPolicy, SandboxedProcess, build_minimal_env


def _escape_sbpl(path: Path) -> str:
    return str(path.resolve()).replace("\\", "\\\\").replace('"', '\\"')


def _build_seatbelt_profile(policy: SandboxPolicy) -> str:
    cad_pkg_root = Path(__file__).resolve().parent.parent.parent.parent
    lines: List[str] = [
        "(version 1)",
        "(deny default)",
        "(allow process-fork)" if policy.allow_subprocesses else "(deny process-fork)",
        "(allow process-exec)",
        "(allow sysctl-read)",
        "(allow mach-lookup)",
        "(allow file-read-metadata)",
        '(allow file-read* (subpath "/System") (subpath "/usr") (subpath "/Library") (subpath "/private/var/db"))',
    ]
    if policy.allow_network:
        lines.append("(allow network*)")
    else:
        lines.append("(deny network*)")

    ro_paths = [
        Path(sys.prefix),
        Path(sys.base_prefix),
        cad_pkg_root,
        *policy.read_only_dirs,
        *policy.cache_ro_dirs,
    ]
    for p in ro_paths:
        if p.exists():
            lines.append(f'(allow file-read* (subpath "{_escape_sbpl(p)}"))')
    for f in policy.read_only_files:
        if f.exists():
            lines.append(f'(allow file-read* (literal "{_escape_sbpl(f)}"))')

    rw_paths = list(policy.read_write_dirs)
    if policy.cache_rw_dir is not None:
        rw_paths.append(policy.cache_rw_dir)
    for p in rw_paths:
        p.mkdir(parents=True, exist_ok=True)
        lines.append(f'(allow file-read* file-write* (subpath "{_escape_sbpl(p)}"))')

    return "\n".join(lines)


class MacOSSandboxBackend(SandboxBackend):
    """macOS Seatbelt sandbox backend using ``sandbox-exec``."""

    name: str = "macos_seatbelt"

    @classmethod
    def is_available(cls) -> bool:
        """Return True on macOS when ``sandbox-exec`` is available."""
        return sys.platform == "darwin" and shutil.which("sandbox-exec") is not None

    def spawn(
        self,
        cmd: Sequence[str],
        policy: SandboxPolicy,
        cwd: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> SandboxedProcess:
        """Launch the worker under a generated macOS Seatbelt (SBPL) sandbox profile."""
        profile = _build_seatbelt_profile(policy)
        full_cmd = ["sandbox-exec", "-p", profile, *list(cmd)]
        worker_env = build_minimal_env(
            env,
            strict=bool(policy.strict),
            scratch_dir=policy.scratch_dir,
            max_cpu_percent=policy.max_cpu_percent,
            max_cpu_count=policy.max_cpu_count,
        )
        popen = subprocess.Popen(
            full_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd) if cwd else None,
            env=worker_env,
        )
        warn = (
            "Reduced Safety Mode: Internet access was enabled for this scene. "
            "Avoid opening untrusted scenes in this mode."
            if policy.allow_network
            else None
        )
        return SandboxedProcess(popen, backend_name=self.name, isolation_warning=warn)


__all__ = ["MacOSSandboxBackend"]
