"""
Linux OS-level sandbox backend using ``bubblewrap`` (``bwrap``) namespaces.

Provides kernel-enforced mount + network + PID + IPC namespace isolation
(blocks internet, ``127.0.0.1``, and unauthorized filesystem access).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .base import SandboxBackend, SandboxPolicy, SandboxedProcess, build_minimal_env


class LinuxBubblewrapBackend(SandboxBackend):
    """Linux namespace sandbox backend powered by ``bubblewrap`` (``bwrap``)."""

    name: str = "linux_bwrap"

    @classmethod
    def is_available(cls) -> bool:
        """Return True on Linux when the ``bwrap`` (bubblewrap) executable is on ``PATH``."""
        return sys.platform.startswith("linux") and shutil.which("bwrap") is not None

    def spawn(
        self,
        cmd: Sequence[str],
        policy: SandboxPolicy,
        cwd: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> SandboxedProcess:
        """Launch the worker inside isolated Linux mount, PID, IPC, and network namespaces."""
        bwrap_cmd: List[str] = [
            "bwrap",
            "--die-with-parent",
            "--new-session",
            "--unshare-ipc",
            "--unshare-pid",
            "--unshare-uts",
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
        ]
        if not policy.allow_network:
            bwrap_cmd.append("--unshare-net")

        # Standard read-only OS runtime mounts
        for sys_dir in ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc/alternatives"):
            if Path(sys_dir).exists():
                bwrap_cmd.extend(["--ro-bind", sys_dir, sys_dir])

        # Python runtime & cad package
        cad_pkg_root = Path(__file__).resolve().parent.parent.parent.parent
        ro_mounts = {
            Path(sys.prefix).resolve(),
            Path(sys.base_prefix).resolve(),
            cad_pkg_root,
            *(p.resolve() for p in policy.read_only_dirs),
            *(p.resolve() for p in policy.cache_ro_dirs),
            *(p.resolve() for p in policy.read_only_files),
        }
        for p in ro_mounts:
            if p.exists():
                bwrap_cmd.extend(["--ro-bind", str(p), str(p)])

        rw_mounts = {*(p.resolve() for p in policy.read_write_dirs)}
        if policy.cache_rw_dir is not None:
            rw_mounts.add(policy.cache_rw_dir.resolve())
        if policy.scratch_dir is not None:
            rw_mounts.add(policy.scratch_dir.resolve())
        if cwd is not None:
            cwd_res = cwd.resolve()
            if cwd_res not in ro_mounts and cwd_res not in rw_mounts:
                ro_mounts.add(cwd_res)
                if cwd_res.exists():
                    bwrap_cmd.extend(["--ro-bind", str(cwd_res), str(cwd_res)])
        for p in rw_mounts:
            p.mkdir(parents=True, exist_ok=True)
            bwrap_cmd.extend(["--bind", str(p), str(p)])

        bwrap_cmd.append("--")
        bwrap_cmd.extend(list(cmd))

        worker_env = build_minimal_env(
            env,
            strict=bool(policy.strict),
            scratch_dir=policy.scratch_dir,
            max_cpu_percent=policy.max_cpu_percent,
            max_cpu_count=policy.max_cpu_count,
        )
        popen = subprocess.Popen(
            bwrap_cmd,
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


__all__ = ["LinuxBubblewrapBackend"]
