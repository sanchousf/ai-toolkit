"""
Linux OS-level sandbox backend using ``bubblewrap`` (``bwrap``) namespaces.

Provides kernel-enforced mount + network + PID + IPC namespace isolation
(blocks internet, ``127.0.0.1``, and unauthorized filesystem access).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .base import (
    SandboxBackend,
    SandboxPolicy,
    SandboxedProcess,
    build_minimal_env,
    collect_runtime_site_dirs,
)


class LinuxBubblewrapBackend(SandboxBackend):
    """Linux namespace sandbox backend powered by ``bubblewrap`` (``bwrap``)."""

    name: str = "linux_bwrap"
    _probe_cache: Dict[str, Tuple[bool, bool]] = {}

    @classmethod
    def _probe_bwrap(cls, bwrap_bin: str) -> Tuple[bool, bool]:
        """Probe whether ``bwrap`` can create namespaces (and ``--unshare-net``) on this host."""
        cached = cls._probe_cache.get(bwrap_bin)
        if cached is not None:
            return cached

        true_bin = shutil.which("true")
        probe_tail = [true_bin] if true_bin else [sys.executable, "-c", "pass"]

        def _try(extra_flags: Sequence[str]) -> bool:
            cmd = [
                bwrap_bin,
                "--die-with-parent",
                "--unshare-ipc",
                "--unshare-pid",
                "--unshare-uts",
                *extra_flags,
                "--ro-bind", "/", "/",
                "--proc", "/proc",
                "--dev", "/dev",
                "--tmpfs", "/tmp",
                "--",
                *probe_tail,
            ]
            try:
                res = subprocess.run(cmd, capture_output=True, timeout=3.0)
                return res.returncode == 0
            except Exception:
                return False

        if _try(["--unshare-net"]):
            result = (True, True)
        elif _try([]):
            result = (True, False)
        else:
            result = (False, False)

        cls._probe_cache[bwrap_bin] = result
        return result

    @classmethod
    def is_available(cls) -> bool:
        """Return True on Linux when ``bwrap`` is installed and allowed to create namespaces."""
        if not sys.platform.startswith("linux"):
            return False
        bwrap_bin = shutil.which("bwrap")
        if not bwrap_bin:
            return False
        ok, _net_ok = cls._probe_bwrap(bwrap_bin)
        return ok

    def spawn(
        self,
        cmd: Sequence[str],
        policy: SandboxPolicy,
        cwd: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> SandboxedProcess:
        """Launch the worker inside isolated Linux mount, PID, IPC, and network namespaces."""
        bwrap_bin = shutil.which("bwrap") or "bwrap"
        _ok, net_ns_ok = self._probe_bwrap(bwrap_bin)
        use_unshare_net = (not policy.allow_network) and net_ns_ok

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
        if use_unshare_net:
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
            *collect_runtime_site_dirs(cad_pkg_root),
            *(p.resolve() for p in policy.read_only_dirs),
            *(p.resolve() for p in policy.cache_ro_dirs),
            *(p.resolve() for p in policy.read_only_files),
        }
        ld_lib_path = os.environ.get("LD_LIBRARY_PATH")
        if ld_lib_path:
            for entry in ld_lib_path.split(":"):
                if entry.strip():
                    p_ld = Path(entry.strip()).resolve()
                    if p_ld.exists():
                        ro_mounts.add(p_ld)
        for p in ro_mounts:
            if p.exists():
                bwrap_cmd.extend(["--ro-bind", str(p), str(p)])

        rw_mounts = {*(p.resolve() for p in policy.read_write_dirs)}
        if policy.cache_rw_dir is not None:
            rw_mounts.add(policy.cache_rw_dir.resolve())
        if policy.scratch_dir is not None:
            rw_mounts.add(policy.scratch_dir.resolve())
        cwd_res: Optional[Path] = None
        if cwd is not None:
            cwd_res = cwd.resolve()
            if cwd_res not in ro_mounts and cwd_res not in rw_mounts:
                ro_mounts.add(cwd_res)
                if cwd_res.exists():
                    bwrap_cmd.extend(["--ro-bind", str(cwd_res), str(cwd_res)])
        for p in rw_mounts:
            p.mkdir(parents=True, exist_ok=True)
            bwrap_cmd.extend(["--bind", str(p), str(p)])
        if cwd_res is not None and cwd_res.exists():
            bwrap_cmd.extend(["--chdir", str(cwd_res)])

        bwrap_cmd.append("--")
        bwrap_cmd.extend(list(cmd))

        extra_env = dict(env or {})
        if ld_lib_path and "LD_LIBRARY_PATH" not in extra_env:
            extra_env["LD_LIBRARY_PATH"] = ld_lib_path

        worker_env = build_minimal_env(
            extra_env,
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
            cwd=str(cwd_res) if cwd_res else None,
            env=worker_env,
        )
        warn: Optional[str] = None
        if policy.allow_network:
            warn = (
                "Reduced Safety Mode: Internet access was enabled for this scene. "
                "Avoid opening untrusted scenes in this mode."
            )
        elif not net_ns_ok:
            warn = (
                "Reduced Safety Mode: Linux network namespace isolation (--unshare-net) was blocked "
                "by the OS/AppArmor; filesystem & PID isolation remain active and Python network access is still blocked."
            )
        return SandboxedProcess(popen, backend_name=self.name, isolation_warning=warn)


__all__ = ["LinuxBubblewrapBackend"]
