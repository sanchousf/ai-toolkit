"""
Host-side ``SceneSandboxRunner`` managing isolated worker lifecycles and IPC.
"""

from __future__ import annotations

import os
import shutil
import site
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from cad.core.common.paths import CADPaths
from cad.core.geometry.object import MeshObject
from cad.scene.base import get_scene_progress_callback
from cad.scene.ui import SceneUI
from .backends import (
    SandboxBackend,
    SandboxPolicy,
    SandboxedProcess,
    emit_sandbox_warning,
    get_default_backend,
)
from .backends.base import collect_runtime_site_dirs
from .protocol import apply_model_delta, deserialize_model, recv_frame, send_frame


_CAD_ROOT_PARENT = Path(__file__).resolve().parent.parent.parent.parent
_WORKER_SCRIPT = Path(__file__).resolve().parent / "worker.py"


def _is_pid_alive(pid: int) -> bool:
    """Return True if a process with ``pid`` is currently running on the host."""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if sys.platform == "win32":
        import ctypes
        import ctypes.wintypes as wt
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            code = wt.DWORD()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return int(code.value) == STILL_ACTIVE
            return False
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def cleanup_stale_tmp_dirs(tmp_root: Path) -> int:
    """
    Sweep stale ``run_<pid>_*`` leftover directories inside ``.cad/tmp/`` whose
    owning host PID is no longer alive. Returns the number of directories removed.

    Args:
        tmp_root: Root ``.cad/tmp`` directory to prune stale sandbox run directories from.
    """
    removed = 0
    if not tmp_root.is_dir():
        return 0
    for child in list(tmp_root.iterdir()):
        if not child.is_dir() or not child.name.startswith(CADPaths.SANDBOX_RUN_PREFIX):
            continue
        parts = child.name.split("_", 2)
        if len(parts) < 3:
            continue
        try:
            owner_pid = int(parts[1])
        except ValueError:
            continue
        if not _is_pid_alive(owner_pid):
            try:
                shutil.rmtree(child, ignore_errors=True)
                if not child.exists():
                    removed += 1
            except Exception:
                pass
    return removed


_WINDOWS_EXIT_HINTS: Dict[int, str] = {
    0xC0000017: "STATUS_NO_MEMORY (out of memory)",
    0xC0000005: "STATUS_ACCESS_VIOLATION (native crash or out-of-memory inside C/C++ extension)",
    0xC0000409: "STATUS_STACK_BUFFER_OVERRUN (native abort / std::bad_alloc)",
    0xC00000FD: "STATUS_STACK_OVERFLOW (native stack overflow)",
    0xC0000142: "STATUS_DLL_INIT_FAILED (DLL/environment initialization failed)",
    0xC0000135: "STATUS_DLL_NOT_FOUND (missing native DLL dependency)",
    0x00000003: "native abort()",
}

_POSIX_COMMON_SIGNAL_HINTS: Dict[int, str] = {
    4: "SIGILL (illegal instruction)",
    6: "SIGABRT (native abort / std::bad_alloc)",
    8: "SIGFPE (floating-point / arithmetic error in native code)",
    9: "SIGKILL (killed by OS — often out-of-memory or sandbox limit)",
    11: "SIGSEGV (segmentation fault — native crash or out-of-memory)",
    13: "SIGPIPE (broken pipe)",
    15: "SIGTERM (terminated externally)",
    24: "SIGXCPU (CPU time limit exceeded)",
    25: "SIGXFSZ (file size limit exceeded)",
}

_LINUX_SIGNAL_HINTS: Dict[int, str] = {
    **_POSIX_COMMON_SIGNAL_HINTS,
    7: "SIGBUS (bus error / invalid memory access)",
    31: "SIGSYS (disallowed system call blocked by sandbox)",
}

_MACOS_SIGNAL_HINTS: Dict[int, str] = {
    **_POSIX_COMMON_SIGNAL_HINTS,
    10: "SIGBUS (bus error / invalid memory access)",
    12: "SIGSYS (disallowed system call blocked by macOS sandbox)",
}

_POSIX_WRAPPER_EXIT_HINTS: Dict[int, str] = {
    126: "command invoked cannot execute inside sandbox",
    127: "command not found inside sandbox",
}

_WINDOWS_OOM_CODES = frozenset({0xC0000017, 0xC0000005, 0xC0000409, 0x00000003})
_POSIX_OOM_SIGNALS = frozenset({6, 9, 11})
_POSIX_CPU_SIGNALS = frozenset({24})


def _extract_posix_signal(returncode: int) -> Optional[int]:
    """Extract POSIX signal number from a negative ``returncode`` or ``128 + sig`` wrapper code."""
    if returncode < 0:
        return -returncode
    if 128 < returncode <= 192:
        return returncode - 128
    return None


def _format_worker_termination(
    err: BaseException,
    returncode: Optional[int],
    stderr_tail: str,
    policy: SandboxPolicy,
    *,
    platform_name: Optional[str] = None,
) -> str:
    """Build a human-readable diagnostic message when the sandbox worker dies unexpectedly."""
    plat = platform_name or sys.platform
    parts = [f"Sandbox worker terminated unexpectedly: {err}"]

    unsigned_rc: Optional[int] = None
    posix_sig: Optional[int] = None

    if returncode is not None:
        if plat == "win32":
            unsigned_rc = (returncode & 0xFFFFFFFF) if returncode < 0 else returncode
            rc_str = f"0x{unsigned_rc:08X}" if unsigned_rc >= 0x80000000 else str(returncode)
            hint = _WINDOWS_EXIT_HINTS.get(unsigned_rc)
        else:
            posix_sig = _extract_posix_signal(returncode)
            rc_str = str(returncode)
            sig_table = _MACOS_SIGNAL_HINTS if plat == "darwin" else _LINUX_SIGNAL_HINTS
            hint = sig_table.get(posix_sig) if posix_sig is not None else _POSIX_WRAPPER_EXIT_HINTS.get(returncode)

        if hint:
            parts.append(f"[exit code {rc_str}: {hint}]")
        else:
            parts.append(f"[exit code {rc_str}]")

    if stderr_tail:
        non_empty = [ln.strip() for ln in stderr_tail.splitlines() if ln.strip()]
        if non_empty:
            summary = " | ".join(non_empty[-4:])
            parts.append(f"({summary})")

    if posix_sig in _POSIX_CPU_SIGNALS:
        cpu_desc = f"{policy.max_cpu_s:g}s" if policy.max_cpu_s else "default"
        parts.append(
            f"The scene exceeded the sandbox CPU time limit ({cpu_desc}). "
            f"Try increasing --sandbox-max-cpu-time."
        )
    elif (
        (plat == "win32" and unsigned_rc in _WINDOWS_OOM_CODES)
        or (plat != "win32" and posix_sig in _POSIX_OOM_SIGNALS)
        or (not stderr_tail and isinstance(err, EOFError))
    ):
        mem_desc = f"{policy.max_memory_mb} MiB" if policy.max_memory_mb else "unlimited"
        parts.append(
            f"This often indicates the scene hit the sandbox memory limit ({mem_desc}) or crashed in native code. "
            f"Try increasing --sandbox-max-memory or --sandbox-timeout."
        )

    return " ".join(parts)


class SandboxSceneError(RuntimeError):
    """Raised when a sandboxed scene fails, violates policy, crashes, or times out."""

    def __init__(
        self,
        message: str,
        *,
        error_type: str = "RuntimeError",
        remote_traceback: str = "",
        stderr_output: str = "",
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.remote_traceback = remote_traceback
        self.stderr_output = stderr_output


class SceneSandboxRunner:
    """
    Manages a single isolated OS-sandboxed worker process for one CAD scene.
    """

    def __init__(
        self,
        policy: SandboxPolicy,
        backend: Optional[SandboxBackend] = None,
        ephemeral_dirs: Optional[Tuple[Path, ...]] = None,
    ) -> None:
        self.policy = policy
        self.backend = backend or get_default_backend()
        self._proc: Optional[SandboxedProcess] = None
        self._lock = threading.Lock()
        self._closed = False
        self._ephemeral_dirs: list[Path] = list(ephemeral_dirs or ())
        self._stderr_lines: list[str] = []
        self._stderr_thread: Optional[threading.Thread] = None

    @property
    def backend_name(self) -> str:
        """Identifier of the active OS sandbox backend (e.g. ``windows_appcontainer``, ``linux_bwrap``)."""
        return self._proc.backend_name if self._proc is not None else self.backend.name

    @property
    def isolation_warning(self) -> Optional[str]:
        """Plain-English warning if OS isolation was degraded or weakened, else ``None``."""
        return self._proc.isolation_warning if self._proc is not None else None

    def _ensure_ephemeral_cache(self) -> None:
        """Create an isolated temporary cache dir if none was provided in the policy."""
        if self.policy.cache_rw_dir is None:
            tmp_cache = Path(tempfile.mkdtemp(prefix=CADPaths.SANDBOX_CACHE_PREFIX))
            self.policy.cache_rw_dir = tmp_cache
            self._ephemeral_dirs.append(tmp_cache)

    def _resolve_tmp_base(self) -> Path:
        """Return the base ``.cad/tmp`` directory for strict-mode ephemeral session files."""
        if self.policy.strict:
            base = CADPaths.tmp_dir(self.policy.project_root)
            base.mkdir(parents=True, exist_ok=True)
            cleanup_stale_tmp_dirs(base)
            return base
        return Path(tempfile.gettempdir())

    def _start_worker(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if self.policy.strict:
            tmp_base = self._resolve_tmp_base()
            session_root = tmp_base / CADPaths.sandbox_run_dir_name(os.getpid(), uuid.uuid4().hex[:8])
            worker_cwd = session_root / CADPaths.SANDBOX_RUN_CWD_SUBDIR
            scratch_dir = session_root / CADPaths.SANDBOX_RUN_ENV_TMP_SUBDIR
            worker_cwd.mkdir(parents=True, exist_ok=True)
            scratch_dir.mkdir(parents=True, exist_ok=True)
            self.policy.scratch_dir = scratch_dir
            if self.policy.cache_rw_dir is None:
                cache_dir = session_root / CADPaths.CACHE_SUBDIR
                cache_dir.mkdir(parents=True, exist_ok=True)
                self.policy.cache_rw_dir = cache_dir
            self._ephemeral_dirs.append(session_root)
        else:
            self._ensure_ephemeral_cache()
            if self.policy.scratch_dir is None:
                scratch_dir = Path(tempfile.mkdtemp(prefix=CADPaths.SANDBOX_TMP_PREFIX))
                self.policy.scratch_dir = scratch_dir
                self._ephemeral_dirs.append(scratch_dir)
            if self.policy.tier == "trusted_project" and self.policy.project_root is not None:
                worker_cwd = self.policy.project_root
            else:
                worker_cwd = Path(tempfile.mkdtemp(prefix=CADPaths.SANDBOX_CWD_PREFIX))
                self._ephemeral_dirs.append(worker_cwd)
        cmd = [
            sys.executable,
            "-I",
            str(_WORKER_SCRIPT),
            "--cad-root",
            str(_CAD_ROOT_PARENT),
        ]
        # Pass host venv / user / Store Python site-packages so `python -I` inside the
        # isolated worker can import cad dependencies and whitelist them in the audit hook.
        base_prefix_norm = os.path.normcase(str(Path(sys.base_prefix).resolve()))
        user_site_norm: Optional[str] = None
        try:
            user_site = site.getusersitepackages()
            if user_site and Path(user_site).is_dir():
                user_site_res = str(Path(user_site).resolve())
                user_site_norm = os.path.normcase(user_site_res)
                cmd.extend(["--user-site", user_site_res])
        except Exception:
            pass
        for sp_path in collect_runtime_site_dirs(_CAD_ROOT_PARENT / "cad"):
            sp_norm = os.path.normcase(str(sp_path))
            in_base = sp_norm == base_prefix_norm or sp_norm.startswith(base_prefix_norm + os.sep)
            if not in_base and sp_norm != user_site_norm:
                cmd.extend(["--extra-site", str(sp_path)])
        self._proc = self.backend.spawn(cmd, policy=self.policy, cwd=worker_cwd)
        if self._proc.isolation_warning:
            emit_sandbox_warning(self._proc.isolation_warning)
        self._stderr_lines.clear()

        def _drain_stderr(stream) -> None:
            try:
                for raw in iter(stream.readline, b""):
                    line = raw.decode("utf-8", errors="replace").rstrip()
                    if len(self._stderr_lines) < 200:
                        self._stderr_lines.append(line)
            except Exception:
                pass

        if self._proc.stderr is not None:
            self._stderr_thread = threading.Thread(
                target=_drain_stderr,
                args=(self._proc.stderr,),
                name="SandboxWorkerStderr",
                daemon=True,
            )
            self._stderr_thread.start()

    def _request(
        self,
        payload: Dict[str, Any],
        timeout_s: Optional[float] = None,
        progress_cb: Optional[Callable[[Optional[float], Optional[str]], None]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Send a request frame and wait for the terminal response (forwarding progress frames)."""
        raw_timeout = timeout_s if timeout_s is not None else self.policy.timeout_s
        eff_timeout: Optional[float] = (
            None if (raw_timeout is None or float(raw_timeout) <= 0.0) else float(raw_timeout)
        )

        with self._lock:
            if self._closed:
                raise SandboxSceneError("Sandbox runner is already closed.")
            self._start_worker()
            proc = self._proc
            assert proc is not None and proc.stdin is not None and proc.stdout is not None

            result_box: Dict[str, Any] = {}
            exc_box: list[BaseException] = []
            # Capture the calling thread's bound progress callback before spawning
            # the IPC reader thread, since _PROGRESS_TLS is thread-local.
            eff_progress_cb = progress_cb if progress_cb is not None else get_scene_progress_callback()

            def _io_worker() -> None:
                try:
                    send_frame(proc.stdin, payload)
                    while True:
                        msg, bufs = recv_frame(proc.stdout)
                        mtype = msg.get("type")
                        if mtype == "progress":
                            p = msg.get("progress")
                            st = msg.get("stage")
                            if eff_progress_cb is not None:
                                try:
                                    eff_progress_cb(p, st)
                                except Exception:
                                    pass
                            continue
                        if mtype == "error":
                            raise SandboxSceneError(
                                str(msg.get("error", "Unknown sandbox error")),
                                error_type=str(msg.get("error_type", "RuntimeError")),
                                remote_traceback=str(msg.get("traceback", "")),
                                stderr_output="\n".join(self._stderr_lines[-20:]),
                            )
                        result_box["msg"] = msg
                        result_box["bufs"] = bufs
                        return
                except BaseException as exc:
                    exc_box.append(exc)

            t = threading.Thread(target=_io_worker, name="SandboxIPC", daemon=True)
            t.start()
            t.join(timeout=eff_timeout)

            if eff_timeout is not None and t.is_alive():
                # Hard kill hung/infinite-loop worker
                proc.kill()
                self._proc = None
                raise SandboxSceneError(
                    f"Scene execution timed out after {eff_timeout:.1f}s and was terminated. "
                    f"Try increasing --sandbox-timeout (or cache heavy parts with @memoize_geometry).",
                    error_type="TimeoutError",
                    stderr_output="\n".join(self._stderr_lines[-20:]),
                )

            if exc_box:
                err = exc_box[0]
                if isinstance(err, SandboxSceneError):
                    raise err
                rc: Optional[int] = None
                try:
                    rc = proc.poll()
                    if rc is None:
                        rc = proc.popen.wait(timeout=0.3)
                except Exception:
                    pass
                if self._stderr_thread is not None:
                    self._stderr_thread.join(timeout=0.5)
                stderr_tail = "\n".join(self._stderr_lines[-20:]).strip()
                msg_text = _format_worker_termination(err, rc, stderr_tail, self.policy)
                raise SandboxSceneError(
                    msg_text,
                    error_type=type(err).__name__,
                    stderr_output=stderr_tail,
                ) from err

            return result_box["msg"], result_box["bufs"]

    def init_scene(
        self,
        *,
        mode: str,
        scene_name: str = "Sandboxed Scene",
        code: Optional[str] = None,
        file_path: Optional[Path] = None,
        initial_params: Optional[Dict[str, Any]] = None,
        progress_cb: Optional[Callable[[Optional[float], Optional[str]], None]] = None,
    ) -> Dict[str, Any]:
        """
        Start the worker, load the scene, and return initial UI spec, params, and 3D model.

        Args:
            mode: Worker load mode (``"code"``, ``"file"``, or ``"asset"``).
            scene_name: Display name assigned to the sandboxed scene.
            code: Python scene source code string.
            file_path: Path to a scene file, asset file, or config file.
            initial_params: Optional dictionary of initial parameter overrides applied before first build.
            progress_cb: Optional callback receiving ``(progress, stage)`` updates during execution.
        """
        # Ensure worker & ephemeral scratch/cache dirs are created before serializing policy
        with self._lock:
            self._start_worker()
        payload: Dict[str, Any] = {
            "type": "init_scene",
            "mode": mode,
            "scene_name": scene_name,
            "policy": self.policy.to_worker_dict(),
        }
        if code is not None:
            payload["code"] = code
        if file_path is not None:
            payload["file_path"] = str(file_path.resolve())
        if self.policy.project_root is not None:
            payload["project_root"] = str(self.policy.project_root.resolve())
        if initial_params:
            payload["initial_params"] = dict(initial_params)

        msg, bufs = self._request(payload, progress_cb=progress_cb)
        ui_spec = SceneUI.validate_spec(msg.get("ui_spec") or {"version": 1, "controls": [], "params": {}, "actions": []})
        model = deserialize_model(msg.get("model"), bufs)
        self.last_ui_updates: Dict[str, Dict[str, Any]] = dict(msg.get("ui_updates") or {})
        self.last_ui_dirty: bool = False
        self.last_ui_spec: Optional[Dict[str, Any]] = ui_spec
        self.last_was_delta: bool = False
        return {
            "scene_name": str(msg.get("scene_name", scene_name)),
            "ui_spec": ui_spec,
            "ui_updates": dict(self.last_ui_updates),
            "params": dict(msg.get("params") or {}),
            "is_animated": bool(msg.get("is_animated", False)),
            "model": model,
        }

    def _capture_ui_delta(self, msg: Dict[str, Any]) -> None:
        self.last_ui_updates = dict(msg.get("ui_updates") or {})
        self.last_ui_dirty = bool(msg.get("ui_dirty", False))
        raw_spec = msg.get("ui_spec")
        if self.last_ui_dirty and isinstance(raw_spec, dict):
            self.last_ui_spec = SceneUI.validate_spec(raw_spec)
        else:
            self.last_ui_spec = None

    def _resolve_model_update(
        self,
        msg: Dict[str, Any],
        bufs: Dict[str, Any],
        existing_model: Optional[MeshObject],
    ) -> Optional[MeshObject]:
        delta = msg.get("delta")
        if delta is not None and existing_model is not None:
            if apply_model_delta(existing_model, delta):
                self.last_was_delta = True
                return existing_model
        self.last_was_delta = False
        if msg.get("model") is not None:
            return deserialize_model(msg.get("model"), bufs)
        return None

    def set_params(
        self,
        params: Dict[str, Any],
        rebuild: bool = True,
        progress_cb: Optional[Callable[[Optional[float], Optional[str]], None]] = None,
        existing_model: Optional[MeshObject] = None,
    ) -> Tuple[Dict[str, Any], Optional[MeshObject], bool]:
        """
        Apply parameter updates in the worker and optionally rebuild and return the 3D model.

        Args:
            params: Dictionary mapping parameter keys to values.
            rebuild: Whether to call ``construct_model()`` after applying the change.
            progress_cb: Optional callback receiving ``(progress, stage)`` updates during execution.
            existing_model: Optional host-side model to update in-place when the worker returns a delta.
        """
        msg, bufs = self._request(
            {"type": "set_params", "params": dict(params), "rebuild": bool(rebuild)},
            progress_cb=progress_cb,
        )
        self._capture_ui_delta(msg)
        model = self._resolve_model_update(msg, bufs, existing_model) if msg.get("rebuilt") else None
        return dict(msg.get("params") or {}), model, bool(msg.get("is_animated", False))

    def invoke_action(
        self,
        action_key: str,
        *,
        rebuild: bool = True,
        progress_cb: Optional[Callable[[Optional[float], Optional[str]], None]] = None,
        existing_model: Optional[MeshObject] = None,
    ) -> Tuple[Dict[str, Any], Optional[MeshObject], bool]:
        """
        Invoke a scene UI button/action callback in the worker and optionally rebuild the model.

        Args:
            action_key: Action/button key registered in ``SceneUI``.
            rebuild: Whether to call ``construct_model()`` after applying the change.
            progress_cb: Optional callback receiving ``(progress, stage)`` updates during execution.
            existing_model: Optional host-side model to update in-place when the worker returns a delta.
        """
        msg, bufs = self._request(
            {"type": "invoke_action", "action_key": str(action_key), "rebuild": bool(rebuild)},
            progress_cb=progress_cb,
        )
        self._capture_ui_delta(msg)
        model = self._resolve_model_update(msg, bufs, existing_model) if msg.get("rebuilt") else None
        return dict(msg.get("params") or {}), model, bool(msg.get("is_animated", False))

    def eval_rig_template(self, code: str) -> Dict[str, Any]:
        """Evaluate Python rig-template code inside the isolated sandbox worker and return its JSON dict."""
        self._start_worker()
        msg, _bufs = self._request({
            "type": "eval_rig_template",
            "code": str(code),
            "policy": self.policy.to_worker_dict(),
        })
        tpl = msg.get("template")
        if not isinstance(tpl, dict):
            raise SandboxSceneError("Sandbox worker did not return a valid rig template dictionary.")
        return tpl

    def detect_rig_landmarks(
        self,
        profile: str,
        context_dict: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Query a scene-registered rig landmark detector inside the running sandbox worker."""
        if self._proc is None or self._proc.poll() is not None:
            return None
        msg, _bufs = self._request({
            "type": "detect_rig_landmarks",
            "profile": str(profile),
            "context": dict(context_dict or {}),
        })
        lm = msg.get("landmarks")
        return lm if isinstance(lm, dict) else None

    def build_model(
        self,
        progress_cb: Optional[Callable[[Optional[float], Optional[str]], None]] = None,
        existing_model: Optional[MeshObject] = None,
    ) -> Tuple[Dict[str, Any], Optional[MeshObject], bool]:
        """
        Request a 3D model update (incremental delta or full rebuild) from the running sandbox worker.

        Args:
            progress_cb: Optional callback receiving ``(progress, stage)`` updates during execution.
            existing_model: Optional host-side model to update in-place when the worker returns a delta.
        """
        msg, bufs = self._request({"type": "build_model"}, progress_cb=progress_cb)
        self._capture_ui_delta(msg)
        model = self._resolve_model_update(msg, bufs, existing_model)
        return dict(msg.get("params") or {}), model, bool(msg.get("is_animated", False))

    def close(self) -> None:
        """Gracefully shut down the worker process and clean up ephemeral sandbox directories."""
        with self._lock:
            self._closed = True
            proc = self._proc
            self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None and proc.stdin is not None:
                    send_frame(proc.stdin, {"type": "shutdown"})
                    try:
                        proc.popen.wait(timeout=1.5)
                    except Exception:
                        pass
            except Exception:
                pass
            proc.terminate()
        import time as _time
        for d in self._ephemeral_dirs:
            for _attempt in range(6):
                if not d.exists():
                    break
                try:
                    shutil.rmtree(d, ignore_errors=True)
                except Exception:
                    pass
                if not d.exists():
                    break
                _time.sleep(0.05)
        self._ephemeral_dirs.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def eval_rig_template_sandboxed(
    code: str,
    *,
    timeout: float = 15.0,
    strict: bool = False,
) -> Dict[str, Any]:
    """
    Execute untrusted Python rig-template construction code inside an isolated
    OS-sandboxed worker (no network, no subprocesses) and return the serialized
    ``RigTemplate`` JSON dictionary.
    """
    policy = SandboxPolicy(
        tier="untrusted",
        strict=bool(strict),
        timeout_s=float(timeout),
        allow_network=False,
        allow_subprocesses=False,
    )
    runner = SceneSandboxRunner(policy=policy)
    try:
        return runner.eval_rig_template(code)
    finally:
        runner.close()


__all__ = [
    "SandboxSceneError",
    "SceneSandboxRunner",
    "cleanup_stale_tmp_dirs",
    "eval_rig_template_sandboxed",
]
