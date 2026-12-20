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
from cad.scene.base import report_scene_progress
from cad.scene.ui import SceneUI
from .backends import SandboxBackend, SandboxPolicy, SandboxedProcess, get_default_backend
from .protocol import deserialize_model, recv_frame, send_frame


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
        return self._proc.backend_name if self._proc is not None else self.backend.name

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
        try:
            user_site = site.getusersitepackages()
            if user_site and Path(user_site).is_dir():
                cmd.extend(["--user-site", str(Path(user_site).resolve())])
        except Exception:
            pass
        self._proc = self.backend.spawn(cmd, policy=self.policy, cwd=worker_cwd)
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
        eff_timeout = float(timeout_s if timeout_s is not None else self.policy.timeout_s)

        with self._lock:
            if self._closed:
                raise SandboxSceneError("Sandbox runner is already closed.")
            self._start_worker()
            proc = self._proc
            assert proc is not None and proc.stdin is not None and proc.stdout is not None

            result_box: Dict[str, Any] = {}
            exc_box: list[BaseException] = []

            def _io_worker() -> None:
                try:
                    send_frame(proc.stdin, payload)
                    while True:
                        msg, bufs = recv_frame(proc.stdout)
                        mtype = msg.get("type")
                        if mtype == "progress":
                            p = msg.get("progress")
                            st = msg.get("stage")
                            if progress_cb is not None:
                                progress_cb(p, st)
                            else:
                                report_scene_progress(p, st)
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

            if t.is_alive():
                # Hard kill hung/infinite-loop worker
                proc.kill()
                self._proc = None
                raise SandboxSceneError(
                    f"Scene execution timed out after {eff_timeout:.1f}s and was terminated.",
                    error_type="TimeoutError",
                    stderr_output="\n".join(self._stderr_lines[-20:]),
                )

            if exc_box:
                err = exc_box[0]
                if isinstance(err, SandboxSceneError):
                    raise err
                if self._stderr_thread is not None:
                    self._stderr_thread.join(timeout=0.5)
                stderr_tail = "\n".join(self._stderr_lines[-20:]).strip()
                detail = f" ({stderr_tail.splitlines()[-1]})" if stderr_tail else ""
                raise SandboxSceneError(
                    f"Sandbox worker terminated unexpectedly: {err}{detail}",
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
        return {
            "scene_name": str(msg.get("scene_name", scene_name)),
            "ui_spec": ui_spec,
            "params": dict(msg.get("params") or {}),
            "is_animated": bool(msg.get("is_animated", False)),
            "model": model,
        }

    def set_params(
        self,
        params: Dict[str, Any],
        rebuild: bool = True,
        progress_cb: Optional[Callable[[Optional[float], Optional[str]], None]] = None,
    ) -> Tuple[Dict[str, Any], Optional[MeshObject], bool]:
        msg, bufs = self._request(
            {"type": "set_params", "params": dict(params), "rebuild": bool(rebuild)},
            progress_cb=progress_cb,
        )
        model = deserialize_model(msg.get("model"), bufs) if msg.get("rebuilt") else None
        return dict(msg.get("params") or {}), model, bool(msg.get("is_animated", False))

    def invoke_action(
        self,
        action_key: str,
        progress_cb: Optional[Callable[[Optional[float], Optional[str]], None]] = None,
    ) -> Tuple[Dict[str, Any], Optional[MeshObject], bool]:
        msg, bufs = self._request(
            {"type": "invoke_action", "action_key": str(action_key)},
            progress_cb=progress_cb,
        )
        model = deserialize_model(msg.get("model"), bufs)
        return dict(msg.get("params") or {}), model, bool(msg.get("is_animated", False))

    def build_model(
        self,
        progress_cb: Optional[Callable[[Optional[float], Optional[str]], None]] = None,
    ) -> Tuple[Dict[str, Any], Optional[MeshObject], bool]:
        msg, bufs = self._request({"type": "build_model"}, progress_cb=progress_cb)
        model = deserialize_model(msg.get("model"), bufs)
        return dict(msg.get("params") or {}), model, bool(msg.get("is_animated", False))

    def close(self) -> None:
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


__all__ = ["SandboxSceneError", "SceneSandboxRunner", "cleanup_stale_tmp_dirs"]
