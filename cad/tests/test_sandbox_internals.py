"""
Focused, fast unit tests for sandbox backends, IPC protocol, entrypoints,
runner diagnostics/cleanup, and worker internals to maintain >=90% per-module coverage.
"""

from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from cad.core.geometry.object import MeshObject
from cad.core.geometry.object_group import ObjectGroup
from cad.core.primitives import BoxModel
from cad.scene.sandbox.backends import (
    ProcessFallbackBackend,
    SandboxPolicy,
    SandboxedProcess,
    build_minimal_env,
    get_default_backend,
)
from cad.scene.sandbox.protocol import (
    _color_to_rgba_list,
    _read_exact,
    _serialize_transform,
    deserialize_model,
    recv_frame,
    send_frame,
    serialize_model,
)


# ----------------------------------------------------------------------
# 1. Sandbox Backends (__init__, base, linux, macos, windows)
# ----------------------------------------------------------------------


def test_get_default_backend_platform_dispatch(monkeypatch):
    import types
    from cad.scene.sandbox.backends.linux import LinuxBubblewrapBackend
    from cad.scene.sandbox.backends.macos import MacOSSandboxBackend

    # Linux with bwrap available -> LinuxBubblewrapBackend; without -> fallback
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(LinuxBubblewrapBackend, "is_available", classmethod(lambda cls: True))
    assert isinstance(get_default_backend(), LinuxBubblewrapBackend)
    monkeypatch.setattr(LinuxBubblewrapBackend, "is_available", classmethod(lambda cls: False))
    assert isinstance(get_default_backend(), ProcessFallbackBackend)

    # macOS with sandbox-exec available -> MacOSSandboxBackend; without -> fallback
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(MacOSSandboxBackend, "is_available", classmethod(lambda cls: True))
    assert isinstance(get_default_backend(), MacOSSandboxBackend)
    monkeypatch.setattr(MacOSSandboxBackend, "is_available", classmethod(lambda cls: False))
    assert isinstance(get_default_backend(), ProcessFallbackBackend)

    # Windows with WindowsSandboxBackend unavailable or raising -> fallback
    # (Use a stub module on non-Windows so `msvcrt` is never imported on Linux/macOS)
    fake_win_mod = types.ModuleType("cad.scene.sandbox.backends.windows")

    class _FakeWinBackend:
        @classmethod
        def is_available(cls) -> bool:
            return False

    fake_win_mod.WindowsSandboxBackend = _FakeWinBackend  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cad.scene.sandbox.backends.windows", fake_win_mod)
    monkeypatch.setattr(sys, "platform", "win32")
    assert isinstance(get_default_backend(), ProcessFallbackBackend)

    class _RaisingWinBackend:
        @classmethod
        def is_available(cls) -> bool:
            raise RuntimeError("boom")

    fake_win_mod.WindowsSandboxBackend = _RaisingWinBackend  # type: ignore[attr-defined]
    assert isinstance(get_default_backend(), ProcessFallbackBackend)

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(LinuxBubblewrapBackend, "is_available", classmethod(lambda cls: (_ for _ in ()).throw(RuntimeError("boom"))))
    assert isinstance(get_default_backend(), ProcessFallbackBackend)

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(MacOSSandboxBackend, "is_available", classmethod(lambda cls: (_ for _ in ()).throw(RuntimeError("boom"))))
    assert isinstance(get_default_backend(), ProcessFallbackBackend)

    # Unknown OS -> fallback
    monkeypatch.setattr(sys, "platform", "freebsd13")
    assert isinstance(get_default_backend(), ProcessFallbackBackend)


def test_sandboxed_process_lifecycle_and_fallback_backend(tmp_path):
    # SandboxedProcess terminate (normal + timeout -> kill), kill, cleanup
    cleaned = []
    mock_popen = MagicMock()
    mock_popen.poll.return_value = None
    mock_popen.wait.side_effect = [subprocess.TimeoutExpired("cmd", 2.0), 0]
    sp = SandboxedProcess(mock_popen, backend_name="test", cleanup_fn=lambda: cleaned.append(1))
    assert sp.poll() is None
    assert sp.stdin is mock_popen.stdin
    assert sp.stdout is mock_popen.stdout
    assert sp.stderr is mock_popen.stderr
    sp.terminate()
    mock_popen.terminate.assert_called_once()
    mock_popen.kill.assert_called_once()
    assert cleaned == [1]

    # kill() with failing cleanup & pipe close must not raise
    mock_popen2 = MagicMock()
    mock_popen2.poll.return_value = None
    mock_popen2.stdin.close.side_effect = OSError("closed")
    sp2 = SandboxedProcess(mock_popen2, backend_name="test", cleanup_fn=lambda: 1 / 0)
    sp2.kill()
    mock_popen2.kill.assert_called_once()

    # build_minimal_env with strict=True + extra overrides
    env = build_minimal_env(extra={"CUSTOM": "1"}, strict=True, scratch_dir=tmp_path)
    assert env["CUSTOM"] == "1"
    assert env["CAD_SANDBOX_STRICT"] == "1"
    assert env["HOME"] == str(tmp_path.resolve())

    # ProcessFallbackBackend.spawn
    fb = ProcessFallbackBackend()
    assert fb.is_available() is True
    with patch("cad.scene.sandbox.backends.base.subprocess.Popen") as mock_p:
        mock_p.return_value = MagicMock()
        proc = fb.spawn(["python", "-c", "pass"], SandboxPolicy(timeout_s=0), cwd=tmp_path)
        assert proc.backend_name == "process_fallback"
        mock_p.assert_called_once()


def test_linux_bubblewrap_backend_command_and_spawn(tmp_path, monkeypatch):
    from cad.scene.sandbox.backends.linux import LinuxBubblewrapBackend

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("cad.scene.sandbox.backends.linux.shutil.which", lambda x: "/usr/bin/bwrap" if x == "bwrap" else "/usr/bin/true")
    LinuxBubblewrapBackend._probe_cache.clear()
    monkeypatch.setattr(
        "cad.scene.sandbox.backends.linux.subprocess.run",
        lambda cmd, **kw: MagicMock(returncode=0),
    )
    assert LinuxBubblewrapBackend.is_available() is True

    ro_dir = tmp_path / "ro"
    rw_dir = tmp_path / "rw"
    cache_rw = tmp_path / "cache_rw"
    ro_file = tmp_path / "asset.stl"
    ro_dir.mkdir()
    ro_file.write_text("solid", encoding="utf-8")

    policy = SandboxPolicy(
        tier="package",
        read_only_dirs=(ro_dir,),
        read_only_files=(ro_file,),
        read_write_dirs=(rw_dir,),
        cache_rw_dir=cache_rw,
        allow_network=False,
        scratch_dir=tmp_path / "scratch",
    )

    captured_cmd: List[str] = []

    def _fake_popen(cmd, **kwargs):
        captured_cmd.extend(cmd)
        return MagicMock()

    with patch("cad.scene.sandbox.backends.linux.subprocess.Popen", side_effect=_fake_popen):
        proc = LinuxBubblewrapBackend().spawn(["python", "worker.py"], policy, cwd=tmp_path)
    assert proc.backend_name == "linux_bwrap"
    assert proc.isolation_warning is None
    assert captured_cmd[0] == "bwrap"
    assert "--unshare-net" in captured_cmd
    assert "--ro-bind" in captured_cmd
    assert "--bind" in captured_cmd
    assert captured_cmd[-2:] == ["python", "worker.py"]

    # Ubuntu 24.04 AppArmor case: --unshare-net fails (RTM_NEWADDR), mount/PID/IPC works
    LinuxBubblewrapBackend._probe_cache.clear()
    monkeypatch.setattr(
        "cad.scene.sandbox.backends.linux.subprocess.run",
        lambda cmd, **kw: MagicMock(returncode=1 if "--unshare-net" in cmd else 0),
    )
    assert LinuxBubblewrapBackend.is_available() is True
    captured_cmd.clear()
    with patch("cad.scene.sandbox.backends.linux.subprocess.Popen", side_effect=_fake_popen):
        proc2 = LinuxBubblewrapBackend().spawn(["python", "worker.py"], policy, cwd=tmp_path)
    assert "--unshare-net" not in captured_cmd
    assert proc2.isolation_warning and "--unshare-net" in proc2.isolation_warning

    # Fully blocked userns case: is_available() returns False so fallback backend is chosen
    LinuxBubblewrapBackend._probe_cache.clear()
    monkeypatch.setattr(
        "cad.scene.sandbox.backends.linux.subprocess.run",
        lambda cmd, **kw: MagicMock(returncode=1),
    )
    assert LinuxBubblewrapBackend.is_available() is False
    LinuxBubblewrapBackend._probe_cache.clear()


def test_macos_seatbelt_backend_profile_and_spawn(tmp_path, monkeypatch):
    from cad.scene.sandbox.backends.macos import MacOSSandboxBackend, _build_seatbelt_profile

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("cad.scene.sandbox.backends.macos.shutil.which", lambda x: "/usr/bin/sandbox-exec")
    assert MacOSSandboxBackend.is_available() is True

    ro_dir = tmp_path / "ro"
    rw_dir = tmp_path / "rw"
    cache_rw = tmp_path / "cache_rw"
    ro_file = tmp_path / "part.stl"
    ro_dir.mkdir()
    ro_file.write_text("solid", encoding="utf-8")

    scratch_dir = tmp_path / "scratch"
    pol_deny = SandboxPolicy(
        read_only_dirs=(ro_dir,),
        read_only_files=(ro_file,),
        read_write_dirs=(rw_dir,),
        cache_rw_dir=cache_rw,
        scratch_dir=scratch_dir,
        allow_network=False,
        allow_subprocesses=False,
    )
    prof_deny = _build_seatbelt_profile(pol_deny, cwd=tmp_path)
    assert '(import "bsd.sb")' in prof_deny
    assert "(deny network*)" in prof_deny
    assert "(deny process-fork)" in prof_deny
    assert "(allow file-map-executable)" in prof_deny
    assert '(literal "/dev/urandom")' in prof_deny
    assert "file-read* file-write*" in prof_deny
    assert scratch_dir.name in prof_deny
    assert tmp_path.name in prof_deny

    pol_allow = SandboxPolicy(allow_network=True, allow_subprocesses=True)
    prof_allow = _build_seatbelt_profile(pol_allow)
    assert "(allow network*)" in prof_allow
    assert "(allow process-fork)" in prof_allow

    captured_cmd: List[str] = []
    with patch("cad.scene.sandbox.backends.macos.subprocess.Popen", side_effect=lambda cmd, **kw: (captured_cmd.extend(cmd), MagicMock())[1]):
        proc = MacOSSandboxBackend().spawn(["python", "worker.py"], pol_deny, cwd=tmp_path)
    assert proc.backend_name == "macos_seatbelt"
    assert captured_cmd[:2] == ["sandbox-exec", "-p"]
    assert captured_cmd[-2:] == ["python", "worker.py"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only Win32 backend unit test")
def test_windows_backend_job_and_adapter_edge_cases(tmp_path):
    from cad.scene.sandbox.backends.windows import (
        WindowsSandboxBackend,
        _create_restricted_job,
        _encode_env_block,
        _is_venv_trampoline,
    )

    assert isinstance(_is_venv_trampoline(), bool)
    block = _encode_env_block({"B": "2", "a": "1"})
    raw_env = "".join(block[:])
    assert "a=1" in raw_env and "B=2" in raw_env

    # Restricted job with CPU time limit + CPU percent cap + memory limit
    pol = SandboxPolicy(
        tier="untrusted_py",
        max_memory_mb=512,
        max_cpu_s=10.0,
        max_cpu_percent=50.0,
        allow_subprocesses=False,
    )
    job = _create_restricted_job(pol)
    assert job is not None
    import ctypes
    import ctypes.wintypes as wt
    ctypes.windll.kernel32.CloseHandle(wt.HANDLE(job))

    # Fallback path when hidden desktop creation fails -> uses subprocess.Popen + Job
    backend = WindowsSandboxBackend()
    with patch("cad.scene.sandbox.backends.windows._create_hidden_desktop", return_value=None):
        sp = backend.spawn(
            [sys.executable, "-c", "import time; time.sleep(0.05)"],
            SandboxPolicy(tier="untrusted_py", max_memory_mb=256, max_cpu_percent=50.0),
            cwd=tmp_path,
        )
        try:
            assert sp.backend_name == "windows_job_object"
            sp.terminate()
        finally:
            sp.cleanup()


# ----------------------------------------------------------------------
# 2. IPC Protocol (protocol.py)
# ----------------------------------------------------------------------


def test_ipc_protocol_error_and_skinning_roundtrip():
    # _read_exact(0) and EOF
    assert _read_exact(io.BytesIO(b""), 0) == b""
    with pytest.raises(EOFError):
        _read_exact(io.BytesIO(b"ab"), 4)

    # Unsupported dtype
    with pytest.raises(ValueError, match="Unsupported IPC array dtype"):
        send_frame(io.BytesIO(), {"t": 1}, buffers={"bad": np.array(["a"], dtype="U1")})

    # Invalid header length (0 and oversized)
    with pytest.raises(ValueError, match="Invalid IPC header length"):
        recv_frame(io.BytesIO(struct.pack(">I", 0)))

    # Non-dict header
    raw_list = json.dumps([1, 2, 3]).encode("utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        recv_frame(io.BytesIO(struct.pack(">I", len(raw_list)) + raw_list))

    # Non-list _buffers
    raw_bad_bufs = json.dumps({"_buffers": "nope"}).encode("utf-8")
    with pytest.raises(ValueError, match="must be a list"):
        recv_frame(io.BytesIO(struct.pack(">I", len(raw_bad_bufs)) + raw_bad_bufs))

    # Disallowed buffer dtype & negative nbytes
    raw_bad_dtype = json.dumps({"_buffers": [{"name": "a", "dtype": "object", "shape": [1], "nbytes": 8}]}).encode("utf-8")
    with pytest.raises(ValueError, match="Disallowed IPC buffer dtype"):
        recv_frame(io.BytesIO(struct.pack(">I", len(raw_bad_dtype)) + raw_bad_dtype))

    raw_neg = json.dumps({"_buffers": [{"name": "a", "dtype": "float32", "shape": [1], "nbytes": -4}]}).encode("utf-8")
    with pytest.raises(ValueError, match="exceeds limit"):
        recv_frame(io.BytesIO(struct.pack(">I", len(raw_neg)) + raw_neg))

    # _color_to_rgba_list & _serialize_transform edge cases
    assert _color_to_rgba_list(None) == [64, 150, 240, 255]
    assert _color_to_rgba_list((10, 20, 30)) == [10, 20, 30, 255]
    assert _color_to_rgba_list((10,)) == [64, 150, 240, 255]
    assert _color_to_rgba_list((1.0, 0.5, 0.0, 1.0)) == [255, 128, 0, 255]
    assert _serialize_transform(object())["scale"] == [1.0, 1.0, 1.0]

    # serialize_model / deserialize_model for None, ObjectGroup, and Bone + SkinBinding
    assert serialize_model(None) == (None, {})
    assert deserialize_model(None, {}) is None

    from cad.scene import Bone, SkinBinding

    box = BoxModel(10, 10, 10)
    root_bone = Bone("Root", length=10.0)
    child_bone = Bone("Child", length=8.0)
    root_bone.add(child_bone)
    n_verts = len(box.get_vertices())
    skin = SkinBinding(
        bones=[root_bone, child_bone],
        weights=np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (n_verts, 1)),
    )
    box.skin = skin
    grp = ObjectGroup("RigGroup", [box, root_bone])

    tree, bufs = serialize_model(grp)
    stream = io.BytesIO()
    send_frame(stream, {"model": tree}, buffers=bufs)
    stream.seek(0)
    msg_out, bufs_out = recv_frame(stream)
    restored = deserialize_model(msg_out["model"], bufs_out)
    assert isinstance(restored, ObjectGroup)
    assert len(restored.children) == 2


# ----------------------------------------------------------------------
# 3. Runner cleanup & entry.py edge cases
# ----------------------------------------------------------------------


def test_runner_cleanup_stale_tmp_dirs_and_error_paths(tmp_path):
    from cad.scene.sandbox.runner import (
        SandboxSceneError,
        SceneSandboxRunner,
        _is_pid_alive,
        cleanup_stale_tmp_dirs,
    )

    assert _is_pid_alive(os.getpid()) is True
    assert _is_pid_alive(-1) is False
    assert _is_pid_alive(99999999) is False

    # Missing dir returns 0
    assert cleanup_stale_tmp_dirs(tmp_path / "does_not_exist") == 0

    tmp_root = tmp_path / "tmp"
    tmp_root.mkdir()
    (tmp_root / "unrelated_dir").mkdir()
    (tmp_root / "run_notanint_abc").mkdir()
    (tmp_root / f"run_{os.getpid()}_live").mkdir()
    stale = tmp_root / "run_99999999_dead"
    stale.mkdir()
    (stale / "leftover.txt").write_text("x", encoding="utf-8")

    removed = cleanup_stale_tmp_dirs(tmp_root)
    assert removed == 1
    assert not stale.exists()
    assert (tmp_root / f"run_{os.getpid()}_live").exists()

    # Closed runner raises SandboxSceneError
    runner = SceneSandboxRunner(SandboxPolicy(tier="untrusted_py"))
    runner.close()
    with pytest.raises(SandboxSceneError, match="already closed"):
        runner.build_model()

    # _is_pid_alive POSIX branches (alive, ProcessLookupError, PermissionError, OSError)
    with patch("cad.scene.sandbox.runner.sys.platform", "linux"):
        with patch("cad.scene.sandbox.runner.os.kill", return_value=None):
            assert _is_pid_alive(1234) is True
        with patch("cad.scene.sandbox.runner.os.kill", side_effect=ProcessLookupError):
            assert _is_pid_alive(1234) is False
        with patch("cad.scene.sandbox.runner.os.kill", side_effect=PermissionError):
            assert _is_pid_alive(1234) is True
        with patch("cad.scene.sandbox.runner.os.kill", side_effect=OSError):
            assert _is_pid_alive(1234) is False

    # Mocked runner IPC: progress frame -> error frame, and EOF termination
    mock_backend = MagicMock()
    out_stream = io.BytesIO()
    send_frame(out_stream, {"type": "progress", "progress": 0.4, "stage": "Working"})
    send_frame(out_stream, {"type": "error", "error": "boom", "error_type": "ValueError", "traceback": "tb"})
    out_stream.seek(0)
    mock_proc = MagicMock()
    mock_proc.stdin = io.BytesIO()
    mock_proc.stdout = out_stream
    mock_proc.stderr = io.BytesIO(b"stderr line\n")
    mock_proc.poll.return_value = 0
    mock_backend.spawn.return_value = mock_proc

    prog_events = []
    r2 = SceneSandboxRunner(SandboxPolicy(tier="untrusted_py"), backend=mock_backend)
    try:
        with pytest.raises(SandboxSceneError, match="boom"):
            r2._request({"type": "build_model"}, progress_cb=lambda p, s: prog_events.append((p, s)))
        assert prog_events == [(0.4, "Working")]
    finally:
        r2.close()

    # Mocked runner EOF termination + set_params / invoke_action / build_model / shutdown
    mock_backend2 = MagicMock()
    eof_proc = MagicMock()
    eof_proc.stdin = io.BytesIO()
    eof_proc.stdout = io.BytesIO(b"")  # immediate EOF
    eof_proc.stderr = io.BytesIO(b"fatal crash\n")
    eof_proc.poll.return_value = -9
    mock_backend2.spawn.return_value = eof_proc
    r3 = SceneSandboxRunner(SandboxPolicy(tier="untrusted_py"), backend=mock_backend2)
    try:
        with pytest.raises(SandboxSceneError, match="terminated unexpectedly"):
            r3._request({"type": "build_model"})
    finally:
        r3.close()

    # Mocked runner successful set_params, invoke_action, build_model, and clean shutdown
    ok_out = io.BytesIO()
    tree, bufs = serialize_model(BoxModel(5, 5, 5))
    send_frame(ok_out, {"type": "model_result", "model": tree, "params": {"w": 5}, "is_animated": False, "rebuilt": True}, buffers=bufs)
    send_frame(ok_out, {"type": "model_result", "model": tree, "params": {"w": 5}, "is_animated": False, "rebuilt": True}, buffers=bufs)
    send_frame(ok_out, {"type": "model_result", "model": tree, "params": {"w": 5}, "is_animated": False, "rebuilt": True}, buffers=bufs)
    send_frame(ok_out, {"type": "bye"})
    ok_out.seek(0)
    ok_proc = MagicMock()
    ok_proc.stdin = io.BytesIO()
    ok_proc.stdout = ok_out
    ok_proc.stderr = io.BytesIO(b"")
    ok_proc.poll.return_value = None
    mock_backend3 = MagicMock()
    mock_backend3.spawn.return_value = ok_proc
    eph_dir = tmp_path / "eph_cleanup"
    eph_dir.mkdir()
    (eph_dir / "temp.txt").write_text("x", encoding="utf-8")
    r4 = SceneSandboxRunner(
        SandboxPolicy(tier="untrusted_py", strict=True),
        backend=mock_backend3,
        ephemeral_dirs=(eph_dir,),
    )
    res_sp = r4.set_params({"w": 5}, rebuild=True)
    assert res_sp[0] is not None
    res_act = r4.invoke_action("go")
    assert res_act[0] is not None
    res_bm = r4.build_model()
    assert res_bm[0] is not None
    r4.close()
    assert not eph_dir.exists()


def test_sandbox_entry_edge_cases(tmp_path):
    from cad.scene.package import pack_project
    from cad.scene.project_cli import init_trusted_project
    from cad.scene.sandbox.entry import (
        is_package_file,
        is_static_3d_asset,
        load_sandboxed_scene_from_file,
        load_sandboxed_scene_from_package,
    )

    assert is_package_file(Path("demo.cadpkg")) is True
    assert is_package_file(Path("demo.py")) is False
    assert is_static_3d_asset(Path("no_ext")) is False
    assert is_static_3d_asset(Path("model.stl")) is True
    assert is_static_3d_asset(Path("scene.py")) is False

    with pytest.raises(FileNotFoundError):
        load_sandboxed_scene_from_file(tmp_path / "missing.py")

    # load_sandboxed_scene_from_package with explicit scene_rel + initial_params + cleanup on error
    proj = tmp_path / "pkg_proj"
    init_trusted_project(proj, trust=False)
    pkg = pack_project(proj, tmp_path / "pkg_proj.cadpkg")
    with patch("cad.scene.sandbox.entry.SceneSandboxRunner.init_scene", side_effect=RuntimeError("init fail")):
        with pytest.raises(RuntimeError, match="init fail"):
            load_sandboxed_scene_from_package(pkg, scene_rel="scenes/main.py", initial_params={"width": 50.0})


# ----------------------------------------------------------------------
# 4. Worker Internals (worker.py) - tested in-process for coverage
# ----------------------------------------------------------------------


def test_worker_audit_hook_and_helpers(tmp_path):
    from cad.scene.cache import GeometryCache
    from cad.scene.sandbox import worker

    # _bootstrap_sys_path
    fake_us = tmp_path / "user_site"
    fake_us.mkdir()
    orig_path = list(sys.path)
    try:
        worker._bootstrap_sys_path(str(tmp_path), user_site=str(fake_us))
        assert str(tmp_path.resolve()) in sys.path
        assert str(fake_us.resolve()) in sys.path
    finally:
        sys.path[:] = orig_path

    # _configure_scoped_cache
    ro_c = tmp_path / "ro_cache"
    rw_c = tmp_path / "rw_cache"
    ro_c.mkdir()
    try:
        worker._configure_scoped_cache({
            "cache_ro_dirs": [str(ro_c)],
            "cache_rw_dir": str(rw_c),
            "project_root": str(tmp_path),
        })
        assert GeometryCache._sandbox_write_dir == rw_c.resolve()
    finally:
        GeometryCache.reset_sandbox()

    # Capture audit hook without installing globally into pytest process
    hooks: List[Any] = []
    ro_dir = tmp_path / "ro_dir"
    rw_dir = tmp_path / "rw_dir"
    ro_file = tmp_path / "single.stl"
    ro_dir.mkdir()
    rw_dir.mkdir()
    ro_file.write_text("solid", encoding="utf-8")

    with patch("cad.scene.sandbox.worker.sys.addaudithook", side_effect=hooks.append):
        worker._install_audit_hook(
            {
                "allow_network": False,
                "allow_subprocesses": False,
                "read_only_dirs": [str(ro_dir)],
                "read_only_files": [str(ro_file)],
                "read_write_dirs": [str(rw_dir)],
                "cache_ro_dirs": [str(ro_c)],
                "cache_rw_dir": str(rw_c),
                "scratch_dir": str(tmp_path / "scratch"),
            },
            cad_root=Path(__file__).resolve().parent.parent.parent,
            user_site=fake_us,
        )

    assert len(hooks) == 1
    hook = hooks[0]

    # Network / subprocess / winreg blocked
    with pytest.raises(PermissionError, match="Blocked network"):
        hook("socket.connect", ("127.0.0.1", 80))
    with pytest.raises(PermissionError, match="Blocked subprocess"):
        hook("subprocess.Popen", ("cmd.exe",))
    with pytest.raises(PermissionError, match="Blocked registry"):
        hook("winreg.OpenKey", ("HKCU",))

    # Allowed reads & writes vs blocked external reads & writes
    hook("open", (str(ro_file), "r"))
    hook("open", (str(ro_dir / "a.txt"), "rb"))
    hook("open", (str(rw_dir / "out.txt"), "w"))
    hook("open", (42, "r"))  # int fd ignored
    hook("open", (b"", "r"))  # empty bytes ignored
    hook("os.listdir", (str(ro_dir),))
    hook("os.remove", (str(rw_dir / "out.txt"),))
    hook("os.rename", (str(rw_dir / "a"), str(rw_dir / "b")))

    outside = tmp_path / "outside_secret.txt"
    with pytest.raises(PermissionError, match="Blocked read"):
        hook("open", (str(outside), "r"))
    with pytest.raises(PermissionError, match="Blocked write"):
        hook("open", (str(ro_dir / "cant_write.txt"), "w"))
    with pytest.raises(PermissionError, match="Blocked read"):
        hook("os.listdir", (str(tmp_path / "forbidden"),))
    with pytest.raises(PermissionError, match="Blocked write"):
        hook("os.unlink", (str(outside),))
    with pytest.raises(PermissionError, match="Blocked write"):
        hook("os.replace", (str(rw_dir / "a"), str(outside)))


def test_worker_load_scene_and_loop_in_process(tmp_path):
    from cad.core.io import CADExporter
    from cad.scene.sandbox import worker

    # 1. _load_scene_in_worker: code (including missing import error), file, asset, invalid mode
    sc_code = worker._load_scene_in_worker({
        "mode": "code",
        "scene_name": "InlineBox",
        "code": "from cad.scene import BoxModel\nmodel = BoxModel(10, 10, 10)\n",
    })
    assert sc_code.name == "Box"

    with pytest.raises(ImportError, match="blocked in Untrusted Sandbox"):
        worker._load_scene_in_worker({
            "mode": "code",
            "scene_name": "BadImport",
            "code": "import definitely_nonexistent_sibling_xyz\n",
        })

    scene_file = tmp_path / "my_scene.py"
    scene_file.write_text(
        "from cad.scene import BaseScene, BoxModel, SceneUI\n"
        "class S(BaseScene):\n"
        "    name = 'FileScene'\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.size = 12.0\n"
        "        self.model = self.construct_model()\n"
        "    def construct_model(self):\n"
        "        self.report_progress(0.5, 'Half')\n"
        "        return BoxModel(self.size, self.size, self.size)\n"
        "    def setup_ui(self, ui: SceneUI):\n"
        "        ui.slider_float('size', label='Size', min=5.0, max=50.0)\n"
        "        ui.button('go', label='Go', action=self.construct_model)\n",
        encoding="utf-8",
    )
    sc_file = worker._load_scene_in_worker({
        "mode": "file",
        "file_path": str(scene_file),
        "project_root": str(tmp_path),
    })
    assert sc_file.name == "FileScene"

    stl_path = tmp_path / "cube.stl"
    CADExporter.export(BoxModel(8, 8, 8), stl_path)
    sc_asset = worker._load_scene_in_worker({"mode": "asset", "file_path": str(stl_path)})
    assert sc_asset.name == "cube"

    with pytest.raises(ValueError, match="Unknown sandbox scene load mode"):
        worker._load_scene_in_worker({"mode": "bogus"})

    # 2. Full _run_worker_loop in-process over BytesIO streams
    in_buf = io.BytesIO()
    # Commands before init_scene return error frames without crashing loop
    send_frame(in_buf, {"type": "set_params", "params": {"size": 10.0}})
    send_frame(in_buf, {"type": "invoke_action", "action_key": "go"})
    send_frame(in_buf, {"type": "build_model"})
    send_frame(in_buf, {
        "type": "init_scene",
        "mode": "file",
        "file_path": str(scene_file),
        "project_root": str(tmp_path),
        "initial_params": {"size": 15.0},
        "policy": {"max_cpu_s": 30.0, "max_cpu_percent": 50.0},
    })
    send_frame(in_buf, {"type": "set_params", "params": {"size": 20.0}, "rebuild": True})
    send_frame(in_buf, {"type": "invoke_action", "action_key": "go"})
    send_frame(in_buf, {"type": "build_model"})
    send_frame(in_buf, {"type": "unknown_cmd"})
    send_frame(in_buf, {"type": "shutdown"})
    in_buf.seek(0)

    out_buf = io.BytesIO()
    fake_stdin = MagicMock()
    fake_stdin.buffer = in_buf

    cad_root = Path(__file__).resolve().parent.parent.parent
    fake_resource = MagicMock()
    fake_resource.RLIMIT_CPU = 0
    with (
        patch.object(sys, "stdin", fake_stdin),
        patch.dict(sys.modules, {"resource": fake_resource}),
        patch("cad.scene.sandbox.worker.os.dup", return_value=99),
        patch("cad.scene.sandbox.worker.os.dup2"),
        patch("cad.scene.sandbox.worker.os.fdopen", return_value=out_buf),
        patch("cad.scene.sandbox.worker._install_audit_hook"),
        patch("cad.scene.sandbox.worker.sys.platform", "linux"),
        patch("cad.scene.sandbox.worker.os.sched_getaffinity", return_value=set(range(8)), create=True),
        patch("cad.scene.sandbox.worker.os.sched_setaffinity", create=True),
        patch("cad.scene.sandbox.worker.os.nice", create=True),
    ):
        rc = worker._run_worker_loop(cad_root)

    fake_resource.setrlimit.assert_called_once_with(fake_resource.RLIMIT_CPU, (30, 30))

    assert rc == 0
    out_buf.seek(0)
    received_types: List[str] = []
    while True:
        try:
            msg, _ = recv_frame(out_buf)
            received_types.append(msg["type"])
        except EOFError:
            break

    assert "init_result" in received_types
    assert "progress" in received_types
    assert received_types.count("model_result") == 3
    assert received_types.count("error") == 4
    assert received_types[-1] == "bye"

    # Clean EOF exit returns 0
    fake_eof_stdin = MagicMock()
    fake_eof_stdin.buffer = io.BytesIO(b"")
    with (
        patch.object(sys, "stdin", fake_eof_stdin),
        patch("cad.scene.sandbox.worker.os.dup", return_value=99),
        patch("cad.scene.sandbox.worker.os.dup2"),
        patch("cad.scene.sandbox.worker.os.fdopen", return_value=io.BytesIO()),
    ):
        assert worker._run_worker_loop(cad_root) == 0

    # 3. worker.main() CLI entrypoint
    with patch("cad.scene.sandbox.worker._run_worker_loop", return_value=0) as mock_loop:
        assert worker.main(["--cad-root", str(cad_root), "--user-site", str(tmp_path)]) == 0
        mock_loop.assert_called_once()


def test_loader_inside_sandbox_worker_skips_nested_spawn_and_warning(tmp_path, monkeypatch, capsys):
    from cad.scene.loader import (
        is_inside_sandbox_worker,
        is_sandbox_enabled,
        load_scene_from_code,
        load_scene_from_file,
    )

    monkeypatch.setenv("CAD_SANDBOX_WORKER", "1")
    monkeypatch.setenv("CAD_SANDBOX", "1")
    assert is_inside_sandbox_worker() is True
    assert is_sandbox_enabled() is False

    code = "from cad.scene import BoxModel\nmodel = BoxModel(5, 5, 5)\n"
    entry_code = load_scene_from_code(code, name="NestedCode", sandbox=True)
    assert entry_code.sandboxed is False
    assert entry_code.factory().get_model() is not None

    scene_file = tmp_path / "nested_scene.py"
    scene_file.write_text(code, encoding="utf-8")
    entry_file = load_scene_from_file(scene_file, sandbox=True)
    assert entry_file.sandboxed is False
    assert entry_file.factory().get_model() is not None

    captured = capsys.readouterr()
    assert "safety sandbox OFF" not in captured.err


def test_collect_runtime_site_dirs_includes_store_python_site_packages(tmp_path, monkeypatch):
    from cad.scene.sandbox.backends.base import collect_runtime_site_dirs

    # Simulate Microsoft Store Python layout where cad is installed in
    # LocalCache\local-packages\Python311\site-packages\cad (outside sys.base_prefix)
    store_sp = tmp_path / "LocalCache" / "local-packages" / "Python311" / "site-packages"
    cad_dir = store_sp / "cad"
    cad_dir.mkdir(parents=True)
    monkeypatch.setattr("site.getsitepackages", lambda: [])
    monkeypatch.setattr("site.getusersitepackages", lambda: str(tmp_path / "nonexistent_user_site"))

    dirs = collect_runtime_site_dirs(cad_dir)
    assert store_sp.resolve() in dirs

    # Editable repo checkout parent (not named site-packages) must NOT be included
    repo_cad = tmp_path / "ai-toolkit" / "cad"
    repo_cad.mkdir(parents=True)
    dirs_repo = collect_runtime_site_dirs(repo_cad)
    assert (tmp_path / "ai-toolkit").resolve() not in dirs_repo


def test_incremental_delta_bone_pose_and_host_skinning():
    from cad.core.geometry.bone import Bone
    from cad.scene import BoxModel, ObjectGroup
    from cad.scene.sandbox.protocol import (
        apply_model_delta,
        capture_model_snapshot,
        compute_model_delta,
        deserialize_model,
        serialize_model,
    )

    root_bone = Bone.from_points("Root", [0.0, 0.0, 0.0], [0.0, 0.0, 10.0], radius=2.0)
    tip_bone = root_bone.add_child_bone_world("Tip", [0.0, 0.0, 10.0], [0.0, 0.0, 20.0], radius=1.5)
    mesh = BoxModel(4.0, 4.0, 10.0, name="TipMesh")
    mesh.translate(0.0, 0.0, 15.0)
    n_verts = len(mesh.get_vertices())
    root_bone.skin(
        mesh,
        bones=[tip_bone],
        weights=np.ones((n_verts, 1), dtype=np.float32),
        skin_method="dual_quaternion",
    )
    worker_model = ObjectGroup("RigRoot", [root_bone, mesh])

    # Initial full sync -> host model
    tree, bufs = serialize_model(worker_model)
    host_model = deserialize_model(tree, bufs)
    snap = capture_model_snapshot(worker_model)

    # Rotate only Tip bone on worker
    tip_bone.set_pose_offset(45.0, 0.0, 0.0)
    worker_model.update_skin()

    delta, snap2 = compute_model_delta(worker_model, snap)
    assert delta is not None
    assert delta["has_bone_changes"] is True
    # Only the Tip bone changed — not Root, not RigRoot, not TipMesh
    assert len(delta["nodes"]) == 1

    # Apply delta in-place on host and verify host computes identical skinned vertices
    assert apply_model_delta(host_model, delta) is True
    worker_verts = mesh.get_vertices()
    host_mesh = host_model.children[1]
    host_verts = host_mesh.get_vertices()
    assert np.allclose(host_verts, worker_verts, atol=1e-4)

    # Toggle show_gizmo -> produces a gizmo-only delta
    root_bone.show_gizmo = False
    delta_gizmo, snap3 = compute_model_delta(worker_model, snap2)
    assert delta_gizmo is not None
    assert delta_gizmo["has_bone_changes"] is False
    assert apply_model_delta(host_model, delta_gizmo) is True
    assert host_model.children[0].show_gizmo is False

    # Structural change (adding a new child) -> falls back to full rebuild (delta is None)
    worker_model.add(BoxModel(2.0, 2.0, 2.0, name="Extra"))
    delta_struct, _ = compute_model_delta(worker_model, snap3)
    assert delta_struct is None


def test_sandboxed_bipedal_rig_uses_delta_updates():
    from pathlib import Path
    from cad.scene.loader import load_scene_from_file

    scene_path = Path(__file__).resolve().parent.parent / "scenes" / "bipedal_rig.py"
    entry = load_scene_from_file(scene_path, sandbox=True)
    proxy = entry.factory()
    try:
        initial_model = proxy.get_model()
        rest_verts = initial_model.get_vertices().copy()

        # 1. Pose preset change -> delta-only, preserves model identity, updates vertices on host
        proxy.apply_params({"pose": "Hero Stance"}, rebuild=True)
        assert proxy.last_update_was_delta is True
        assert proxy.model is initial_model
        hero_verts = proxy.model.get_vertices().copy()
        assert not np.allclose(hero_verts, rest_verts, atol=1e-2)

        # 2. Single slider tweak -> delta-only, preserves model identity, updates head vertices
        proxy.apply_params({"head_turn": 30.0}, rebuild=True)
        assert proxy.last_update_was_delta is True
        assert proxy.model is initial_model
        turned_verts = proxy.model.get_vertices().copy()
        assert not np.allclose(turned_verts, hero_verts, atol=1e-2)

        # 3. Toggle show_skeleton -> delta-only, updates bone gizmo visibility on host
        proxy.apply_params({"show_skeleton": False}, rebuild=True)
        assert proxy.last_update_was_delta is True
        assert proxy.model is initial_model
        root_bone = proxy.model.children[0]
        assert root_bone.show_gizmo is False
    finally:
        proxy.close()



def test_sandbox_protocol_serializes_sdf_group_as_single_merged_mesh_with_face_colors():
    """Verify SDFGroup serializes across sandbox IPC as ONE merged mesh with preserved face colors & skinning."""
    from cad.core.geometry.bone import Bone
    from cad.core.geometry.object_group import ObjectGroup
    from cad.core.primitives import BoxModel
    from cad.core.sdf import SDFGroup
    from cad.scene.sandbox.protocol import capture_model_snapshot, deserialize_model, serialize_model

    b1 = BoxModel(20.0, 20.0, 20.0, origin_mode="center", color=(224, 108, 42, 255), name="Torso")
    b2 = BoxModel(14.0, 14.0, 14.0, origin_mode="center", color=(248, 240, 224, 255), name="Belly").translate(0.0, -8.0, 0.0)
    merged = SDFGroup(name="MergedChar", objects=[b1, b2], op="union")
    n_f = len(merged.faces)
    custom_fc = np.zeros((n_f, 4), dtype=np.uint8)
    custom_fc[: n_f // 2] = (224, 108, 42, 255)
    custom_fc[n_f // 2 :] = (248, 240, 224, 255)
    merged._face_colors = custom_fc
    root = Bone.from_points("Pelvis", [0.0, 0.0, -10.0], [0.0, 0.0, 10.0], radius=2.0)
    root.skin(merged)
    scene_root = ObjectGroup(name="CharRig", objects=[root, merged])

    tree, bufs = serialize_model(scene_root)
    assert tree is not None
    assert len(tree["children"]) == 2
    mesh_node = tree["children"][1]
    assert mesh_node["name"] == "MergedChar"
    assert mesh_node["kind"] == "sdf_group"
    assert len(mesh_node["children"]) == 2
    assert "verts_buf" in mesh_node and "faces_buf" in mesh_node and "face_colors_buf" in mesh_node
    assert "skin" in mesh_node

    reconstructed = deserialize_model(tree, bufs)
    assert reconstructed is not None and isinstance(reconstructed, ObjectGroup)
    assert len(reconstructed.children) == 2
    rec_mesh = reconstructed.children[1]
    assert isinstance(rec_mesh, SDFGroup)
    assert rec_mesh.name == "MergedChar"
    assert getattr(rec_mesh, "_sandbox_orig_class", None) == "SDFGroup"
    orig_props = getattr(rec_mesh, "_sandbox_orig_props", None)
    assert isinstance(orig_props, dict)
    assert orig_props.get("operand_count") == 2
    assert orig_props.get("operands") == ["Torso", "Belly"]
    # Operand children are preserved and inspectable, while collect_leaf_mesh_objects treats SDFGroup as 1 merged leaf
    assert [c.name for c in rec_mesh.children] == ["Torso", "Belly"]
    assert getattr(rec_mesh.children[0], "_sandbox_orig_class", None) == "BoxModel"
    from cad.core.spatial.raycast import collect_leaf_mesh_objects
    leaves = collect_leaf_mesh_objects(reconstructed)
    assert len(leaves) == 1 and leaves[0][0] is rec_mesh
    assert len(rec_mesh.vertices) == len(merged.vertices)
    assert len(rec_mesh.faces) == len(merged.faces)
    # Multi-color face palette preserved across sandbox boundary
    fc = rec_mesh.face_colors
    assert len(fc) == len(rec_mesh.faces)
    unique_cols = {tuple(int(x) for x in row[:3]) for row in fc}
    assert (224, 108, 42) in unique_cols and (248, 240, 224) in unique_cols

    # Snapshot structure matches deserialized tree (includes operand children paths)
    snap = capture_model_snapshot(scene_root)
    assert snap is not None
    assert "0/1" in snap and "0/1/0" in snap and "0/1/1" in snap
