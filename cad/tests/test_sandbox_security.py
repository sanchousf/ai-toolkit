"""
Security containment, IPC fidelity, timeout recovery, static asset isolation,
and portable scoped GeometryCache tests for the CAD Scene Sandbox.
"""

from __future__ import annotations

import io
import socket
import sys
from pathlib import Path
import numpy as np
import pytest

from cad.core.geometry import Bone, CADPart, ObjectGroup, SkinBinding, SkinMethod
from cad.core.primitives import BoxModel
from cad.scene.cache import GeometryCache, _hash_argument, validate_npz_cache_file
from cad.scene.sandbox import (
    SandboxPolicy,
    SandboxSceneError,
    SandboxSceneProxy,
    SceneSandboxRunner,
    deserialize_model,
    recv_frame,
    send_frame,
    serialize_model,
)


def test_ipc_framing_and_model_roundtrip_with_bones_and_skinning():
    root = ObjectGroup("RiggedAssembly")
    box = BoxModel(length=20.0, width=10.0, height=10.0)
    box.name = "Body"
    bone = Bone(name="Spine", length=15.0)
    root.add(box)
    root.add(bone)

    weights = np.ones((len(box.get_vertices()), 1), dtype=np.float32)
    box._skin_binding = SkinBinding(bones=[bone], target_mesh=box, weights=weights, skin_method=SkinMethod.DUAL_QUATERNION)

    tree, bufs = serialize_model(root)
    stream = io.BytesIO()
    send_frame(stream, {"type": "test", "model": tree}, buffers=bufs)
    stream.seek(0)

    msg, rx_bufs = recv_frame(stream)
    restored = deserialize_model(msg["model"], rx_bufs)

    assert isinstance(restored, ObjectGroup)
    assert restored.name == "RiggedAssembly"
    assert len(restored.children) == 2
    restored_box, restored_bone = restored.children
    assert isinstance(restored_bone, Bone)
    assert restored_bone.name == "Spine"
    assert restored_box.get_vertices().shape == box.get_vertices().shape
    assert restored_box.get_faces().shape == box.get_faces().shape
    assert restored_box._skin_binding is not None
    assert restored_box._skin_binding.bones[0] is restored_bone


def test_sandbox_worker_executes_declarative_scene_and_params():
    code = """
from cad.scene import BaseScene, BoxModel, SceneUI

class ParamBox(BaseScene):
    name = "ParamBox"

    def __init__(self):
        super().__init__()
        self.length = 20.0
        self.model = self.construct_model()

    def construct_model(self):
        self.report_progress(0.5, "Building box...")
        return BoxModel(length=self.length, width=10.0, height=10.0)

    def setup_ui(self, ui: SceneUI):
        ui.slider_float("length", label="Length", min=5.0, max=100.0)
        ui.button("double", label="Double", action=self._double)

    def _double(self):
        self.length = min(100.0, self.length * 2.0)
        self.model = self.construct_model()
        return self.model
"""
    from cad.scene.base import bind_scene_progress_callback

    policy = SandboxPolicy(tier="untrusted_py", timeout_s=30.0)
    runner = SceneSandboxRunner(policy=policy)
    progress_events = []
    try:
        # Verify thread-local bind_scene_progress_callback forwards progress across the IPC thread
        with bind_scene_progress_callback(lambda p, s: progress_events.append((p, s))):
            init_data = runner.init_scene(
                mode="code",
                scene_name="ParamBox",
                code=code,
            )
        proxy = SandboxSceneProxy(runner, init_data)
        assert proxy.name == "ParamBox"
        assert "length" in proxy.get_ui_spec()["params"]
        assert any(s == "Building box..." for _, s in progress_events)

        v0 = proxy.get_model().get_vertices()
        assert np.ptp(v0[:, 0]) == pytest.approx(20.0, abs=0.1)

        proxy.apply_params({"length": 50.0}, rebuild=True)
        v1 = proxy.get_model().get_vertices()
        assert np.ptp(v1[:, 0]) == pytest.approx(50.0, abs=0.1)

        action_progress = []
        with bind_scene_progress_callback(lambda p, s: action_progress.append((p, s))):
            proxy.invoke_action("double")
        assert any(s == "Building box..." for _, s in action_progress)
        v2 = proxy.get_model().get_vertices()
        assert np.ptp(v2[:, 0]) == pytest.approx(100.0, abs=0.1)
    finally:
        runner.close()


def test_sandbox_blocks_external_file_read_network_subprocess_and_dpg(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET_DATA", encoding="utf-8")

    # 1. Reading external file blocked
    code_read = f"""
from cad.scene import BoxModel
data = open({str(secret)!r}, "r").read()
model = BoxModel(10, 10, 10)
"""
    runner = SceneSandboxRunner(SandboxPolicy(tier="untrusted_py", timeout_s=20.0))
    try:
        with pytest.raises(SandboxSceneError) as exc_info:
            runner.init_scene(mode="code", code=code_read)
        assert "Blocked read" in str(exc_info.value) or exc_info.value.error_type == "PermissionError"
    finally:
        runner.close()

    # 2. Network / localhost blocked
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)
    try:
        code_net = f"""
import socket
s = socket.create_connection(("127.0.0.1", {port}), timeout=1.0)
"""
        runner = SceneSandboxRunner(SandboxPolicy(tier="untrusted_py", timeout_s=20.0))
        try:
            with pytest.raises(SandboxSceneError) as exc_info:
                runner.init_scene(mode="code", code=code_net)
            assert "Blocked network" in str(exc_info.value) or exc_info.value.error_type == "PermissionError"
        finally:
            runner.close()
    finally:
        srv.close()

    # 3. Subprocess blocked
    code_sub = """
import subprocess
subprocess.Popen(["cmd", "/c", "echo", "hi"])
"""
    runner = SceneSandboxRunner(SandboxPolicy(tier="untrusted_py", timeout_s=20.0))
    try:
        with pytest.raises(SandboxSceneError) as exc_info:
            runner.init_scene(mode="code", code=code_sub)
        assert "Blocked subprocess" in str(exc_info.value) or exc_info.value.error_type == "PermissionError"
    finally:
        runner.close()

    # 4. On Windows, worker runs trapped on an isolated hidden Win32 Desktop (cannot draw on user's desktop)
    if sys.platform == "win32":
        code_desk = """
import ctypes, ctypes.wintypes as wt
from cad.scene import BoxModel
u = ctypes.windll.user32
k = ctypes.windll.kernel32
u.GetThreadDesktop.restype = wt.HANDLE
h = u.GetThreadDesktop(k.GetCurrentThreadId())
buf = ctypes.create_unicode_buffer(256)
needed = wt.DWORD()
u.GetUserObjectInformationW(h, 2, buf, ctypes.sizeof(buf), ctypes.byref(needed))
desk_name = buf.value
assert desk_name.startswith("cad_sbx_"), f"Expected hidden desktop, got {desk_name!r}"
model = BoxModel(10, 10, 10)
"""
        runner = SceneSandboxRunner(SandboxPolicy(tier="untrusted_py", timeout_s=20.0))
        try:
            init_data = runner.init_scene(mode="code", code=code_desk)
            assert runner.backend_name in ("windows_appcontainer", "windows_desktop_job")
            assert init_data["model"] is not None
        finally:
            runner.close()


def test_sandbox_kills_infinite_loop_on_timeout():
    code_loop = """
while True:
    pass
"""
    runner = SceneSandboxRunner(SandboxPolicy(tier="untrusted_py", timeout_s=2.0))
    try:
        with pytest.raises(SandboxSceneError) as exc_info:
            runner.init_scene(mode="code", code=code_loop)
        assert exc_info.value.error_type == "TimeoutError"
    finally:
        runner.close()


def test_sandbox_loads_static_3d_asset_isolated(tmp_path):
    stl_path = tmp_path / "part.stl"
    box = BoxModel(length=15.0, width=15.0, height=15.0)
    from cad.core.io import CADExporter
    CADExporter.export(box, stl_path)

    policy = SandboxPolicy(
        tier="static_asset",
        read_only_files=(stl_path,),
        timeout_s=30.0,
    )
    runner = SceneSandboxRunner(policy=policy)
    try:
        init_data = runner.init_scene(mode="asset", scene_name=stl_path.stem, file_path=stl_path)
        proxy = SandboxSceneProxy(runner, init_data, source_path=stl_path)
        assert proxy.sandbox_tier == "static_asset"
        assert len(proxy.get_model().get_faces()) > 0
    finally:
        runner.close()


def test_portable_scoped_geometry_cache_ro_and_rw_layers(tmp_path):
    dir_a = tmp_path / "author_machine"
    dir_b = tmp_path / "recipient_machine"
    (dir_a / "assets").mkdir(parents=True)
    (dir_b / "assets").mkdir(parents=True)

    asset_a = dir_a / "assets" / "profile.txt"
    asset_b = dir_b / "assets" / "profile.txt"
    asset_a.write_text("identical_content", encoding="utf-8")
    asset_b.write_text("identical_content", encoding="utf-8")

    # Portable hash matches across two completely different absolute directories
    tok_a = _hash_argument(asset_a, root_dir=dir_a)
    tok_b = _hash_argument(asset_b, root_dir=dir_b)
    assert tok_a == tok_b
    assert tok_a.startswith("file_sha256:assets/profile.txt:")

    # Write into author's cache, then mount it as READ-ONLY alongside a fresh RW session cache
    prepacked_dir = dir_a / ".cad_cache"
    session_rw_dir = dir_b / "session_cache"
    box = BoxModel(length=12.0, width=12.0, height=12.0)

    c_author = GeometryCache(cache_dir=prepacked_dir, in_memory=False)
    c_author.set("scene:Demo:key1", box)

    npz_files = list(prepacked_dir.glob("*.npz"))
    assert len(npz_files) == 1
    v, f, nm, col = validate_npz_cache_file(npz_files[0])
    assert len(v) > 0 and len(f) > 0

    try:
        c_recipient = GeometryCache.configure_sandbox(
            write_dir=session_rw_dir,
            read_only_dirs=[prepacked_dir],
            root_dir=dir_b,
        )
        # Hits prepacked RO cache without touching compute_fn
        calls = [0]
        def _fail_compute():
            calls[0] += 1
            raise AssertionError("Should have hit prepacked RO cache!")

        hit = c_recipient.get_or_compute("scene:Demo:key1", _fail_compute)
        assert calls[0] == 0
        assert len(hit.get_faces()) == len(box.get_faces())

        # New entry writes only to ephemeral session_rw_dir, never mutates prepacked_dir
        c_recipient.set("scene:Demo:key2", box)
        assert len(list(prepacked_dir.glob("*.npz"))) == 1
        assert len(list(session_rw_dir.glob("*.npz"))) == 1
    finally:
        GeometryCache.reset_sandbox()


def test_sandbox_strict_isolates_under_dot_cad_tmp_and_sweeps_stale(tmp_path):
    from cad.scene.sandbox.runner import cleanup_stale_tmp_dirs
    from cad.scene.sandbox import load_sandboxed_scene_from_file
    from cad.scene.trust import add_trusted_project
    import os

    reg = tmp_path / "strict_trusted.json"
    proj = tmp_path / "strict_proj"
    proj.mkdir()
    add_trusted_project(proj, registry_path=reg)

    # Plant a stale leftover directory from a dead PID + an active directory for our own PID
    tmp_root = proj / ".cad" / "tmp"
    stale_dir = tmp_root / "run_99999999_deadbeef"
    alive_dir = tmp_root / f"run_{os.getpid()}_keepme"
    stale_dir.mkdir(parents=True)
    alive_dir.mkdir(parents=True)
    (stale_dir / "leftover.txt").write_text("old", encoding="utf-8")

    # 1. Strict mode sweeps stale dead-PID dir on startup, keeps alive PID dir,
    #    isolates TEMP/PROGRAMDATA/cwd under .cad/tmp/run_<pid>_*, and cleans up on close()
    scene_ok = proj / "ok_scene.py"
    scene_ok.write_text(
        "import os\n"
        "from cad.scene import BoxModel\n"
        "assert '.cad' in os.getcwd() and 'tmp' in os.getcwd()\n"
        "assert '.cad' in os.environ.get('TEMP', '')\n"
        "assert '.cad' in os.environ.get('PROGRAMDATA', '')\n"
        "model = BoxModel(10, 10, 10)\n",
        encoding="utf-8",
    )
    proxy = load_sandboxed_scene_from_file(scene_ok, registry_path=reg, strict=True, timeout_s=30.0)
    try:
        assert not stale_dir.exists(), "Stale dead-PID dir should be swept on session start"
        assert alive_dir.exists(), "Live PID dir must not be deleted"
        assert len(proxy.get_model().get_faces()) > 0
    finally:
        proxy.close()

    # Only our manually planted alive_dir should remain inside .cad/tmp
    remaining = [p.name for p in tmp_root.iterdir()]
    assert remaining == [alive_dir.name]

    # 2. In strict mode, even a Trusted Project Folder is read-only (cannot write to project root)
    scene_write = proj / "try_write.py"
    scene_write.write_text(
        f"from cad.scene import BoxModel\n"
        f"open({str(proj / 'mutated.txt')!r}, 'w').write('nope')\n"
        f"model = BoxModel(10, 10, 10)\n",
        encoding="utf-8",
    )
    with pytest.raises(SandboxSceneError) as exc_info:
        load_sandboxed_scene_from_file(scene_write, registry_path=reg, strict=True, timeout_s=45.0)
    assert "Blocked write" in str(exc_info.value) or exc_info.value.error_type == "PermissionError"
    assert not (proj / "mutated.txt").exists()


def test_sandbox_config_global_appdata_explicit_file_env_and_cli(tmp_path, monkeypatch):
    import argparse
    import json
    from cad.core.common.sandbox_config import (
        DEFAULT_SANDBOX_MAX_MEMORY_MB,
        DEFAULT_SANDBOX_TIMEOUT_S,
        add_sandbox_cli_args,
        apply_sandbox_cli_args,
        get_sandbox_config,
        reset_sandbox_config,
    )
    from cad.scene.loader import is_sandbox_enabled, set_sandbox_mode, set_sandbox_strict

    try:
        # Isolate global sandbox.json path for this test
        global_cfg = tmp_path / "appdata" / "sandbox.json"
        global_cfg.parent.mkdir(parents=True)
        monkeypatch.setenv("CAD_SANDBOX_CONFIG_PATH", str(global_cfg))

        reset_sandbox_config()
        base = get_sandbox_config()
        assert base.timeout_s == DEFAULT_SANDBOX_TIMEOUT_S
        assert base.max_memory_mb == DEFAULT_SANDBOX_MAX_MEMORY_MB
        assert base.max_cpu_s is None

        # 1. Host-owned global app-data sandbox.json is loaded automatically
        global_cfg.write_text(
            json.dumps({
                "timeout_s": 50.0,
                "max_memory_mb": 1024,
                "max_cpu_s": 25.0,
                "strict": True,
            }),
            encoding="utf-8",
        )
        # Even if a project directory contains cad.config.json trying to disable sandbox, it is ignored
        proj_cfg = tmp_path / "cad.config.json"
        proj_cfg.write_text(
            json.dumps({"sandbox": {"enabled": False, "timeout_s": 9999.0}}),
            encoding="utf-8",
        )
        monkeypatch.chdir(tmp_path)

        parser = argparse.ArgumentParser()
        add_sandbox_cli_args(parser)
        args_default = parser.parse_args([])
        applied = apply_sandbox_cli_args(args_default)
        assert is_sandbox_enabled() is True
        assert applied.timeout_s == 50.0
        assert applied.max_memory_mb == 1024
        assert applied.max_cpu_s == 25.0
        assert applied.strict is True

        # SandboxPolicy picks up active config automatically
        pol = SandboxPolicy()
        assert pol.timeout_s == 50.0
        assert pol.max_memory_mb == 1024
        assert pol.max_cpu_s == 25.0
        assert pol.strict is True

        # 2. Explicit --sandbox-config overrides global sandbox.json
        explicit_cfg = tmp_path / "custom_sandbox.json"
        explicit_cfg.write_text(json.dumps({"timeout_s": 30.0, "max_memory_mb": 768}), encoding="utf-8")
        args_file = parser.parse_args(["--sandbox-config", str(explicit_cfg)])
        applied_file = apply_sandbox_cli_args(args_file)
        assert applied_file.timeout_s == 30.0
        assert applied_file.max_memory_mb == 768
        assert applied_file.max_cpu_s == 25.0  # inherited from global

        # 3. CLI flags override both global and --sandbox-config
        args_cli = parser.parse_args([
            "--sandbox-config", str(explicit_cfg),
            "--sandbox-timeout", "15",
            "--sandbox-max-memory", "512",
            "--sandbox-max-cpu-time", "10",
            "--sandbox-max-cpu-count", "3",
        ])
        applied_cli = apply_sandbox_cli_args(args_cli)
        assert applied_cli.timeout_s == 15.0
        assert applied_cli.max_memory_mb == 512
        assert applied_cli.max_cpu_s == 10.0
        assert applied_cli.max_cpu_count == 3

        # 4. Env vars override on live read
        monkeypatch.setenv("CAD_SANDBOX_MAX_MEMORY_MB", "640")
        assert get_sandbox_config().max_memory_mb == 640
    finally:
        reset_sandbox_config()
        set_sandbox_mode(False)
        set_sandbox_strict(False)


def test_dynamic_memory_default_scales_with_system_ram():
    from cad.core.common.sandbox_config import (
        SandboxConfig,
        compute_memory_limit_mb,
        get_total_system_memory_mb,
    )

    # Pure unclamped percentage math (100% / <=0 -> unlimited 0)
    assert compute_memory_limit_mb(100.0, total_mb=16384) == 0
    assert compute_memory_limit_mb(0.0, total_mb=16384) == 0
    assert compute_memory_limit_mb(25.0, total_mb=1024) == 256
    assert compute_memory_limit_mb(12.5, total_mb=1024) == 128
    assert compute_memory_limit_mb(25.0, total_mb=16384) == 4096
    assert compute_memory_limit_mb(25.0, total_mb=131072) == 32768
    # Unavailable detection falls back cleanly
    assert compute_memory_limit_mb(25.0, total_mb=0, fallback_mb=2048) == 2048

    detected = get_total_system_memory_mb()
    assert detected is None or detected > 0

    # Per-profile defaults
    cfg = SandboxConfig()
    trusted = cfg.resolve_for(tier="trusted_project", strict=False, total_mb=16384)
    untrusted = cfg.resolve_for(tier="untrusted_py", strict=False, total_mb=16384)
    strict = cfg.resolve_for(tier="trusted_project", strict=True, total_mb=16384)

    assert trusted.profile == "trusted"
    assert trusted.max_memory_mb == 0
    assert trusted.timeout_s is None

    assert untrusted.profile == "untrusted"
    assert untrusted.max_memory_mb == 4096
    assert untrusted.timeout_s == 1800.0

    assert strict.profile == "strict"
    assert strict.max_memory_mb == 2048
    assert strict.timeout_s == 300.0

    # Single-file per-profile overrides
    cfg.apply_mapping({
        "profiles": {
            "trusted": {"max_memory_percent": 50, "timeout_s": 600},
            "untrusted": {"max_memory_mb": 1536, "timeout_s": 900},
            "strict": {"max_memory_percent": 10, "timeout_s": 120},
        }
    })
    assert cfg.resolve_for(tier="trusted_project", total_mb=16384).max_memory_mb == 8192
    assert cfg.resolve_for(tier="trusted_project", total_mb=16384).timeout_s == 600.0
    assert cfg.resolve_for(tier="untrusted_py", total_mb=16384).max_memory_mb == 1536
    assert cfg.resolve_for(tier="untrusted_py", total_mb=16384).timeout_s == 900.0
    assert cfg.resolve_for(tier="untrusted_py", strict=True, total_mb=10000).max_memory_mb == 1000
    assert cfg.resolve_for(tier="untrusted_py", strict=True, total_mb=10000).timeout_s == 120.0

    # SandboxPolicy picks the right profile automatically
    pol_trusted = SandboxPolicy(tier="trusted_project", strict=False)
    pol_untrusted = SandboxPolicy(tier="untrusted_py", strict=False)
    pol_strict = SandboxPolicy(tier="trusted_project", strict=True)
    assert pol_trusted.max_memory_mb == 0 and pol_trusted.timeout_s is None and pol_trusted.max_cpu_percent == 100.0
    assert pol_untrusted.timeout_s == 1800.0 and pol_untrusted.max_cpu_percent == 50.0
    assert pol_strict.timeout_s == 300.0 and pol_strict.max_cpu_percent == 25.0


def test_per_profile_cpu_percent_and_thread_budget():
    from cad.core.common.sandbox_config import (
        SandboxConfig,
        compute_cpu_thread_limit,
        resolve_cpu_limits,
    )
    from cad.scene.sandbox.backends.base import build_minimal_env

    # 16 logical CPUs (e.g. 8 physical + HT): 100% -> None (all), 50% -> 8, 25% -> 4
    assert compute_cpu_thread_limit(100.0, logical_cpus=16) is None
    assert compute_cpu_thread_limit(0.0, logical_cpus=16) is None
    assert compute_cpu_thread_limit(50.0, logical_cpus=16) == 8
    assert compute_cpu_thread_limit(25.0, logical_cpus=16) == 4
    # 8 logical CPUs (non-HT): 50% -> 4, 25% -> 2
    assert compute_cpu_thread_limit(50.0, logical_cpus=8) == 4
    assert compute_cpu_thread_limit(25.0, logical_cpus=8) == 2
    # Low-core machine floors at 1
    assert compute_cpu_thread_limit(25.0, logical_cpus=2) == 1

    # max_cpu_count takes priority over max_cpu_percent
    assert resolve_cpu_limits(50.0, max_cpu_count=4, logical_cpus=16) == (4, 25.0)
    assert resolve_cpu_limits(25.0, max_cpu_count=0, logical_cpus=16) == (None, 100.0)
    assert resolve_cpu_limits(50.0, max_cpu_count=None, logical_cpus=16) == (8, 50.0)

    cfg = SandboxConfig()
    assert cfg.resolve_for(tier="trusted_project").max_cpu_percent == 100.0
    assert cfg.resolve_for(tier="untrusted_py").max_cpu_percent == 50.0
    assert cfg.resolve_for(tier="trusted_project", strict=True).max_cpu_percent == 25.0

    cfg.apply_mapping({"profiles": {"untrusted": {"max_cpu_percent": 40, "max_cpu_count": 2}}})
    resolved_u = cfg.resolve_for(tier="untrusted_py")
    assert resolved_u.max_cpu_percent == 40.0
    assert resolved_u.max_cpu_count == 2

    env_full = build_minimal_env(max_cpu_percent=100.0)
    assert "OMP_NUM_THREADS" not in env_full
    env_half = build_minimal_env(max_cpu_percent=50.0)
    assert "OMP_NUM_THREADS" in env_half
    assert env_half["CAD_SANDBOX_MAX_THREADS"] == env_half["OMP_NUM_THREADS"]
    # max_cpu_count overrides max_cpu_percent in env
    env_override = build_minimal_env(max_cpu_percent=25.0, max_cpu_count=0)
    assert "OMP_NUM_THREADS" not in env_override


def test_worker_termination_diagnostics_include_exit_code_and_oom_hint():
    from cad.scene.sandbox.runner import _format_worker_termination

    pol = SandboxPolicy(tier="trusted_project", max_memory_mb=2048, timeout_s=120.0, max_cpu_s=30.0)

    # Windows NTSTATUS OOM
    msg_win = _format_worker_termination(
        EOFError("IPC stream closed unexpectedly."), -1073741801, "", pol, platform_name="win32"
    )
    assert "0xC0000017" in msg_win
    assert "STATUS_NO_MEMORY" in msg_win
    assert "2048 MiB" in msg_win
    assert "--sandbox-max-memory" in msg_win

    # Linux SIGKILL (137 from bwrap wrapper) and SIGSYS (31)
    msg_linux_oom = _format_worker_termination(
        EOFError("IPC stream closed unexpectedly."), 137, "", pol, platform_name="linux"
    )
    assert "SIGKILL" in msg_linux_oom
    assert "--sandbox-max-memory" in msg_linux_oom

    msg_linux_sys = _format_worker_termination(
        EOFError("IPC stream closed unexpectedly."), -31, "blocked", pol, platform_name="linux"
    )
    assert "SIGSYS" in msg_linux_sys

    # macOS SIGBUS (10) and SIGXCPU (24)
    msg_mac_bus = _format_worker_termination(
        EOFError("IPC stream closed unexpectedly."), -10, "bus error", pol, platform_name="darwin"
    )
    assert "SIGBUS" in msg_mac_bus

    msg_mac_cpu = _format_worker_termination(
        EOFError("IPC stream closed unexpectedly."), -24, "", pol, platform_name="darwin"
    )
    assert "SIGXCPU" in msg_mac_cpu
    assert "--sandbox-max-cpu-time" in msg_mac_cpu


def test_sandbox_config_toml_env_and_edge_cases(tmp_path, monkeypatch):
    import argparse
    import json
    import os
    import sys
    from cad.core.common.sandbox_config import (
        SandboxConfig,
        _parse_bool,
        _parse_timeout,
        add_sandbox_cli_args,
        apply_sandbox_cli_args,
        configure_sandbox,
        get_sandbox_config,
        get_total_system_memory_mb,
        load_sandbox_config_file,
        reset_sandbox_config,
    )
    from cad.scene.loader import is_sandbox_enabled, set_sandbox_mode, set_sandbox_strict

    # _parse_bool & _parse_timeout edge cases
    assert _parse_bool(None) is None
    assert _parse_bool(True) is True
    assert _parse_bool("yes") is True
    assert _parse_bool("off") is False
    assert _parse_bool("maybe") is None
    assert _parse_timeout(None) is None
    assert _parse_timeout("unlimited") is None
    assert _parse_timeout(0) is None
    assert _parse_timeout(0.1) == 0.5

    # Missing, empty, and TOML config files
    assert load_sandbox_config_file(tmp_path / "missing.json") == {}
    empty_file = tmp_path / "empty.toml"
    empty_file.write_text("", encoding="utf-8")
    assert load_sandbox_config_file(empty_file) == {}

    toml_file = tmp_path / "sandbox.toml"
    toml_file.write_text(
        "[sandbox]\n"
        "strict = true\n"
        "cache_quota_mb = 64\n"
        "max_processes = 2\n"
        "max_cpu_time_s = 45\n"
        "max_memory_percent = 50\n"
        "[sandbox.trusted]\n"
        "timeout_s = 0\n"
        "max_cpu_count = 4\n"
        "max_cpu_time_s = 90\n",
        encoding="utf-8",
    )
    parsed = load_sandbox_config_file(toml_file)
    assert parsed["strict"] is True
    cfg = SandboxConfig()
    cfg.apply_mapping(parsed)
    assert cfg.strict is True
    assert cfg.cache_quota_bytes == 64 * 1024 * 1024
    assert cfg.max_processes == 2
    assert cfg.max_cpu_s == 45.0
    cfg.apply_mapping({"cache_quota_bytes": 123456, "max_cpu_s": 0})
    assert cfg.cache_quota_bytes == 123456
    assert cfg.max_cpu_s is None

    # POSIX sysconf branch for get_total_system_memory_mb
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "sysconf", lambda name: 4096 if name == "SC_PAGE_SIZE" else 1024 * 1024, raising=False)
    assert get_total_system_memory_mb() == 4096

    # Env vars (valid + invalid values ignored)
    monkeypatch.setenv("CAD_SANDBOX_TIMEOUT_S", "42")
    monkeypatch.setenv("CAD_SANDBOX_MAX_MEMORY_MB", "768")
    monkeypatch.setenv("CAD_SANDBOX_MAX_CPU_PERCENT", "33")
    monkeypatch.setenv("CAD_SANDBOX_MAX_CPU_COUNT", "2")
    monkeypatch.setenv("CAD_SANDBOX_MAX_CPU_TIME_S", "12")
    monkeypatch.setenv("CAD_SANDBOX_MAX_PROCESSES", "3")
    monkeypatch.setenv("CAD_SANDBOX_STRICT", "true")
    cfg_env = SandboxConfig()
    cfg_env.apply_env()
    assert cfg_env.timeout_s == 42.0
    assert cfg_env.max_memory_mb == 768
    assert cfg_env.max_cpu_percent == 33.0
    assert cfg_env.max_cpu_count == 2
    assert cfg_env.max_cpu_s == 12.0
    assert cfg_env.max_processes == 3
    assert cfg_env.strict is True

    monkeypatch.setenv("CAD_SANDBOX_TIMEOUT_S", "bad")
    monkeypatch.setenv("CAD_SANDBOX_MAX_MEMORY_MB", "bad")
    monkeypatch.setenv("CAD_SANDBOX_MAX_CPU_PERCENT", "bad")
    monkeypatch.setenv("CAD_SANDBOX_MAX_CPU_COUNT", "bad")
    monkeypatch.setenv("CAD_SANDBOX_MAX_CPU_TIME_S", "bad")
    monkeypatch.setenv("CAD_SANDBOX_MAX_PROCESSES", "bad")
    cfg_env2 = SandboxConfig()
    cfg_env2.apply_env()  # must not raise

    # configure_sandbox + apply_sandbox_cli_args with enabled=false in explicit config
    try:
        reset_sandbox_config()
        configure_sandbox(max_cpu_percent=60.0, max_cpu_count=2, max_processes=2)
        dis_cfg = tmp_path / "disabled.json"
        dis_cfg.write_text(json.dumps({"enabled": False}), encoding="utf-8")
        parser = argparse.ArgumentParser()
        add_sandbox_cli_args(parser)
        help_text = parser.format_help()
        assert "--sandbox-strict" in help_text and "--sandbox-max-memory" in help_text
        args = parser.parse_args(["--sandbox-config", str(dis_cfg)])
        apply_sandbox_cli_args(args)
        assert is_sandbox_enabled() is False
        assert get_sandbox_config().strict is True  # from env CAD_SANDBOX_STRICT=true
    finally:
        reset_sandbox_config()
        set_sandbox_mode(False)
        set_sandbox_strict(False)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows AppContainer kernel isolation test")
def test_windows_appcontainer_blocks_raw_win32_file_and_network(tmp_path):
    """Verify Windows AppContainer kernel-blocks raw ctypes CreateFileW and sockets even if Python audit hooks are bypassed."""
    secret = tmp_path / "host_secret_outside_sandbox.txt"
    secret.write_text("TOP_SECRET_KERNEL_TEST", encoding="utf-8")

    code = f"""
import ctypes
from cad.scene import BaseScene, BoxModel

class ProbeScene(BaseScene):
    name = "AppContainerProbe"
    def __init__(self):
        super().__init__()
        # Call raw Win32 CreateFileW directly via ctypes (bypasses Python open() audit hook!)
        h = ctypes.windll.kernel32.CreateFileW(
            {str(secret)!r},
            0x80000000,  # GENERIC_READ
            1,           # FILE_SHARE_READ
            None,
            3,           # OPEN_EXISTING
            0,
            None,
        )
        err = ctypes.windll.kernel32.GetLastError()
        if h not in (-1, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF):
            ctypes.windll.kernel32.CloseHandle(h)
            raise RuntimeError(f"AppContainer FAILED: raw CreateFileW succeeded with handle={{h}}")
        if err != 5:  # ERROR_ACCESS_DENIED
            raise RuntimeError(f"Expected ERROR_ACCESS_DENIED (5), got {{err}}")
        self.model = BoxModel(10.0, 10.0, 10.0)
"""
    runner = SceneSandboxRunner(SandboxPolicy(tier="untrusted_py", timeout_s=30.0))
    try:
        init_data = runner.init_scene(mode="code", scene_name="AppContainerProbe", code=code)
        assert runner._proc is not None
        assert runner._proc.backend_name == "windows_appcontainer"
        assert runner.isolation_warning is None
        assert init_data["model"] is not None
    finally:
        runner.close()


def test_visible_warnings_on_weakened_or_disabled_sandbox(tmp_path, monkeypatch, capsys):
    """Verify visible stderr & proxy banner warnings whenever container isolation is weakened or disabled."""
    import argparse
    from cad.core.common.sandbox_config import add_sandbox_cli_args, apply_sandbox_cli_args, reset_sandbox_config
    from cad.scene.loader import load_scene_from_code, set_sandbox_mode, set_sandbox_strict
    from cad.scene.sandbox.backends.base import ProcessFallbackBackend
    from cad.scene.sandbox.entry import load_sandboxed_scene_from_code

    simple_code = """
from cad.scene import BaseScene, BoxModel
class WarnProbe(BaseScene):
    name = "WarnProbe"
    def __init__(self):
        super().__init__()
        self.model = BoxModel(5.0, 5.0, 5.0)
"""
    # 1. ProcessFallbackBackend always warns on stderr AND surfaces warning_banner on proxy
    capsys.readouterr()
    proxy = load_sandboxed_scene_from_code(
        simple_code,
        name="WarnProbe",
        timeout_s=30.0,
        backend=ProcessFallbackBackend(),
    )
    try:
        err = capsys.readouterr().err
        assert "[WARN] [Sandbox]" in err
        assert "reduced safety mode" in err.lower()
        assert proxy.isolation_warning is not None
        assert proxy.warning_banner is not None
        assert "reduced safety mode" in proxy.warning_banner.lower()
    finally:
        proxy.close()

    # 2. On Windows, intentionally disabling AppContainer via env var emits visible warning
    if sys.platform == "win32":
        monkeypatch.setenv("CAD_SANDBOX_DISABLE_APPCONTAINER", "1")
        capsys.readouterr()
        proxy_win = load_sandboxed_scene_from_code(simple_code, name="WarnProbeWin", timeout_s=30.0)
        try:
            err = capsys.readouterr().err
            assert proxy_win.sandbox_backend == "windows_desktop_job"
            assert "[WARN] [Sandbox]" in err
            assert "CAD_SANDBOX_DISABLE_APPCONTAINER" in err
            assert proxy_win.isolation_warning is not None
            assert proxy_win.warning_banner is not None
            assert "reduced safety mode" in proxy_win.warning_banner.lower()
        finally:
            proxy_win.close()
        monkeypatch.delenv("CAD_SANDBOX_DISABLE_APPCONTAINER", raising=False)

    # 3. Intentionally disabling sandbox via --unsafe-no-sandbox emits visible warning
    try:
        reset_sandbox_config()
        parser = argparse.ArgumentParser()
        add_sandbox_cli_args(parser)
        args = parser.parse_args(["--unsafe-no-sandbox"])
        capsys.readouterr()
        apply_sandbox_cli_args(args)
        err = capsys.readouterr().err
        assert "[WARN] [Sandbox]" in err
        assert "safety sandbox is off" in err.lower()

        # 4. Loading scene unsandboxed emits visible warning
        capsys.readouterr()
        load_scene_from_code(simple_code, name="UnsandboxedProbe", sandbox=False)
        err2 = capsys.readouterr().err
        assert "[WARN] [Sandbox]" in err2
        assert "safety sandbox off" in err2.lower()
    finally:
        reset_sandbox_config()
        set_sandbox_mode(True)
        set_sandbox_strict(False)




