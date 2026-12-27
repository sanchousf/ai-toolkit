"""
Tests for Trusted Project Folders, broad-path guardrails, Windows Mark-of-the-Web
downgrade, .cadpkg packing/unpacking, zip-slip protection, prepacked cache hits,
and host-side tweak & save workflows.
"""

from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path
import numpy as np
import pytest

from cad.scene.package import (
    extract_package_to_session,
    pack_project,
    save_package_tweaks,
    unpack_package,
)
from cad.scene.project_cli import init_trusted_project, run_project_cli, run_trust_cli
from cad.scene.sandbox import (
    SandboxSceneError,
    load_sandboxed_scene_from_file,
)
from cad.scene.trust import (
    add_trusted_project,
    find_trusted_project_root,
    has_mark_of_the_web,
    list_trusted_projects,
    remove_trusted_project,
    validate_trustable_directory,
)


def test_trust_registry_guardrails_and_crud(tmp_path):
    reg = tmp_path / "trusted_projects.json"

    # Reject home directory & filesystem root
    with pytest.raises(ValueError):
        validate_trustable_directory(Path.home())
    with pytest.raises(ValueError):
        validate_trustable_directory(Path(tmp_path.anchor))

    # Reject directory containing .ssh
    ssh_dir = tmp_path / "has_ssh"
    (ssh_dir / ".ssh").mkdir(parents=True)
    with pytest.raises(ValueError):
        validate_trustable_directory(ssh_dir)

    # Valid project directory CRUD
    proj = tmp_path / "my_robot"
    proj.mkdir()
    added = add_trusted_project(proj, registry_path=reg)
    assert added == proj.resolve()
    assert proj.resolve() in list_trusted_projects(registry_path=reg)
    assert find_trusted_project_root(proj / "scenes" / "a.py", registry_path=reg) == proj.resolve()

    assert remove_trusted_project(proj, registry_path=reg) is True
    assert find_trusted_project_root(proj / "scenes" / "a.py", registry_path=reg) is None


def test_project_init_pack_tweak_save_and_unpack(tmp_path, monkeypatch):
    reg = tmp_path / "trusted.json"
    monkeypatch.setenv("CAD_TRUST_REGISTRY_PATH", str(reg))

    # 1. Init new project via CLI helper
    proj_dir = tmp_path / "enclosure_proj"
    init_trusted_project(proj_dir, name="Enclosure", trust=True, registry_path=reg)
    assert (proj_dir / "cad_project.json").is_file()
    assert (proj_dir / "scenes" / "main.py").is_file()
    assert find_trusted_project_root(proj_dir / "scenes" / "main.py", registry_path=reg) == proj_dir.resolve()

    # Refuses to init over a non-empty directory
    with pytest.raises(ValueError):
        init_trusted_project(proj_dir, registry_path=reg)

    # 2. Load from Trusted Project Folder (scoped sandbox)
    proxy = load_sandboxed_scene_from_file(proj_dir / "scenes" / "main.py", registry_path=reg, timeout_s=30.0)
    try:
        assert proxy.sandbox_tier == "trusted_project"
        assert proxy.get_params()["width"] == pytest.approx(40.0)
    finally:
        proxy.close()

    # 3. Pack into .cadpkg
    pkg_path = pack_project(proj_dir, tmp_path / "enclosure.cadpkg", include_cache=True)
    assert pkg_path.is_file()

    # 4. Open .cadpkg in Package Sandbox, tweak width -> 85.0, and Save Copy As
    pkg_proxy = load_sandboxed_scene_from_file(pkg_path, timeout_s=30.0)
    try:
        assert pkg_proxy.sandbox_tier == "package"
        pkg_proxy.apply_params({"width": 85.0}, rebuild=True)
        v_tweaked = pkg_proxy.get_model().get_vertices()
        assert np.ptp(v_tweaked[:, 0]) == pytest.approx(85.0, abs=0.1)

        saved_copy = save_package_tweaks(
            pkg_path,
            pkg_proxy.scene_key,
            pkg_proxy.get_params(),
            output_path=tmp_path / "enclosure_custom.cadpkg",
        )
    finally:
        pkg_proxy.close()

    # 5. Re-open saved copy -> width=85.0 automatically applied, still fully sandboxed
    reopened = load_sandboxed_scene_from_file(saved_copy, timeout_s=30.0)
    try:
        assert reopened.sandbox_tier == "package"
        assert reopened.get_params()["width"] == pytest.approx(85.0)
        v_reopened = reopened.get_model().get_vertices()
        assert np.ptp(v_reopened[:, 0]) == pytest.approx(85.0, abs=0.1)
    finally:
        reopened.close()

    # 6. Unpack to a clean directory for code editing
    unpacked_dir = tmp_path / "unpacked_enclosure"
    unpack_package(saved_copy, unpacked_dir)
    assert (unpacked_dir / "scenes" / "main.py").is_file()
    assert (unpacked_dir / "params.json").is_file()


def test_cadpkg_rejects_zip_slip(tmp_path):
    evil_pkg = tmp_path / "evil.cadpkg"
    with zipfile.ZipFile(evil_pkg, "w") as zf:
        zf.writestr("../../escaped.py", "print('pwned')")

    with pytest.raises(ValueError, match="zip-slip"):
        extract_package_to_session(evil_pkg)

    with pytest.raises(ValueError, match="zip-slip"):
        unpack_package(evil_pkg, tmp_path / "out")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows NTFS Zone.Identifier test")
def test_windows_mark_of_the_web_downgrades_trusted_file(tmp_path):
    reg = tmp_path / "trusted.json"
    proj = tmp_path / "trusted_proj"
    proj.mkdir()
    add_trusted_project(proj, registry_path=reg)

    # Create a secret sibling file inside the trusted project
    (proj / "project_secret.txt").write_text("SECRET_IN_PROJECT", encoding="utf-8")

    # Drop a downloaded script tagged with Mark of the Web (ZoneId=3) inside the trusted folder
    downloaded = proj / "downloaded_scene.py"
    downloaded.write_text(
        f"from cad.scene import BoxModel\n"
        f"open({str(proj / 'project_secret.txt')!r}).read()\n"
        f"model = BoxModel(10, 10, 10)\n",
        encoding="utf-8",
    )
    # Write NTFS Zone.Identifier alternate data stream
    with open(f"{downloaded}:Zone.Identifier", "w", encoding="utf-8") as ads:
        ads.write("[ZoneTransfer]\nZoneId=3\n")

    assert has_mark_of_the_web(downloaded) is True

    # Loading it must downgrade to untrusted_py (Zero-FS), blocking the read of project_secret.txt!
    with pytest.raises(SandboxSceneError) as exc_info:
        load_sandboxed_scene_from_file(downloaded, registry_path=reg, timeout_s=20.0)
    assert "Blocked read" in str(exc_info.value) or exc_info.value.error_type == "PermissionError"


def test_project_and_trust_cli_commands(tmp_path, monkeypatch):
    reg = tmp_path / "cli_trusted.json"
    monkeypatch.setenv("CAD_TRUST_REGISTRY_PATH", str(reg))

    proj = tmp_path / "cli_proj"
    assert run_project_cli(["init", str(proj)]) == 0
    assert run_trust_cli(["list"]) == 0
    assert run_project_cli(["pack", str(proj), "-o", str(tmp_path / "cli_proj.cadpkg")]) == 0
    assert (tmp_path / "cli_proj.cadpkg").is_file()
    assert run_project_cli(["unpack", str(tmp_path / "cli_proj.cadpkg"), str(tmp_path / "cli_unpacked")]) == 0
    assert run_trust_cli(["remove", str(proj)]) == 0
    # Removing again prints info and returns 0
    assert run_trust_cli(["remove", str(proj)]) == 0
    # Empty list returns 0
    assert run_trust_cli(["list"]) == 0

    # Unpack with --trust registers unpacked dir
    assert run_project_cli([
        "unpack", str(tmp_path / "cli_proj.cadpkg"), str(tmp_path / "cli_unpacked_trusted"), "--trust"
    ]) == 0
    assert len(list_trusted_projects(registry_path=reg)) == 1

    # Non-interactive `cad trust add` on non-empty dir without --yes fails; with --yes succeeds
    existing = tmp_path / "existing_non_empty"
    existing.mkdir()
    (existing / "a.py").write_text("x = 1", encoding="utf-8")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert run_trust_cli(["add", str(existing)]) == 1
    assert run_trust_cli(["add", str(existing), "--yes"]) == 0

    # Interactive prompt decline vs accept
    existing2 = tmp_path / "existing_interactive"
    existing2.mkdir()
    (existing2 / "b.py").write_text("x = 2", encoding="utf-8")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    assert run_trust_cli(["add", str(existing2)]) == 1
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    assert run_trust_cli(["add", str(existing2)]) == 0

    # Error handling in CLIs
    assert run_project_cli(["init", str(existing)]) == 1  # non-empty target
    assert run_trust_cli(["add", str(Path.home())]) == 1  # broad dir rejected


def test_package_validation_and_error_edge_cases(tmp_path):
    import json
    from cad.scene.package import (
        CADPKG_FORMAT_SIGNATURE,
        _is_safe_member_name,
        _is_zip_symlink,
        _sanitize_param_values,
        pack_project,
        save_package_tweaks,
        unpack_package,
    )

    assert _is_safe_member_name("") is False
    assert _is_safe_member_name("a\x00b") is False
    assert _is_safe_member_name("/etc/passwd") is False
    assert _is_safe_member_name("C:/Windows/win.ini") is False
    assert _is_safe_member_name("scenes/main.py:Zone.Identifier") is False
    assert _is_safe_member_name("scenes/CON.py") is False
    assert _is_safe_member_name("scenes/NUL") is False
    assert _is_safe_member_name("a/../b") is False
    assert _is_safe_member_name("scenes/main.py") is True

    # _sanitize_param_values filters non-primitive / private keys cleanly
    san = _sanitize_param_values({
        "w": 10.5,
        "flag": True,
        "name": "ok",
        "col": (255, 0, 0, 255),
        "bad_obj": object(),
        "": 1,
    })
    assert san["w"] == 10.5 and san["flag"] is True and san["col"] == [255, 0, 0, 255]
    assert "bad_obj" not in san and "" not in san

    # Symlink entry inside zip is blocked
    sym_pkg = tmp_path / "sym.cadpkg"
    with zipfile.ZipFile(sym_pkg, "w") as zf:
        zi = zipfile.ZipInfo("link.py")
        zi.external_attr = (0o120777 << 16)
        assert _is_zip_symlink(zi) is True
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ValueError, match="Symlink"):
        extract_package_to_session(sym_pkg)

    # pack_project validation errors
    with pytest.raises(ValueError, match="does not exist"):
        pack_project(tmp_path / "nonexistent")
    empty_proj = tmp_path / "empty_proj"
    empty_proj.mkdir()
    with pytest.raises(ValueError, match="No .py scene files"):
        pack_project(empty_proj)

    valid_proj = tmp_path / "valid_proj"
    init_trusted_project(valid_proj, trust=False)
    # Add a cache .npz file to exercise include_cache=True + __pycache__ skip
    (valid_proj / "scenes" / "__pycache__").mkdir(exist_ok=True)
    (valid_proj / "scenes" / "__pycache__" / "skip.pyc").write_bytes(b"pyc")
    cache_dir = valid_proj / ".cad" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "entry.npz").write_bytes(b"npzdata")

    with pytest.raises(ValueError, match="entry_scene"):
        pack_project(valid_proj, entry_scene="scenes/missing.py")

    # Auto-appends .cadpkg extension when omitted
    pkg = pack_project(
        valid_proj,
        tmp_path / "custom_out",
        include_cache=True,
        entry_scene="scenes/main.py",
        name="CustomPkg",
    )
    assert pkg.suffix == ".cadpkg" and pkg.is_file()

    # In-place save_package_tweaks + second update (merges existing params.json) + output_path + missing pkg
    updated = save_package_tweaks(pkg, "scenes/main.py", {"width": 75.0})
    assert updated == pkg.resolve()
    updated2 = save_package_tweaks(pkg, "scenes/main.py", {"depth": 45.0}, output_path=tmp_path / "copy_tweaked")
    assert updated2.suffix == ".cadpkg" and updated2.is_file()
    with pytest.raises(FileNotFoundError):
        save_package_tweaks(tmp_path / "nope.cadpkg", "scenes/main.py", {"w": 1})

    # Unpack errors: missing package, non-empty dest
    with pytest.raises(FileNotFoundError):
        unpack_package(tmp_path / "missing.cadpkg", tmp_path / "out_missing")
    non_empty_dest = tmp_path / "non_empty_dest"
    non_empty_dest.mkdir()
    (non_empty_dest / "file.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="not empty"):
        unpack_package(pkg, non_empty_dest)

    # Missing package for extract_package_to_session
    with pytest.raises(FileNotFoundError):
        extract_package_to_session(tmp_path / "nope.cadpkg")

    # Package without manifest.json fails
    no_manifest_pkg = tmp_path / "no_manifest.cadpkg"
    with zipfile.ZipFile(no_manifest_pkg, "w") as zf:
        zf.writestr("readme.txt", "hello")
    with pytest.raises(ValueError, match="missing manifest.json"):
        extract_package_to_session(no_manifest_pkg)

    # Package with wrong/missing format signature in manifest.json fails
    foreign_zip = tmp_path / "foreign.cadpkg"
    with zipfile.ZipFile(foreign_zip, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"schema_version": 1, "name": "OtherApp"}))
    with pytest.raises(ValueError, match="format signature"):
        extract_package_to_session(foreign_zip)

    # Package with manifest.json pointing to missing entry_scene fails
    no_scenes_pkg = tmp_path / "no_scenes.cadpkg"
    with zipfile.ZipFile(no_scenes_pkg, "w") as zf:
        zf.writestr(
            "manifest.json",
            json.dumps({"format": CADPKG_FORMAT_SIGNATURE, "schema_version": 1, "name": "Empty", "entry_scene": "scenes/main.py"}),
        )
    with pytest.raises(ValueError, match="entry_scene not found"):
        extract_package_to_session(no_scenes_pkg)

    # Package with manifest.json (no entry_scene) and no .py files fails
    empty_scenes_pkg = tmp_path / "empty_scenes.cadpkg"
    with zipfile.ZipFile(empty_scenes_pkg, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"format": CADPKG_FORMAT_SIGNATURE, "schema_version": 1, "name": "Empty2"}))
    with pytest.raises(ValueError, match="entry_scene not found"):
        extract_package_to_session(empty_scenes_pkg)

    # Archive bomb limits: max file count & max uncompressed bytes
    from unittest.mock import patch as _patch
    with _patch("cad.scene.package.MAX_PACKAGE_FILES", 1):
        with pytest.raises(ValueError, match="maximum file count"):
            extract_package_to_session(pkg)
    with _patch("cad.scene.package.MAX_PACKAGE_UNCOMPRESSED_BYTES", 5):
        with pytest.raises(ValueError, match="uncompressed size"):
            extract_package_to_session(pkg)

    # Configurable package_max_mb via SandboxConfig (0 = unlimited)
    from cad.core.common.sandbox_config import configure_sandbox, get_sandbox_config, reset_sandbox_config
    try:
        configure_sandbox(package_max_mb=0)
        assert get_sandbox_config().package_max_bytes == 0
        configure_sandbox(package_max_mb=8192)
        assert get_sandbox_config().package_max_bytes == 8192 * 1024 * 1024
    finally:
        reset_sandbox_config()

    # Package with invalid params.json still extracts cleanly (ignores bad params.json)
    bad_params_pkg = tmp_path / "bad_params.cadpkg"
    with zipfile.ZipFile(bad_params_pkg, "w") as zf:
        zf.writestr(
            "manifest.json",
            json.dumps({"format": CADPKG_FORMAT_SIGNATURE, "schema_version": 1, "name": "BadP", "entry_scene": "scenes/only.py"}),
        )
        zf.writestr("scenes/only.py", "from cad.scene import BoxModel\nmodel = BoxModel(5, 5, 5)\n")
        zf.writestr("params.json", "{not json")
    ext_bad = extract_package_to_session(bad_params_pkg)
    try:
        assert ext_bad.entry_scene_path.name == "only.py"
        assert ext_bad.saved_params == {}
    finally:
        ext_bad.cleanup()

    # Extract pkg (which has a corrupt prepacked .npz) -> corrupt entry is safely dropped
    ext_corrupt = extract_package_to_session(pkg)
    try:
        assert ext_corrupt.prepacked_cache_dir is not None
        assert not (ext_corrupt.prepacked_cache_dir / "entry.npz").exists()
    finally:
        ext_corrupt.cleanup()

    # save_package_tweaks with invalid existing params.json + session_cache_dir (valid + corrupt .npz)
    sess_cache = tmp_path / "sess_cache"
    sess_cache.mkdir()
    import numpy as np
    np.savez(
        sess_cache / "valid.npz",
        vertices=np.zeros((3, 3), dtype=np.float32),
        faces=np.array([[0, 1, 2]], dtype=np.int32),
    )
    (sess_cache / "broken.npz").write_bytes(b"corrupt")
    recovered = save_package_tweaks(bad_params_pkg, "scenes/only.py", {"size": 9.0}, session_cache_dir=sess_cache)
    assert recovered == bad_params_pkg.resolve()


def test_viewer_opening_cadpkg_lists_all_package_scenes_and_no_repo_demos(tmp_path):
    """Opening a multi-scene .cadpkg must show all package scenes (entry first) and no bundled repo demos."""
    from cad.view import SceneViewerApp

    proj = tmp_path / "multi_scene_proj"
    init_trusted_project(proj, name="Main Part", trust=False)
    (proj / "scenes" / "second.py").write_text(
        "from cad.scene import BaseScene, BoxModel\n"
        "class SecondScene(BaseScene):\n"
        "    name = 'Second Part'\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.model = BoxModel(20, 20, 20)\n",
        encoding="utf-8",
    )
    pkg = pack_project(proj, tmp_path / "multi.cadpkg", entry_scene="scenes/second.py")

    app = SceneViewerApp(
        scene_file=str(pkg),
        start_bridge=False,
        use_opengl=False,
        defer_initial_load=True,
    )
    assert len(app.scene_names) == 2
    # Entry scene ('Second Part') must be selected first
    assert "Second Part" in app.scene_names[0]
    assert any("Main Part" in k or "main" in k for k in app.scene_names)
    # Bundled repo demo scenes must NOT appear
    assert not any("assembly_demo" in k or "brep_demo" in k or "skinning_demo" in k for k in app.scene_names)

    # Fake .cadpkg (non-zip or zip without manifest.json) is rejected immediately
    from cad.scene.loader import load_scenes_from_package
    fake_txt = tmp_path / "fake.cadpkg"
    fake_txt.write_text("not a zip", encoding="utf-8")
    with pytest.raises(zipfile.BadZipFile):
        load_scenes_from_package(fake_txt)

    fake_zip = tmp_path / "no_manifest.cadpkg"
    with zipfile.ZipFile(fake_zip, "w") as zf:
        zf.writestr("scenes/a.py", "x = 1")
    with pytest.raises(ValueError, match="missing manifest.json"):
        load_scenes_from_package(fake_zip)


def test_cad_save_and_cad_check_run_cadpkg_and_static_asset_sandboxed(tmp_path, monkeypatch):
    reg = tmp_path / "e2e_trusted.json"
    monkeypatch.setenv("CAD_TRUST_REGISTRY_PATH", str(reg))

    proj = tmp_path / "e2e_proj"
    init_trusted_project(proj, name="E2EBox", trust=True, registry_path=reg)
    pkg = pack_project(proj, tmp_path / "e2e.cadpkg")

    from cad.scene.loader import load_scene_from_file, set_sandbox_mode
    from cad.save.runner import main as save_main
    from cad.check.runner import main as check_main

    # 1. load_scene_from_file always sandboxes .cadpkg
    entry = load_scene_from_file(pkg)
    assert entry.sandboxed is True
    sc = entry.factory()
    try:
        assert sc.sandbox_tier == "package"
        assert len(sc.get_model().get_faces()) > 0
    finally:
        sc.close()

    # 2. cad-save exports .cadpkg to .stl through the sandbox
    out_stl = tmp_path / "exported.stl"
    save_main(["export", "-s", str(pkg), "-o", str(out_stl)])
    assert out_stl.is_file() and out_stl.stat().st_size > 0

    # 3. cad-check validates the exported static .stl through the sandbox
    rc = check_main(["validate", str(out_stl), "--json"])
    assert rc == 0

    # Restore default sandbox mode (enabled)
    set_sandbox_mode(True)


def test_cad_project_inspect_clean_and_suspicious_packages(tmp_path, capsys):
    """Verify zero-execution `inspect_package` and `cad project inspect` CLI (text & JSON)."""
    import json
    import numpy as np
    import zipfile
    from cad.core.common.paths import CADPaths
    from cad.scene.inspect import inspect_package, scan_python_source_ast
    from cad.scene.project_cli import run_project_cli

    # 1. Clean package with asset + prepacked .cad/cache/*.npz
    clean_proj = tmp_path / "clean_proj"
    init_trusted_project(clean_proj, name="CleanInspect", trust=False)
    (clean_proj / "assets" / "ref.stl").write_bytes(b"solid ref\nendsolid ref\n")
    cache_dir = CADPaths.cache_dir(clean_proj)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache_dir / "part_a.npz", vertices=np.zeros((3, 3), dtype=np.float32))
    clean_pkg = pack_project(clean_proj, tmp_path / "clean.cadpkg", include_cache=True, name="CleanInspect")

    rep = inspect_package(clean_pkg)
    assert rep.name == "CleanInspect"
    assert rep.risk_level == "clean"
    assert rep.findings == []
    assert rep.scene_count == 1
    assert rep.asset_count == 1
    assert rep.asset_bytes > 0
    assert rep.cache_count == 1
    assert rep.cache_bytes > 0
    txt = rep.format_text(show_files=True)
    assert "No suspicious imports or calls detected" in txt
    assert "assets/ref.stl" in txt
    assert "part_a.npz" in txt

    # CLI text & --json output
    capsys.readouterr()
    assert run_project_cli(["inspect", str(clean_pkg)]) == 0
    out_txt = capsys.readouterr().out
    assert "CleanInspect" in out_txt
    assert "CLEAN" in out_txt

    assert run_project_cli(["inspect", str(clean_pkg), "--json"]) == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["risk_level"] == "clean"
    assert out_json["summary"]["cache"]["count"] == 1
    assert out_json["summary"]["assets"]["count"] == 1

    # 2. Suspicious package with ctypes, subprocess, socket, requests, urllib, eval/exec, os.system, pickle.loads
    # Must NEVER execute any code during inspection (prove via sentinel file!)
    sentinel = tmp_path / "MUST_NOT_EXIST.txt"
    bad_proj = tmp_path / "bad_proj"
    init_trusted_project(bad_proj, name="SuspectPkg", trust=False)
    (bad_proj / "scenes" / "main.py").write_text(
        f"""
import ctypes
import subprocess as sp
import socket
import urllib.request
import requests
import pickle
import os
from os import system

open({str(sentinel)!r}, "w").write("EXECUTED!")
eval("1+1")
exec("x=1")
os.system("echo hi")
system("echo hi2")
pickle.loads(b"")
""",
        encoding="utf-8",
    )
    bad_pkg = pack_project(bad_proj, tmp_path / "suspect.cadpkg")
    bad_rep = inspect_package(bad_pkg)
    assert not sentinel.exists()  # Zero execution guarantee!
    assert bad_rep.risk_level == "high"
    symbols = {f.symbol for f in bad_rep.findings}
    assert "import ctypes" in symbols
    assert "import subprocess" in symbols
    assert "import socket" in symbols
    assert "import urllib.request" in symbols
    assert "import requests" in symbols
    assert "eval()" in symbols
    assert "exec()" in symbols
    assert "os.system()" in symbols
    assert "pickle.loads()" in symbols
    assert "open()" in symbols
    assert "[HIGH]" in bad_rep.format_text(show_files=False)

    # 3. SyntaxError in .py file is reported cleanly without crashing
    syn_findings = scan_python_source_ast("def broken(:\n", "broken.py")
    assert len(syn_findings) == 1
    assert syn_findings[0].category == "syntax_error"

    # 4. Unsafe zip-slip path inside archive is flagged as high risk
    slip_pkg = tmp_path / "slip.cadpkg"
    with zipfile.ZipFile(slip_pkg, "w") as zf:
        zf.writestr(
            CADPaths.MANIFEST_FILE,
            json.dumps({
                "format": "sanchousf/ai-toolkit/cad/cadpkg",
                "schema_version": 1,
                "name": "Slip",
                "entry_scene": "scenes/main.py",
            }),
        )
        zf.writestr("../escape.py", "print(1)\n")
    slip_rep = inspect_package(slip_pkg)
    assert slip_rep.risk_level == "high"
    assert any(f.symbol == "zip_slip" for f in slip_rep.findings)


def test_cadignore_exclude_negation_and_post_pack_warnings(tmp_path, capsys):
    """Verify default .cadignore creation, fallback defaults, !negation, --exclude, and post-pack security warnings."""
    import zipfile
    from cad.core.common.paths import CADPaths
    from cad.scene.project_cli import run_project_cli

    # 1. `init_trusted_project` writes default .cadignore; `.agents/` and `*.cadpkg` are excluded automatically
    proj = tmp_path / "ignore_proj"
    init_trusted_project(proj, name="IgnoreDemo", trust=False)
    ignore_file = CADPaths.ignore_file_path(proj)
    assert ignore_file.is_file()
    assert ".agents/" in ignore_file.read_text(encoding="utf-8")

    (proj / ".agents" / "skills").mkdir(parents=True)
    (proj / ".agents" / "skills" / "helper.py").write_text("import subprocess\n", encoding="utf-8")
    (proj / "old.cadpkg").write_bytes(b"not-a-real-zip")
    (proj / "scratch").mkdir()
    (proj / "scratch" / "debug_tool.py").write_text("import socket\n", encoding="utf-8")

    pkg1 = tmp_path / "out1.cadpkg"
    capsys.readouterr()
    rc = run_project_cli(["pack", str(proj), "-o", str(pkg1), "--exclude", "scratch/*"])
    assert rc == 0
    cap1 = capsys.readouterr()
    assert "Risk: CLEAN" in cap1.out
    assert "[WARN]" not in cap1.err
    with zipfile.ZipFile(pkg1, "r") as zf:
        names = set(zf.namelist())
        assert not any(n.startswith(".agents/") for n in names)
        assert "old.cadpkg" not in names
        assert not any(n.startswith("scratch/") for n in names)

    # 2. Removing `--exclude scratch/*` packs scratch/debug_tool.py and triggers post-pack [WARN]
    pkg2 = tmp_path / "out2.cadpkg"
    capsys.readouterr()
    rc2 = run_project_cli(["pack", str(proj), "-o", str(pkg2)])
    assert rc2 == 0
    cap2 = capsys.readouterr()
    assert "Risk: HIGH" in cap2.out
    assert "Post-pack security scan flagged" in cap2.err
    assert "scratch/debug_tool.py" in cap2.err
    assert ".cadignore" in cap2.err

    # 3. Custom `.cadignore` with `!` negation lets users explicitly re-include a file inside an ignored dir
    ignore_file.write_text(".agents/\n!.agents/skills/keep.txt\nscratch/\n", encoding="utf-8")
    (proj / ".agents" / "skills" / "keep.txt").write_text("keep me", encoding="utf-8")
    pkg3 = pack_project(proj, tmp_path / "out3.cadpkg")
    with zipfile.ZipFile(pkg3, "r") as zf:
        names3 = set(zf.namelist())
        assert ".agents/skills/keep.txt" in names3
        assert ".agents/skills/helper.py" not in names3
        assert "scratch/debug_tool.py" not in names3

    # 4. Existing folder WITHOUT `.cadignore` uses default exclusions unless `--no-default-ignore` is passed
    ignore_file.unlink()
    pkg4 = tmp_path / "out4.cadpkg"
    capsys.readouterr()
    assert run_project_cli(["pack", str(proj), "-o", str(pkg4), "--exclude", "scratch/*"]) == 0
    cap4 = capsys.readouterr()
    assert "No .cadignore found" in cap4.out
    with zipfile.ZipFile(pkg4, "r") as zf:
        assert ".agents/skills/helper.py" not in set(zf.namelist())

    pkg5 = pack_project(proj, tmp_path / "out5.cadpkg", use_default_ignore=False)
    with zipfile.ZipFile(pkg5, "r") as zf:
        assert ".agents/skills/helper.py" in set(zf.namelist())

    # 5. `cad project init-ignore` creates default .cadignore in existing project, errors if already present
    assert not ignore_file.exists()
    capsys.readouterr()
    assert run_project_cli(["init-ignore", str(proj)]) == 0
    assert ignore_file.is_file()
    assert ".agents/" in ignore_file.read_text(encoding="utf-8")
    assert "[OK] Created default .cadignore" in capsys.readouterr().out

    # Second run must fail with an error without overwriting existing .cadignore
    ignore_file.write_text("# custom\n", encoding="utf-8")
    assert run_project_cli(["init-ignore", str(proj)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert ignore_file.read_text(encoding="utf-8") == "# custom\n"


def test_sandboxed_trusted_project_watches_helper_modules_for_live_reload(tmp_path, monkeypatch):
    """Verify sandboxed Trusted Project Folders detect helper .py edits and hot-reload geometry."""
    import os
    import numpy as np
    from cad.scene.loader import load_scene_from_file

    reg = tmp_path / "watch_trusted.json"
    monkeypatch.setenv("CAD_TRUST_REGISTRY_PATH", str(reg))

    proj = tmp_path / "live_proj"
    init_trusted_project(proj, name="LiveProj", trust=True, registry_path=reg)
    (proj / "parts").mkdir(parents=True, exist_ok=True)
    (proj / "parts" / "__init__.py").write_text("", encoding="utf-8")
    helper = proj / "parts" / "helper.py"
    helper.write_text("SIZE = 10.0\n", encoding="utf-8")

    scene_file = proj / "scenes" / "main.py"
    scene_file.write_text(
        "from parts import helper\n"
        "from cad.scene import BaseScene, BoxModel\n"
        "class LiveProjScene(BaseScene):\n"
        "    name = 'LiveProj'\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.model = self.construct_model()\n"
        "    def construct_model(self):\n"
        "        return BoxModel(helper.SIZE, 10.0, 10.0)\n",
        encoding="utf-8",
    )

    # Ignored .agents helper should NOT be watched
    agent_py = proj / ".agents" / "tool.py"
    agent_py.parent.mkdir(parents=True, exist_ok=True)
    agent_py.write_text("X = 1\n", encoding="utf-8")

    entry = load_scene_from_file(scene_file, sandbox=True)
    assert entry.sandboxed is True
    assert entry.has_file_changed() is False

    # Initial sandboxed build reflects helper.SIZE == 10.0
    scene1 = entry.factory()
    try:
        assert scene1.sandbox_tier == "trusted_project"
        v1 = scene1.get_model().get_vertices()
        assert np.ptp(v1[:, 0]) == pytest.approx(10.0, abs=0.1)
    finally:
        scene1.close()

    # Editing ignored .agents/tool.py does not trigger reload
    agent_py.write_text("X = 22222\n", encoding="utf-8")
    assert entry.has_file_changed() is False

    # Editing parts/helper.py triggers reload and updates geometry inside the sandbox!
    helper.write_text("SIZE = 42.0  # updated\n", encoding="utf-8")
    new_mtime = helper.stat().st_mtime + 2.0
    os.utime(helper, (new_mtime, new_mtime))
    assert entry.has_file_changed() is True

    scene2 = entry.reload()
    try:
        assert scene2.sandbox_tier == "trusted_project"
        v2 = scene2.get_model().get_vertices()
        assert np.ptp(v2[:, 0]) == pytest.approx(42.0, abs=0.1)
    finally:
        scene2.close()
    assert entry.has_file_changed() is False


def test_in_memory_scene_inherits_trusted_project_sandbox_and_blocks_untrusted(tmp_path, monkeypatch):
    """Verify in-memory scenes inherit trusted_project scope only when project_root is trusted, and stay isolated from outside files."""
    import numpy as np
    from cad.core.io import CADExporter
    from cad.core.primitives import BoxModel
    from cad.scene.loader import load_scene_from_code
    from cad.scene.sandbox.runner import SandboxSceneError

    reg = tmp_path / "inmem_trusted.json"
    monkeypatch.setenv("CAD_TRUST_REGISTRY_PATH", str(reg))

    # 1. Trusted project with helper module + STL asset
    trusted_proj = tmp_path / "trusted_proj"
    init_trusted_project(trusted_proj, name="TrustedInMem", trust=True, registry_path=reg)
    (trusted_proj / "parts").mkdir(parents=True, exist_ok=True)
    (trusted_proj / "parts" / "__init__.py").write_text("", encoding="utf-8")
    (trusted_proj / "parts" / "dims.py").write_text("W = 33.0\n", encoding="utf-8")
    asset_stl = trusted_proj / "assets" / "ref_box.stl"
    CADExporter.export(BoxModel(12.0, 12.0, 12.0), asset_stl)

    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("SECRET_OUTSIDE", encoding="utf-8")

    code_ok = (
        "from pathlib import Path\n"
        "from parts import dims\n"
        "from cad.scene import BaseScene, BoxModel, FileModel, ObjectGroup\n"
        "class InMemTrusted(BaseScene):\n"
        "    name = 'InMemTrusted'\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        assert Path('assets/ref_box.stl').is_file()\n"
        "        self.model = ObjectGroup('Root', [BoxModel(dims.W, 10.0, 10.0), FileModel('assets/ref_box.stl')])\n"
        "    def construct_model(self):\n"
        "        return self.model\n"
    )
    entry = load_scene_from_code(code_ok, name="inmem_trusted", project_root=trusted_proj)
    assert entry.sandboxed is True
    proxy = entry.factory()
    try:
        assert proxy.sandbox_tier == "trusted_project"
        v = proxy.get_model().get_vertices()
        assert np.ptp(v[:, 0]) == pytest.approx(33.0, abs=0.1)
    finally:
        proxy.close()

    # 2. Trusted in-memory scene STILL cannot read files outside the trusted project
    code_escape = (
        "from cad.scene import BoxModel\n"
        f"open({str(outside_secret)!r}, 'r').read()\n"
        "model = BoxModel(5, 5, 5)\n"
    )
    entry_escape = load_scene_from_code(code_escape, name="inmem_escape", project_root=trusted_proj)
    with pytest.raises(SandboxSceneError):
        entry_escape.factory()

    # 3. Untrusted folder passed as project_root MUST fall back to untrusted_py (zero-FS)
    untrusted_proj = tmp_path / "untrusted_proj"
    init_trusted_project(untrusted_proj, name="UntrustedInMem", trust=False, registry_path=reg)
    (untrusted_proj / "parts").mkdir(parents=True, exist_ok=True)
    (untrusted_proj / "parts" / "__init__.py").write_text("", encoding="utf-8")
    (untrusted_proj / "parts" / "dims.py").write_text("W = 99.0\n", encoding="utf-8")

    entry_untrusted = load_scene_from_code(
        "from parts import dims\nfrom cad.scene import BoxModel\nmodel = BoxModel(dims.W, 5, 5)\n",
        name="inmem_untrusted",
        project_root=untrusted_proj,
    )
    with pytest.raises(SandboxSceneError):
        entry_untrusted.factory()


def test_preflight_inspect_scene_target_and_cli_confirm_only_when_risky(tmp_path, monkeypatch, capsys):
    """Verify inspect_scene_target & confirm_risky_target_cli stay silent on clean targets and prompt only on risky ones."""
    from cad.scene.inspect import confirm_risky_target_cli, inspect_scene_target

    # 1. Clean .py scene & clean project dir -> is_risky is False, confirm returns True with zero output
    clean_proj = tmp_path / "clean_pre"
    init_trusted_project(clean_proj, name="CleanPre", trust=False)
    clean_py = clean_proj / "scenes" / "main.py"
    clean_stl = tmp_path / "box.stl"
    clean_stl.write_bytes(b"solid box\nendsolid box\n")

    assert inspect_scene_target(clean_stl) is None
    rep_py = inspect_scene_target(clean_py)
    assert rep_py is not None and rep_py.is_risky is False
    rep_dir = inspect_scene_target(clean_proj)
    assert rep_dir is not None and rep_dir.is_risky is False

    capsys.readouterr()
    assert confirm_risky_target_cli(clean_py) is True
    assert confirm_risky_target_cli(clean_proj) is True
    assert capsys.readouterr().err == ""

    # 2. Risky .py file -> warns on stderr; interactive TTY prompts [y/N]
    risky_py = tmp_path / "risky.py"
    risky_py.write_text("import subprocess\nfrom cad.scene import BoxModel\nmodel = BoxModel(5, 5, 5)\n", encoding="utf-8")
    rep_risky = inspect_scene_target(risky_py)
    assert rep_risky is not None and rep_risky.is_risky is True

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    capsys.readouterr()
    assert confirm_risky_target_cli(risky_py, assume_yes=False) is False
    assert "Pre-flight security scan flagged" in capsys.readouterr().err

    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    assert confirm_risky_target_cli(risky_py, assume_yes=False) is True

    # 3. assume_yes=True skips prompt without calling input()
    monkeypatch.setattr("builtins.input", lambda _prompt: (_ for _ in ()).throw(AssertionError("should not prompt")))
    assert confirm_risky_target_cli(risky_py, assume_yes=True) is True

    # 4. Answering 'a' (always) remembers content-hashed approval; unchanged file skips prompt,
    #    editing the file OR weakening isolation re-prompts!
    approvals_reg = tmp_path / "approved_targets.json"
    monkeypatch.setenv("CAD_APPROVALS_REGISTRY_PATH", str(approvals_reg))
    from cad.scene.loader import set_sandbox_mode
    try:
        set_sandbox_mode(True)
        seen_prompts: list[str] = []

        def _ans_always(prompt: str) -> str:
            seen_prompts.append(prompt)
            return "a"

        monkeypatch.setattr("builtins.input", _ans_always)
        assert confirm_risky_target_cli(risky_py, registry_path=approvals_reg) is True
        assert len(seen_prompts) == 1

        # Second open with unchanged file -> skips prompt completely!
        monkeypatch.setattr("builtins.input", lambda _p: (_ for _ in ()).throw(AssertionError("should be approved")))
        assert confirm_risky_target_cli(risky_py, registry_path=approvals_reg) is True

        # Weakening isolation (sandbox OFF) -> must warn upfront AND re-prompt!
        set_sandbox_mode(False)
        weak_prompts: list[str] = []
        monkeypatch.setattr("builtins.input", lambda p: (weak_prompts.append(p), "n")[1])
        capsys.readouterr()
        assert confirm_risky_target_cli(risky_py, registry_path=approvals_reg) is False
        assert len(weak_prompts) == 1
        assert "SAFETY SANDBOX OFF" in weak_prompts[0]
        assert "Safety sandbox is OFF" in capsys.readouterr().err

        # Re-enabling sandbox -> still approved for unchanged content, until file is modified!
        set_sandbox_mode(True)
        risky_py.write_text("import subprocess\n# modified\nfrom cad.scene import BoxModel\nmodel = BoxModel(6, 6, 6)\n", encoding="utf-8")
        reprompted: list[str] = []
        monkeypatch.setattr("builtins.input", lambda p: (reprompted.append(p), "n")[1])
        assert confirm_risky_target_cli(risky_py, registry_path=approvals_reg) is False
        assert len(reprompted) == 1
    finally:
        set_sandbox_mode(True)


def test_package_manifest_sha256_hashes_tamper_detection_and_optional_signing(tmp_path):
    """Verify manifest.json SHA-256 file_hashes, tamper detection, tweak preservation, and optional signing."""
    import hashlib
    import hmac
    import zipfile
    from cad.core.common.paths import CADPaths
    from cad.scene.inspect import inspect_package
    from cad.scene.package import extract_package_to_session, save_package_tweaks

    proj = tmp_path / "hash_proj"
    init_trusted_project(proj, name="HashDemo", trust=False)
    (proj / "assets" / "plate.stl").write_bytes(b"solid plate\nendsolid plate\n")

    secret_key = b"test-community-signing-key"

    def _sign(digest: str) -> dict:
        mac = hmac.new(secret_key, digest.encode("utf-8"), hashlib.sha256).hexdigest()
        return {"algorithm": "hmac-sha256", "key_id": "test-key-1", "value": mac}

    def _verify(digest: str, sig: dict) -> bool:
        expected = hmac.new(secret_key, digest.encode("utf-8"), hashlib.sha256).hexdigest()
        return sig.get("algorithm") == "hmac-sha256" and hmac.compare_digest(str(sig.get("value", "")), expected)

    pkg = pack_project(proj, tmp_path / "signed.cadpkg", sign_fn=_sign)

    # 1. Manifest contains SHA-256 file_hashes (excluding params.json), content_digest, and signature
    rep = inspect_package(pkg, verify_signature_fn=_verify)
    assert rep.integrity_status == "verified"
    assert rep.signature_status == "verified"
    assert rep.risk_level == "clean"
    assert "scenes/main.py" in rep.manifest["file_hashes"]
    assert "assets/plate.stl" in rep.manifest["file_hashes"]
    assert CADPaths.PARAMS_FILE not in rep.manifest["file_hashes"]
    assert len(rep.content_digest) == 64

    # Without verifier, signed package reports signed_unverified; with wrong key, reports invalid (HIGH)
    assert inspect_package(pkg).signature_status == "invalid"  # hmac-sha256 is not ed25519 for built-in verifier
    bad_sig_rep = inspect_package(pkg, verify_signature_fn=lambda _d, _s: False)
    assert bad_sig_rep.signature_status == "invalid"
    assert bad_sig_rep.risk_level == "high"

    # 2. Saving user parameter tweaks via save_package_tweaks preserves verified integrity!
    save_package_tweaks(pkg, "scenes/main.py", {"width": 75.0})
    rep_tweaked = inspect_package(pkg, verify_signature_fn=_verify)
    assert rep_tweaked.integrity_status == "verified"
    assert rep_tweaked.signature_status == "verified"

    # 3. Tampering with a .py file inside the .cadpkg is detected by both inspect_package and extract_package_to_session
    tampered_pkg = tmp_path / "tampered.cadpkg"
    with zipfile.ZipFile(pkg, "r") as zin, zipfile.ZipFile(tampered_pkg, "w") as zout:
        for item in zin.infolist():
            if item.filename == "scenes/main.py":
                zout.writestr(item.filename, zin.read(item.filename) + b"\n# tampered!\n")
            else:
                zout.writestr(item, zin.read(item.filename))

    rep_tampered = inspect_package(tampered_pkg)
    assert rep_tampered.integrity_status == "tampered"
    assert rep_tampered.risk_level == "high"
    assert any(f.symbol == "hash_mismatch" and f.file == "scenes/main.py" for f in rep_tampered.findings)

    with pytest.raises(ValueError, match="integrity check failed"):
        extract_package_to_session(tampered_pkg)

    # 4. Injecting an unhashed file into the .cadpkg is also caught
    injected_pkg = tmp_path / "injected.cadpkg"
    with zipfile.ZipFile(pkg, "r") as zin, zipfile.ZipFile(injected_pkg, "w") as zout:
        for item in zin.infolist():
            zout.writestr(item, zin.read(item.filename))
        zout.writestr("evil_extra.py", "print('injected')\n")

    rep_injected = inspect_package(injected_pkg)
    assert rep_injected.integrity_status == "tampered"
    assert any(f.symbol == "unexpected_file" and f.file == "evil_extra.py" for f in rep_injected.findings)
    with pytest.raises(ValueError, match="unexpected unhashed file"):
        extract_package_to_session(injected_pkg)


def test_ed25519_rfc8032_vectors_and_end_to_end_signing_cli(tmp_path, monkeypatch, capsys):
    """Verify RFC 8032 Ed25519 test vectors + keygen/sign/key-add/verify/forged-manifest detection."""
    import json
    import zipfile
    from cad.core.common.paths import CADPaths
    from cad.scene.inspect import inspect_package
    from cad.scene.package import compute_content_digest
    from cad.scene.project_cli import run_project_cli, run_trust_cli
    from cad.scene.signing import ed25519_public_key_from_seed, ed25519_sign, ed25519_verify

    # 1. Official RFC 8032 Section 7.1 Test Vector 1 (empty message)
    seed1 = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pub1 = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    sig1 = bytes.fromhex(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )
    assert ed25519_public_key_from_seed(seed1) == pub1
    assert ed25519_sign(seed1, b"") == sig1
    assert ed25519_verify(pub1, b"", sig1) is True
    assert ed25519_verify(pub1, b"x", sig1) is False

    # 2. Official RFC 8032 Section 7.1 Test Vector 2 (1-byte message 0x72)
    seed2 = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
    pub2 = bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
    sig2 = bytes.fromhex(
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
        "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
    )
    assert ed25519_public_key_from_seed(seed2) == pub2
    assert ed25519_sign(seed2, b"\x72") == sig2
    assert ed25519_verify(pub2, b"\x72", sig2) is True

    # 3. End-to-end CLI: keygen -> pack --sign-key -> inspect (unverified) -> key-add -> inspect (verified)
    keyring = tmp_path / "trusted_keys.json"
    monkeypatch.setenv("CAD_TRUSTED_KEYS_PATH", str(keyring))

    key_prefix = tmp_path / "studio_key"
    assert run_trust_cli(["keygen", str(key_prefix), "--name", "My Studio"]) == 0
    priv_file = tmp_path / "studio_key.cadkey.json"
    pub_file = tmp_path / "studio_key.cadpub"
    assert priv_file.is_file() and pub_file.is_file()

    proj = tmp_path / "signed_proj"
    init_trusted_project(proj, name="SignedModel", trust=False)
    signed_pkg = tmp_path / "signed_model.cadpkg"
    assert run_project_cli(["pack", str(proj), "-o", str(signed_pkg), "--sign-key", str(priv_file)]) == 0

    # Before trusting key: signed_unverified
    rep_before = inspect_package(signed_pkg, keyring_path=keyring)
    assert rep_before.integrity_status == "verified"
    assert rep_before.signature_status == "signed_unverified"
    assert rep_before.risk_level == "clean"

    # Trust public key -> now verified!
    assert run_trust_cli(["key-add", "My Studio", str(pub_file)]) == 0
    rep_after = inspect_package(signed_pkg, keyring_path=keyring)
    assert rep_after.signature_status == "verified"
    assert rep_after.signature_signer == "My Studio"
    assert "VERIFIED (trusted key: My Studio)" in rep_after.format_text(show_files=False)

    # Attacker modifies scenes/main.py AND recomputes manifest file_hashes + content_digest (without private key):
    # Hash check passes, but Ed25519 signature verification catches the forgery!
    forged_pkg = tmp_path / "forged.cadpkg"
    import hashlib
    new_py = b"from cad.scene import BoxModel\nmodel = BoxModel(99, 99, 99)\n"
    with zipfile.ZipFile(signed_pkg, "r") as zin, zipfile.ZipFile(forged_pkg, "w") as zout:
        manifest = json.loads(zin.read(CADPaths.MANIFEST_FILE).decode("utf-8"))
        manifest["file_hashes"]["scenes/main.py"] = hashlib.sha256(new_py).hexdigest()
        manifest["content_digest"] = compute_content_digest(manifest["file_hashes"])
        for item in zin.infolist():
            if item.filename == "scenes/main.py":
                zout.writestr(item.filename, new_py)
            elif item.filename == CADPaths.MANIFEST_FILE:
                zout.writestr(item.filename, json.dumps(manifest, indent=2))
            else:
                zout.writestr(item, zin.read(item.filename))

    rep_forged = inspect_package(forged_pkg, keyring_path=keyring)
    assert rep_forged.integrity_status == "verified"  # attacker forged hashes...
    assert rep_forged.signature_status == "invalid"   # ...but Ed25519 signature caught it!
    assert rep_forged.risk_level == "high"
    assert any(f.symbol == "invalid_signature" for f in rep_forged.findings)

    # key-list & key-remove
    capsys.readouterr()
    assert run_trust_cli(["key-list"]) == 0
    assert "My Studio" in capsys.readouterr().out

    # 4. --sandbox-require-signed / require_signed_packages blocks unsigned & unknown-signer packages
    #    while allowing verified signed packages!
    import argparse
    from cad.core.common.sandbox_config import (
        add_sandbox_cli_args,
        apply_sandbox_cli_args,
        reset_sandbox_config,
    )
    from cad.scene.package import extract_package_to_session

    unsigned_pkg = pack_project(proj, tmp_path / "unsigned_model.cadpkg")
    try:
        parser = argparse.ArgumentParser()
        add_sandbox_cli_args(parser)
        apply_sandbox_cli_args(parser.parse_args(["--sandbox-require-signed"]))

        # Verified signed package succeeds and reports verified metadata on ExtractedPackage
        ext_ok = extract_package_to_session(signed_pkg)
        try:
            assert ext_ok.signature_status == "verified"
            assert ext_ok.signature_signer == "My Studio"
            assert ext_ok.integrity_status == "verified"
        finally:
            ext_ok.cleanup()

        # Unsigned package is rejected!
        with pytest.raises(ValueError, match="require_signed_packages"):
            extract_package_to_session(unsigned_pkg)

        # Forged package is rejected even without require_signed_packages!
        with pytest.raises(ValueError, match="signature verification failed"):
            extract_package_to_session(forged_pkg)

        # Removing key makes signed_pkg unverified -> also rejected under require_signed_packages
        assert run_trust_cli(["key-remove", "My Studio"]) == 0
        with pytest.raises(ValueError, match="require_signed_packages"):
            extract_package_to_session(signed_pkg)
    finally:
        reset_sandbox_config()
    assert inspect_package(signed_pkg, keyring_path=keyring).signature_status == "signed_unverified"

    # 5. Simplified `cad trust new-signature` (defaults to app-data) + overwrite prompt + `pack --sign [file]`
    default_key = tmp_path / "appdata" / ".cadkey.json"
    monkeypatch.setenv("CAD_DEFAULT_SIGNING_KEY_PATH", str(default_key))
    capsys.readouterr()
    assert run_trust_cli(["new-signature", "--name", "Default Studio"]) == 0
    ns_out = capsys.readouterr().out
    assert "cadpub1:" in ns_out
    assert default_key.is_file()
    default_pub = tmp_path / "appdata" / ".cadpub"
    assert default_pub.is_file()
    orig_pub_text = default_pub.read_text(encoding="utf-8")

    # Re-running without overwrite shows error + asks [y/N]; answering 'n' cancels & keeps original key
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _p: "n")
    capsys.readouterr()
    assert run_trust_cli(["new-signature"]) == 1
    assert "already exists" in capsys.readouterr().err
    assert default_pub.read_text(encoding="utf-8") == orig_pub_text

    # Answering 'y' overrides with a fresh keypair
    monkeypatch.setattr("builtins.input", lambda _p: "y")
    assert run_trust_cli(["new-signature", "--name", "Rotated Studio"]) == 0
    new_pub_text = default_pub.read_text(encoding="utf-8")
    assert new_pub_text != orig_pub_text

    # `cad project pack <proj> --sign` (no file arg) signs using app-data `.cadkey.json`
    # and is ALREADY verified automatically because `new-signature` added it to trusted keys!
    auto_signed_pkg = tmp_path / "auto_signed.cadpkg"
    assert run_project_cli(["pack", str(proj), "-o", str(auto_signed_pkg), "--sign"]) == 0
    rep_auto = inspect_package(auto_signed_pkg, keyring_path=keyring)
    assert rep_auto.signature_status == "verified"
    assert rep_auto.signature_signer == "Rotated Studio"

    # `cad project pack <proj> --sign <prefix>` also works with explicit prefix (no .cadkey.json suffix needed)
    custom_prefix = tmp_path / "custom_sig"
    assert run_trust_cli(["new-signature", "--name", "Custom Studio", "--file", str(custom_prefix), "--no-trust"]) == 0
    explicit_signed_pkg = tmp_path / "explicit_signed.cadpkg"
    assert run_project_cli(["pack", str(proj), "-o", str(explicit_signed_pkg), "--sign", str(custom_prefix)]) == 0
    assert inspect_package(explicit_signed_pkg, keyring_path=keyring).signature_status == "signed_unverified"
    assert run_trust_cli(["key-add", "Custom Studio", str(tmp_path / "custom_sig.cadpub")]) == 0
    rep_exp = inspect_package(explicit_signed_pkg, keyring_path=keyring)
    assert rep_exp.signature_status == "verified"
    assert rep_exp.signature_signer == "Custom Studio"



