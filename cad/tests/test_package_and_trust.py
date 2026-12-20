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

    # Reset sandbox mode so in-process tests are unaffected
    set_sandbox_mode(False)

