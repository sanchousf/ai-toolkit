"""Verify Official MCP Registry metadata, README ownership markers, and entrypoints."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent

_SUBPROJECTS = [
    ("cad", "sanchousf-ai-toolkit-cad", "io.github.sanchousf/ai-toolkit-cad", "cad-mcp"),
    ("video", "sanchousf-ai-toolkit-video", "io.github.sanchousf/ai-toolkit-video", "video-mcp"),
]


def _read_version(version_py: Path) -> str:
    for line in version_py.read_text(encoding="utf-8").splitlines():
        if line.startswith("__version__"):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise AssertionError(f"Could not find __version__ in {version_py}")


@pytest.mark.parametrize("subdir,pkg_name,mcp_name,alias_script", _SUBPROJECTS)
def test_server_json_matches_version_and_package(
    subdir: str, pkg_name: str, mcp_name: str, alias_script: str
) -> None:
    sub_root = _REPO_ROOT / subdir
    server_json_path = sub_root / "server.json"
    assert server_json_path.is_file(), f"Missing {server_json_path}"

    data = json.loads(server_json_path.read_text(encoding="utf-8"))
    expected_version = _read_version(sub_root / "version.py")

    assert data["$schema"] == "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json"
    assert data["name"] == mcp_name
    assert data["version"] == expected_version
    assert 1 <= len(data["description"]) <= 100, (
        f"{server_json_path} description exceeds MCP Registry 100-char limit "
        f"({len(data['description'])} chars)"
    )

    packages = data["packages"]
    assert len(packages) == 1
    pkg = packages[0]
    assert pkg["registryType"] == "pypi"
    assert pkg["identifier"] == pkg_name
    assert pkg["version"] == expected_version
    assert pkg["transport"]["type"] == "stdio"

    # Verify console scripts exist in pyproject.toml for both uvx (<pkg_name>) and <alias_script>
    pyproject_text = (sub_root / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(rf'^{re.escape(pkg_name)}\s*=\s*"{subdir}\.mcp_server:main"', pyproject_text, re.MULTILINE)
    assert re.search(rf'^{re.escape(alias_script)}\s*=\s*"{subdir}\.mcp_server:main"', pyproject_text, re.MULTILINE)


@pytest.mark.parametrize("subdir,pkg_name,mcp_name,alias_script", _SUBPROJECTS)
def test_readme_contains_ownership_marker_and_survives_link_rewrite(
    subdir: str, pkg_name: str, mcp_name: str, alias_script: str
) -> None:
    readme_path = _REPO_ROOT / subdir / "README.md"
    content = readme_path.read_text(encoding="utf-8")
    marker = f"mcp-name: {mcp_name}"
    assert marker in content, f"Missing '{marker}' ownership marker in {readme_path}"

    # Verify rewrite_readme_links.py preserves the marker during PyPI release builds
    spec = importlib.util.spec_from_file_location(
        "rewrite_readme_links", _REPO_ROOT / "scripts" / "rewrite_readme_links.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rewritten = mod.rewrite_markdown_links(
        content,
        readme_rel_path=f"{subdir}/README.md",
        repo="sanchousf/ai-toolkit",
        ref="main",
        repo_root=_REPO_ROOT,
    )
    assert marker in rewritten


def test_publish_mcp_registry_helper_skips_and_publishes() -> None:
    import subprocess

    spec = importlib.util.spec_from_file_location(
        "publish_mcp_registry", _REPO_ROOT / "scripts" / "publish_mcp_registry.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cad_manifest = _REPO_ROOT / "cad" / "server.json"
    cad_data = json.loads(cad_manifest.read_text(encoding="utf-8"))

    # Case 1: Already published -> validates and skips without calling publish
    cmds_called: list[list[str]] = []

    def _fake_run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        cmds_called.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    def _fake_fetch_already(url: str):
        if "registry.modelcontextprotocol.io" in url:
            return {"servers": [{"server": {"name": cad_data["name"], "version": cad_data["version"]}}]}
        return None

    status = mod.publish_manifest(
        cad_manifest,
        publisher_bin="mcp-publisher",
        fetch_json=_fake_fetch_already,
        run_cmd=_fake_run,
    )
    assert status == "skipped"
    assert [c[1] for c in cmds_called] == ["validate"]

    # Case 2: New version -> waits for PyPI marker and publishes
    cmds_called.clear()

    def _fake_fetch_ready(url: str):
        if "registry.modelcontextprotocol.io" in url:
            return {"servers": []}
        if "pypi.org" in url:
            return {"info": {"description": f"<!-- mcp-name: {cad_data['name']} -->\n# CAD"}}
        return None

    status = mod.publish_manifest(
        cad_manifest,
        publisher_bin="mcp-publisher",
        fetch_json=_fake_fetch_ready,
        run_cmd=_fake_run,
        sleep_fn=lambda _: None,
    )
    assert status == "published"
    assert [c[1] for c in cmds_called] == ["validate", "publish"]


def test_antigravity_plugin_manifests_are_valid_and_in_sync() -> None:
    ws_plugin = _REPO_ROOT / ".agents" / "plugins" / "ai-toolkit" / "plugin.json"
    ws_mcp = _REPO_ROOT / ".agents" / "plugins" / "ai-toolkit" / "mcp_config.json"
    root_plugin = _REPO_ROOT / ".antigravity-plugin" / "plugin.json"
    root_mcp = _REPO_ROOT / "mcp_config.json"

    for p in (ws_plugin, ws_mcp, root_plugin, root_mcp):
        assert p.is_file(), f"Missing {p}"

    ws_plugin_data = json.loads(ws_plugin.read_text(encoding="utf-8"))
    root_plugin_data = json.loads(root_plugin.read_text(encoding="utf-8"))
    assert ws_plugin_data == root_plugin_data
    assert ws_plugin_data["name"] == "ai-toolkit"
    assert len(ws_plugin_data["suggestedPrompts"]) == 3

    ws_mcp_data = json.loads(ws_mcp.read_text(encoding="utf-8"))
    root_mcp_data = json.loads(root_mcp.read_text(encoding="utf-8"))
    assert ws_mcp_data == root_mcp_data
    assert set(ws_mcp_data["mcpServers"]) == {"ai-toolkit-cad", "ai-toolkit-video"}


