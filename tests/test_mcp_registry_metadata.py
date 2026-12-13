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
