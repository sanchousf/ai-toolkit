"""Unit tests for scripts/rewrite_readme_links.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "rewrite_readme_links.py"
_SPEC = importlib.util.spec_from_file_location("rewrite_readme_links", _SCRIPT_PATH)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

rewrite_markdown_links = _MOD.rewrite_markdown_links
rewrite_files = _MOD.rewrite_files


def test_rewrites_root_readme_links_and_images(tmp_path: Path) -> None:
    (tmp_path / "cad").mkdir()
    md = (
        "![Hero](docs/images/hero.png)\n"
        "See [CAD](cad/README.md#quick-start) and [Dir](cad) and [Local](#intro).\n"
        "External: [PyPI](https://pypi.org/project/sanchousf-ai-toolkit/).\n"
    )
    out = rewrite_markdown_links(
        md,
        readme_rel_path="README.md",
        repo="sanchousf/ai-toolkit",
        ref="v1.0.0",
        repo_root=tmp_path,
    )
    assert "![Hero](https://raw.githubusercontent.com/sanchousf/ai-toolkit/v1.0.0/docs/images/hero.png)" in out
    assert "[CAD](https://github.com/sanchousf/ai-toolkit/blob/v1.0.0/cad/README.md#quick-start)" in out
    assert "[Dir](https://github.com/sanchousf/ai-toolkit/tree/v1.0.0/cad)" in out
    assert "[Local](#intro)" in out
    assert "[PyPI](https://pypi.org/project/sanchousf-ai-toolkit/)" in out


def test_rewrites_nested_readme_parent_relative_paths(tmp_path: Path) -> None:
    md = (
        "![Shot](../docs/images/cad_viewer_assembly.png)\n"
        "CI: [`.github/workflows/cad.yml`](../.github/workflows/cad.yml) and [pytest.ini](pytest.ini).\n"
    )
    out = rewrite_markdown_links(
        md,
        readme_rel_path="cad/README.md",
        repo="sanchousf/ai-toolkit",
        ref="main",
        repo_root=tmp_path,
    )
    assert "![Shot](https://raw.githubusercontent.com/sanchousf/ai-toolkit/main/docs/images/cad_viewer_assembly.png)" in out
    assert "[`.github/workflows/cad.yml`](https://github.com/sanchousf/ai-toolkit/blob/main/.github/workflows/cad.yml)" in out
    assert "[pytest.ini](https://github.com/sanchousf/ai-toolkit/blob/main/cad/pytest.ini)" in out


def test_preserves_code_blocks_and_inline_code() -> None:
    md = (
        "Inline `[not a link](foo.md)` stays untouched.\n"
        "```markdown\n"
        "[also untouched](bar.md)\n"
        "```\n"
        "Real [link](cad/README.md).\n"
    )
    out = rewrite_markdown_links(
        md,
        readme_rel_path="README.md",
        repo="sanchousf/ai-toolkit",
        ref="main",
    )
    assert "`[not a link](foo.md)`" in out
    assert "[also untouched](bar.md)" in out
    assert "[link](https://github.com/sanchousf/ai-toolkit/blob/main/cad/README.md)" in out


def test_rewrite_files_dry_run_and_write(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("See [CAD](cad/README.md).\n", encoding="utf-8")

    dry = rewrite_files(["README.md"], repo_root=tmp_path, repo="sanchousf/ai-toolkit", ref="v2.0", dry_run=True)
    assert dry == [readme.resolve()]
    assert readme.read_text(encoding="utf-8") == "See [CAD](cad/README.md).\n"

    written = rewrite_files(["README.md"], repo_root=tmp_path, repo="sanchousf/ai-toolkit", ref="v2.0", dry_run=False)
    assert written == [readme.resolve()]
    assert "https://github.com/sanchousf/ai-toolkit/blob/v2.0/cad/README.md" in readme.read_text(encoding="utf-8")
