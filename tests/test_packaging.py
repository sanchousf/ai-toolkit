"""Packaging integrity tests for PyPI subproject distributions."""

from __future__ import annotations

from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("subdir", ["cad", "video"])
def test_pyproject_includes_all_runtime_python_packages(subdir: str) -> None:
    """Ensure every runtime Python package under cad/ and video/ is listed in pyproject.toml."""
    import tomllib

    sub_root = _REPO_ROOT / subdir
    pyproject = tomllib.loads((sub_root / "pyproject.toml").read_text(encoding="utf-8"))
    declared = set(pyproject["tool"]["setuptools"]["packages"])

    skip_dirs = {".venv", "tests", "dist", "build", "__pycache__", "htmlcov", "output"}
    discovered: set[str] = set()
    for init_py in sub_root.rglob("__init__.py"):
        rel_parts = init_py.parent.relative_to(sub_root).parts
        if any(p in skip_dirs or p.endswith(".egg-info") for p in rel_parts):
            continue
        pkg_name = ".".join((subdir, *rel_parts)) if rel_parts else subdir
        discovered.add(pkg_name)

    missing = sorted(discovered - declared)
    assert not missing, f"{subdir}/pyproject.toml is missing runtime packages: {missing}"
