"""Automatically generate MkDocs API reference pages for ai_toolkit, cad, and video.

Runs at MkDocs build/serve time via ``mkdocs-gen-files`` and builds the
navigation tree for ``mkdocs-literate-nav``. Any new Python module added to
``ai_toolkit/``, ``cad/``, or ``video/`` is discovered and documented
automatically without manual Markdown edits.
"""

from __future__ import annotations

from pathlib import Path

import mkdocs_gen_files

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ("ai_toolkit", "cad", "video")
EXCLUDED_DIR_NAMES = {
    "tests",
    "scenes",
    "scripts",
    "skills",
    "ci",
    "assets",
    "docs",
    "__pycache__",
    ".venv",
    ".pytest_cache",
}
EXCLUDED_FILENAMES = {
    "__main__.py",
    "setup.py",
}

nav = mkdocs_gen_files.Nav()

for pkg_name in PACKAGES:
    pkg_root = ROOT / pkg_name
    if not pkg_root.is_dir():
        continue

    for path in sorted(pkg_root.rglob("*.py")):
        rel_path = path.relative_to(ROOT)

        # Skip excluded folders
        if any(part in EXCLUDED_DIR_NAMES or part.startswith(".") for part in rel_path.parts[:-1]):
            continue
        # Skip private helper modules (e.g. _compat.py) and non-library entry scripts
        if path.name in EXCLUDED_FILENAMES:
            continue
        if path.name.startswith("_") and path.name != "__init__.py":
            continue

        module_path = rel_path.with_suffix("")
        doc_path = rel_path.with_suffix(".md")
        full_doc_path = Path("reference", doc_path)

        parts = tuple(module_path.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
            doc_path = doc_path.with_name("index.md")
            full_doc_path = full_doc_path.with_name("index.md")

        nav[parts] = doc_path.as_posix()

        with mkdocs_gen_files.open(full_doc_path, "w") as fd:
            ident = ".".join(parts)
            fd.write(f"# `{ident}`\n\n::: {ident}\n")

        mkdocs_gen_files.set_edit_path(full_doc_path, Path("..") / rel_path)

with mkdocs_gen_files.open("reference/SUMMARY.md", "w") as nav_file:
    nav_file.writelines(nav.build_literate_nav())
