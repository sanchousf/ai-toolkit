#!/usr/bin/env python3
"""Rewrite relative Markdown links and image paths in READMEs to absolute GitHub URLs.

Intended to run during PyPI distribution builds (e.g., in `.github/workflows/release.yml`)
so that source READMEs in Git keep portable relative links for branches, PRs, forks, and
local previews while PyPI pages resolve all cross-README links and images cleanly.
"""

from __future__ import annotations

import argparse
import os
import posixpath
import re
from pathlib import Path
from typing import Iterable, List, Optional, Tuple
from urllib.parse import urlsplit

DEFAULT_READMES = ("README.md", "cad/README.md", "video/README.md")
DEFAULT_REPO = "sanchousf/ai-toolkit"

# Matches fenced code blocks, inline code spans, or Markdown links/images:
#   ![alt](target "optional title")
#   [text](target "optional title")
_TOKEN_RE = re.compile(
    r"(?P<fence>^```[^\n]*\n[\s\S]*?^```[ \t]*$)"
    r"|(?P<inline>`[^`\n]+`)"
    r"|(?P<link>(?P<bang>!?)\[(?P<label>[^\]]*)\]\((?P<dest>[^)\n]+)\))",
    re.MULTILINE,
)

_SKIP_SCHEMES = ("http", "https", "mailto", "ftp", "ftps", "data", "tel", "file")


def _split_dest_and_title(raw_dest: str) -> Tuple[str, str]:
    """Split a Markdown link destination from an optional title suffix."""
    stripped = raw_dest.strip()
    if stripped.startswith("<") and ">" in stripped:
        end = stripped.index(">")
        return stripped[1:end], stripped[end + 1 :]
    parts = stripped.split(None, 1)
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], " " + parts[1]


def rewrite_markdown_links(
    content: str,
    *,
    readme_rel_path: str,
    repo: str,
    ref: str,
    repo_root: Optional[Path] = None,
) -> str:
    """Rewrite relative Markdown links and image paths to absolute GitHub URLs.

    Args:
        content: Raw Markdown content.
        readme_rel_path: POSIX path of the README relative to the repository root
            (e.g. ``"README.md"`` or ``"cad/README.md"``).
        repo: GitHub ``owner/name`` slug (e.g. ``"sanchousf/ai-toolkit"``).
        ref: Git branch, tag, or commit SHA (e.g. ``"main"`` or ``"v0.2.0"``).
        repo_root: Optional repository root path used to detect directory targets
            (``/tree/`` vs ``/blob/``).

    Returns:
        Rewritten Markdown content.
    """
    readme_dir = posixpath.dirname(readme_rel_path.replace("\\", "/"))

    def _replace(match: re.Match[str]) -> str:
        if match.group("fence") or match.group("inline"):
            return match.group(0)

        bang = match.group("bang")
        label = match.group("label")
        raw_dest = match.group("dest")
        target, title_suffix = _split_dest_and_title(raw_dest)

        if not target or target.startswith("#"):
            return match.group(0)

        parsed = urlsplit(target)
        if parsed.scheme.lower() in _SKIP_SCHEMES or target.startswith("//"):
            return match.group(0)

        rel_target = parsed.path
        if not rel_target:
            return match.group(0)

        joined = posixpath.normpath(posixpath.join(readme_dir, rel_target)) if readme_dir else posixpath.normpath(rel_target)
        # Never escape above repo root
        if joined.startswith("../") or joined == "..":
            return match.group(0)
        while joined.startswith("./"):
            joined = joined[2:]

        fragment = f"#{parsed.fragment}" if parsed.fragment else ""
        query = f"?{parsed.query}" if parsed.query else ""

        if bang == "!":
            new_url = f"https://raw.githubusercontent.com/{repo}/{ref}/{joined}{query}{fragment}"
        else:
            kind = "blob"
            if repo_root is not None and (repo_root / joined).is_dir():
                kind = "tree"
            new_url = f"https://github.com/{repo}/{kind}/{ref}/{joined}{query}{fragment}"

        return f"{bang}[{label}]({new_url}{title_suffix})"

    return _TOKEN_RE.sub(_replace, content)


def rewrite_files(
    files: Iterable[str],
    *,
    repo_root: Path,
    repo: str,
    ref: str,
    dry_run: bool = False,
) -> List[Path]:
    """Rewrite relative links in the given README files. Returns modified file paths."""
    modified: List[Path] = []
    for rel in files:
        path = (repo_root / rel).resolve()
        if not path.is_file():
            continue
        original = path.read_text(encoding="utf-8")
        rel_posix = path.relative_to(repo_root.resolve()).as_posix()
        updated = rewrite_markdown_links(
            original,
            readme_rel_path=rel_posix,
            repo=repo,
            ref=ref,
            repo_root=repo_root.resolve(),
        )
        if updated != original:
            modified.append(path)
            if not dry_run:
                path.write_text(updated, encoding="utf-8")
    return modified


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Rewrite relative README links and images to absolute GitHub URLs for PyPI builds."
    )
    parser.add_argument(
        "files",
        nargs="*",
        default=list(DEFAULT_READMES),
        help="README paths relative to --repo-root (default: README.md, cad/README.md, video/README.md).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--repo",
        default=os.environ.get("GITHUB_REPOSITORY", DEFAULT_REPO),
        help=f"GitHub owner/repo slug (default: $GITHUB_REPOSITORY or {DEFAULT_REPO}).",
    )
    parser.add_argument(
        "--ref",
        default=os.environ.get("GITHUB_REF_NAME", "main"),
        help="Git branch, tag, or commit SHA for generated URLs (default: $GITHUB_REF_NAME or 'main').",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report which files would be modified without writing to disk.",
    )
    args = parser.parse_args(argv)

    modified = rewrite_files(
        args.files,
        repo_root=args.repo_root,
        repo=args.repo,
        ref=args.ref,
        dry_run=args.dry_run,
    )
    action = "Would rewrite" if args.dry_run else "Rewrote"
    for path in modified:
        print(f"{action} relative links in {path} (repo={args.repo}, ref={args.ref})")
    if not modified:
        print("No relative README links needed rewriting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
