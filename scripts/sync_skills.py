#!/usr/bin/env python3
"""Sync canonical subproject skills (`cad/skills/*`, `video/skills/*`) into `.agents/skills/`.

Keeping `.agents/skills/<skill-name>/SKILL.md` complete and in sync ensures that
Agent Skills directories and CLIs (such as `npx skills add sanchousf/ai-toolkit`,
skills.sh, SkillsMP, and SkillsLLM) automatically discover every skill in the monorepo.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Dict, List, Optional

SKILL_SOURCE_ROOTS = ("cad/skills", "video/skills")
IGNORED_NAMES = {"__pycache__", ".DS_Store", "Thumbs.db"}


def discover_canonical_skills(repo_root: Path) -> Dict[str, Path]:
    """Return a mapping of skill name -> canonical source directory."""
    skills: Dict[str, Path] = {}
    for rel_root in SKILL_SOURCE_ROOTS:
        root_dir = repo_root / rel_root
        if not root_dir.is_dir():
            continue
        for child in sorted(root_dir.iterdir()):
            if child.is_dir() and (child / "SKILL.md").is_file():
                skills[child.name] = child
    return skills


def _collect_relative_files(directory: Path) -> Dict[str, bytes]:
    files: Dict[str, bytes] = {}
    if not directory.is_dir():
        return files
    for path in sorted(directory.rglob("*")):
        if any(part in IGNORED_NAMES or part.endswith(".pyc") for part in path.parts):
            continue
        if path.is_file():
            files[path.relative_to(directory).as_posix()] = path.read_bytes()
    return files


def sync_skills(repo_root: Path, *, check: bool = False) -> List[str]:
    """Sync canonical skills into `.agents/skills/`. Returns list of out-of-sync skill names."""
    canonical = discover_canonical_skills(repo_root)
    target_root = repo_root / ".agents" / "skills"
    out_of_sync: List[str] = []

    for name, src_dir in canonical.items():
        dst_dir = target_root / name
        if _collect_relative_files(src_dir) != _collect_relative_files(dst_dir):
            out_of_sync.append(name)
            if not check:
                if dst_dir.exists():
                    shutil.rmtree(dst_dir)
                shutil.copytree(
                    src_dir,
                    dst_dir,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "Thumbs.db"),
                )

    return out_of_sync


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Sync canonical subproject skills into .agents/skills/.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check whether .agents/skills/ is in sync without modifying files (exit 1 on drift).",
    )
    args = parser.parse_args(argv)

    changed = sync_skills(args.repo_root.resolve(), check=args.check)
    if args.check:
        if changed:
            print(f"Skills out of sync in .agents/skills/: {', '.join(changed)}")
            print("Run: python scripts/sync_skills.py")
            return 1
        print("All skills in .agents/skills/ are in sync.")
        return 0

    if changed:
        print(f"Synced skills into .agents/skills/: {', '.join(changed)}")
    else:
        print("All skills in .agents/skills/ are already up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
