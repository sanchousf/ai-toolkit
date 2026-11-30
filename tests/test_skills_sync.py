"""Verify all bundled skills are mirrored into .agents/skills/ with valid marketplace metadata."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "sync_skills.py"
_SPEC = importlib.util.spec_from_file_location("sync_skills", _SCRIPT_PATH)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def test_all_canonical_skills_in_sync_with_agents_dir() -> None:
    canonical = _MOD.discover_canonical_skills(_REPO_ROOT)
    assert "video-tool" in canonical
    assert "cad-tool" in canonical
    assert "cad-rigging" in canonical
    assert len(canonical) >= 7

    out_of_sync = _MOD.sync_skills(_REPO_ROOT, check=True)
    assert out_of_sync == [], (
        f"Skills out of sync with .agents/skills/: {out_of_sync}. "
        "Run `python scripts/sync_skills.py`."
    )


def test_every_skill_has_valid_frontmatter_and_install_instructions() -> None:
    agents_root = _REPO_ROOT / ".agents" / "skills"
    for skill_name in sorted(_MOD.discover_canonical_skills(_REPO_ROOT)):
        skill_md = agents_root / skill_name / "SKILL.md"
        assert skill_md.is_file(), f"Missing {skill_md}"
        text = skill_md.read_text(encoding="utf-8")
        assert text.startswith("---\n") or text.startswith("---\r\n"), f"{skill_name} missing YAML frontmatter"
        fm_match = re.match(r"^---\r?\n([\s\S]*?)\r?\n---", text)
        assert fm_match, f"{skill_name} has unclosed YAML frontmatter"
        fm = fm_match.group(1)
        assert re.search(rf"^name:\s*{re.escape(skill_name)}\s*$", fm, re.MULTILINE), (
            f"{skill_name} frontmatter name mismatch"
        )
        assert re.search(r"^description:\s*\S+", fm, re.MULTILINE), f"{skill_name} missing description"
        assert "pip install" in text, f"{skill_name} missing pip install instructions for standalone skill users"
