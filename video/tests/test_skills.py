"""Tests for video/skills/install.py and unified video/cli.py."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from video.cli import main as video_main
from video.core.models import MediaInfo, ToolPaths, TrackInfo
from video.skills.install import (
    install_all_skills,
    install_skill,
    list_agents,
    list_bundled_skills,
    main as install_main,
)


def test_list_bundled_skills_and_agents() -> None:
    skills = list_bundled_skills()
    assert "video-tool" in skills
    assert all(s.startswith("video-") for s in skills)
    agents = list_agents()
    assert "antigravity" in agents
    assert "claude" in agents


def test_install_skill_workspace_and_custom_target(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    installed = install_skill(
        destination="workspace",
        agent="antigravity",
        skill_name="video-tool",
        workspace_root=tmp_path,
    )
    assert installed == tmp_path / ".agents" / "skills" / "video-tool"
    assert (installed / "SKILL.md").is_file()

    custom_dir = tmp_path / "custom_skills"
    installed_all = install_all_skills(
        destination=str(custom_dir),
        agent="claude",
    )
    assert len(installed_all) >= 1
    assert (custom_dir / "video-tool" / "SKILL.md").is_file()

    with pytest.raises(ValueError, match="does not support a file-based global install path"):
        install_skill(destination="global", agent="cursor")


def test_unified_video_cli_install_skills_and_tracks(tmp_path: Path, capsys) -> None:
    assert video_main(["--list-skills"]) == 0
    assert "video-tool" in capsys.readouterr().out

    assert video_main(["install-skills", "--list-agents"]) == 0
    assert "antigravity" in capsys.readouterr().out

    target = tmp_path / "out_skills"
    assert video_main(["--install-skills", "--target-path", str(target / "video-tool")]) == 0
    assert (target / "video-tool" / "SKILL.md").is_file()

    vid = tmp_path / "sample.mkv"
    vid.write_bytes(b"v")
    info = MediaInfo(
        path=vid,
        container="Matroska",
        tracks=[TrackInfo(id=0, type="video", codec="HEVC")],
    )
    with (
        patch("video.tracks.find_tools", return_value=ToolPaths(mkvmerge=Path("/usr/bin/mkvmerge"))),
        patch("video.tracks.inspect_target", return_value=[info]),
    ):
        assert video_main(["tracks", "info", str(vid)]) == 0
    assert "HEVC" in capsys.readouterr().out
    assert install_main(["print"]) == 0
    assert video_main(["setup", "--check"]) == 0
