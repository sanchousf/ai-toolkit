"""Tests for video/core/discovery.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from video.core.discovery import (
    detect_subtitle_language,
    discover_videos,
    find_sidecar_tracks,
    find_tools,
    get_mkvtoolnix_install_command,
    normalize_language,
    parse_sidecar_metadata,
    parse_sidecar_rule,
    parse_track_flag_edit,
)


def test_normalize_language() -> None:
    assert normalize_language("en") == "eng"
    assert normalize_language("ES") == "spa"
    assert normalize_language("eng") == "eng"
    assert normalize_language(None) is None


def test_discover_videos_file_and_dir(tmp_path: Path) -> None:
    v1 = tmp_path / "a.mkv"
    v2 = tmp_path / "b.mp4"
    sub = tmp_path / "nested"
    sub.mkdir()
    v3 = sub / "c.mkv"
    ignored = tmp_path / "notes.txt"
    for p in (v1, v2, v3, ignored):
        p.write_bytes(b"data")

    assert discover_videos(v1) == [v1]
    assert discover_videos(tmp_path, recursive=False) == [v1, v2]
    assert discover_videos(tmp_path, recursive=True) == [v1, v2, v3]
    assert discover_videos(tmp_path, recursive=True, extensions=[".mp4"]) == [v2]

    with pytest.raises(FileNotFoundError):
        discover_videos(tmp_path / "missing.mkv")


def test_parse_sidecar_metadata() -> None:
    video = Path("Movie (2024).mkv")
    assert parse_sidecar_metadata(video, Path("Movie (2024).srt")) == (None, False, None)
    assert parse_sidecar_metadata(video, Path("Movie (2024).en.srt")) == ("eng", False, None)
    assert parse_sidecar_metadata(video, Path("Movie (2024).spa.forced.ass")) == ("spa", True, None)
    assert parse_sidecar_metadata(video, Path("Movie (2024).eng.Commentary.ac3")) == (
        "eng",
        False,
        "Commentary",
    )


def test_find_sidecar_tracks(tmp_path: Path) -> None:
    video = tmp_path / "Episode01.mkv"
    video.write_bytes(b"v")
    s1 = tmp_path / "Episode01.en.srt"
    s2 = tmp_path / "Episode01.jpn.forced.ass"
    other = tmp_path / "Episode02.en.srt"
    for p in (s1, s2, other):
        p.write_bytes(b"s")

    found = find_sidecar_tracks(video)
    assert [t.path for t in found] == [s1, s2]
    assert found[0].language == "eng"
    assert found[0].forced is None
    assert found[1].language == "jpn"
    assert found[1].forced is True


def test_find_tools_custom_dir(tmp_path: Path) -> None:
    mkv_dir = tmp_path / "mkv"
    mkv_dir.mkdir()
    ff_dir = tmp_path / "ff"
    ff_dir.mkdir()
    for name in ("mkvmerge", "mkvextract", "mkvpropedit"):
        (mkv_dir / (f"{name}.exe" if __import__("os").name == "nt" else name)).write_bytes(b"")
    for name in ("ffmpeg", "ffprobe"):
        (ff_dir / (f"{name}.exe" if __import__("os").name == "nt" else name)).write_bytes(b"")

    tools = find_tools(mkvtoolnix_dir=mkv_dir, ffmpeg_dir=ff_dir)
    assert tools.has_mkvtoolnix
    assert tools.has_ffmpeg
    assert tools.mkvpropedit is not None


def test_sidecar_rules_and_subtitle_lang_detection(tmp_path: Path) -> None:
    vid = tmp_path / "Ep01.mkv"
    mka = tmp_path / "Ep01.mka"
    ass = tmp_path / "Ep01.ass"
    vid.write_bytes(b"v")
    mka.write_bytes(b"a")
    ass.write_text("Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,Привет мир! Как дела?", encoding="utf-8")

    assert detect_subtitle_language(ass) == "rus"

    rule_mka = parse_sidecar_rule(".mka:lang=eng,name=English (AAC),default=no")
    rule_ass = parse_sidecar_rule("ass:name=Russian (ASS),default=yes")
    tracks = find_sidecar_tracks(vid, rules=[rule_mka, rule_ass])
    by_ext = {t.path.suffix: t for t in tracks}
    assert by_ext[".mka"].language == "eng"
    assert by_ext[".mka"].name == "English (AAC)"
    assert by_ext[".mka"].default is False
    # .ass had no lang in rule or filename, so it auto-detected 'rus' from Cyrillic text!
    assert by_ext[".ass"].language == "rus"
    assert by_ext[".ass"].name == "Russian (ASS)"
    assert by_ext[".ass"].default is True

    edit = parse_track_flag_edit("2:lang=en,name=English,default=no,forced=yes")
    assert edit.track_id == 2
    assert edit.language == "eng"
    assert edit.name == "English"
    assert edit.default is False
    assert edit.forced is True


def test_get_mkvtoolnix_install_command_sudo_handling(monkeypatch) -> None:
    from types import SimpleNamespace
    import video.core.discovery as disc

    fake_os = SimpleNamespace(name="posix", geteuid=lambda: 0)
    monkeypatch.setattr(disc, "os", fake_os)
    monkeypatch.setattr(
        disc.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in {"apt-get", "sudo"} else None,
    )
    assert get_mkvtoolnix_install_command() == ["apt-get", "install", "-y", "mkvtoolnix"]

    fake_os.geteuid = lambda: 1000
    assert get_mkvtoolnix_install_command() == ["sudo", "apt-get", "install", "-y", "mkvtoolnix"]

    monkeypatch.setattr(
        disc.shutil,
        "which",
        lambda name: "/usr/bin/apt-get" if name == "apt-get" else None,
    )
    assert get_mkvtoolnix_install_command() == ["apt-get", "install", "-y", "mkvtoolnix"]


def test_find_sidecar_tracks_multi_dir_recursive_and_pattern_rules(tmp_path: Path) -> None:
    vid = tmp_path / "Ep01.mkv"
    vid.write_bytes(b"v")

    ani_dir = tmp_path / "Rus Sound" / "[AniMedia]"
    osl_dir = tmp_path / "Rus Sound" / "[OSLIKt]"
    sub_dir = tmp_path / "RUS Subs"
    for d in (ani_dir, osl_dir, sub_dir):
        d.mkdir(parents=True)

    mka_ani = ani_dir / "Ep01.mka"
    mka_osl = osl_dir / "Ep01.mka"
    ass_sub = sub_dir / "Ep01.ass"
    mka_ani.write_bytes(b"a1")
    mka_osl.write_bytes(b"a2")
    ass_sub.write_text("Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Привет", encoding="utf-8")

    rule_ani = parse_sidecar_rule(r"[AniMedia]\*.mka:lang=rus,name=Russian (AniMedia),default=no")
    rule_mka_fallback = parse_sidecar_rule(".mka:lang=rus,name=Russian ({parent}),default=no")
    rule_ass = parse_sidecar_rule("*/RUS Subs/*.ass:lang=rus,name=Russian (ASS),default=yes")

    assert rule_ani.pattern == "[AniMedia]/*.mka"
    assert rule_ani.extension == ".mka"

    found = find_sidecar_tracks(
        vid,
        search_dirs=[Path("Rus Sound"), Path("RUS Subs"), sub_dir],
        recursive=True,
        rules=[rule_ani, rule_mka_fallback, rule_ass],
    )
    assert len(found) == 3
    by_path = {t.path.resolve(): t for t in found}
    assert by_path[mka_ani.resolve()].name == "Russian (AniMedia)"
    assert by_path[mka_ani.resolve()].language == "rus"
    assert by_path[mka_ani.resolve()].default is False

    assert by_path[mka_osl.resolve()].name == "Russian ([OSLIKt])"
    assert by_path[mka_osl.resolve()].language == "rus"
    assert by_path[mka_osl.resolve()].default is False

    assert by_path[ass_sub.resolve()].name == "Russian (ASS)"
    assert by_path[ass_sub.resolve()].language == "rus"
    assert by_path[ass_sub.resolve()].default is True
