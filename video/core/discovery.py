"""Discovery of external media tools, video files, and sidecar tracks."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path, PurePosixPath
from typing import Iterable, Optional

from video.core.models import SidecarRule, ToolPaths, TrackAddition, TrackFlagEdit

DEFAULT_VIDEO_EXTENSIONS: tuple[str, ...] = (
    ".mkv",
    ".mp4",
    ".mov",
    ".avi",
    ".webm",
    ".m4v",
    ".ts",
    ".m2ts",
)

AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".mka", ".aac", ".ac3", ".eac3", ".dts", ".dtshd", ".flac", ".mp3", ".ogg", ".opus", ".wav"}
)
SUBTITLE_EXTENSIONS: frozenset[str] = frozenset(
    {".srt", ".ass", ".ssa", ".sup", ".sub", ".idx", ".vtt", ".mks"}
)
SIDECAR_EXTENSIONS: frozenset[str] = AUDIO_EXTENSIONS | SUBTITLE_EXTENSIONS

# Common ISO 639-1 (2-letter) -> ISO 639-2/B (3-letter) codes used by MKVToolNix
ISO2_TO_ISO3: dict[str, str] = {
    "ar": "ara",
    "cs": "cze",
    "da": "dan",
    "de": "ger",
    "el": "gre",
    "en": "eng",
    "es": "spa",
    "fi": "fin",
    "fr": "fre",
    "he": "heb",
    "hi": "hin",
    "hu": "hun",
    "it": "ita",
    "ja": "jpn",
    "ko": "kor",
    "nl": "dut",
    "no": "nor",
    "pl": "pol",
    "pt": "por",
    "ro": "rum",
    "ru": "rus",
    "sv": "swe",
    "th": "tha",
    "tr": "tur",
    "uk": "ukr",
    "vi": "vie",
    "zh": "chi",
}
KNOWN_ISO3: frozenset[str] = frozenset(ISO2_TO_ISO3.values()) | frozenset(
    {"und", "zxx", "eng", "spa", "fra", "deu", "jpn", "kor", "zho", "rus", "ita", "por"}
)


def _find_binary(name: str, extra_dirs: Iterable[Path]) -> Optional[Path]:
    """Locate an executable by checking extra directories first, then PATH."""
    exe_names = [f"{name}.exe", name] if os.name == "nt" else [name]
    for directory in extra_dirs:
        if not directory.is_dir():
            continue
        for exe in exe_names:
            candidate = directory / exe
            if candidate.is_file():
                return candidate
    found = shutil.which(name)
    return Path(found) if found else None


def find_tools(
    mkvtoolnix_dir: Optional[Path] = None,
    ffmpeg_dir: Optional[Path] = None,
) -> ToolPaths:
    """Discover installed MKVToolNix and FFmpeg binaries."""
    mkv_dirs: list[Path] = []
    if mkvtoolnix_dir:
        mkv_dirs.append(Path(mkvtoolnix_dir))
    if env_mkv := os.environ.get("MKVTOOLNIX_HOME"):
        mkv_dirs.append(Path(env_mkv))
    if os.name == "nt":
        mkv_dirs.extend(
            [
                Path(r"C:\Program Files\MKVToolNix"),
                Path(r"C:\Program Files (x86)\MKVToolNix"),
            ]
        )
    else:
        mkv_dirs.extend([Path("/usr/bin"), Path("/usr/local/bin"), Path("/opt/homebrew/bin")])

    ff_dirs: list[Path] = []
    if ffmpeg_dir:
        ff_dirs.append(Path(ffmpeg_dir))
    if env_ff := os.environ.get("FFMPEG_HOME"):
        ff_dirs.append(Path(env_ff))
        ff_dirs.append(Path(env_ff) / "bin")
    if os.name == "nt":
        ff_dirs.extend(
            [
                Path(r"C:\Program Files\ffmpeg\bin"),
                Path(r"C:\ffmpeg\bin"),
            ]
        )
    else:
        ff_dirs.extend([Path("/usr/bin"), Path("/usr/local/bin"), Path("/opt/homebrew/bin")])

    ff_bin = _find_binary("ffmpeg", ff_dirs)
    fp_bin = _find_binary("ffprobe", ff_dirs)
    if ff_bin is None or fp_bin is None:
        try:
            from static_ffmpeg import run as _static_ffmpeg_run  # type: ignore[import-not-found]

            s_ff, s_fp = _static_ffmpeg_run.get_or_fetch_platform_executables_else_raise()
            if ff_bin is None and s_ff:
                ff_bin = Path(s_ff)
            if fp_bin is None and s_fp:
                fp_bin = Path(s_fp)
        except Exception:
            pass

    return ToolPaths(
        mkvmerge=_find_binary("mkvmerge", mkv_dirs),
        mkvextract=_find_binary("mkvextract", mkv_dirs),
        mkvpropedit=_find_binary("mkvpropedit", mkv_dirs),
        ffmpeg=ff_bin,
        ffprobe=fp_bin,
    )


def get_mkvtoolnix_install_command() -> Optional[list[str]]:
    """Return the native OS package manager command to install MKVToolNix, if available."""
    if os.name == "nt":
        if shutil.which("winget"):
            return ["winget", "install", "--id", "MoritzBunkus.MKVToolNix", "-e"]
        if shutil.which("scoop"):
            return ["scoop", "install", "mkvtoolnix"]
        if shutil.which("choco"):
            return ["choco", "install", "mkvtoolnix", "-y"]
        return None
    if shutil.which("brew"):
        return ["brew", "install", "mkvtoolnix"]

    is_root = getattr(os, "geteuid", lambda: 1)() == 0
    prefix = [] if (is_root or not shutil.which("sudo")) else ["sudo"]

    if shutil.which("apt-get"):
        return [*prefix, "apt-get", "install", "-y", "mkvtoolnix"]
    if shutil.which("dnf"):
        return [*prefix, "dnf", "install", "-y", "mkvtoolnix"]
    if shutil.which("pacman"):
        return [*prefix, "pacman", "-S", "--noconfirm", "mkvtoolnix-cli"]
    return None


def normalize_language(lang: Optional[str]) -> Optional[str]:
    """Normalize a 2-letter or 3-letter language tag to ISO 639-2 when known."""
    if not lang:
        return None
    cleaned = lang.strip().lower()
    if len(cleaned) == 2 and cleaned in ISO2_TO_ISO3:
        return ISO2_TO_ISO3[cleaned]
    return cleaned


def discover_videos(
    target: Path,
    recursive: bool = False,
    extensions: Optional[Iterable[str]] = None,
) -> list[Path]:
    """Return a sorted list of video files from a single file path or directory."""
    target = Path(target)
    if not target.exists():
        raise FileNotFoundError(f"Target path does not exist: {target}")

    if target.is_file():
        return [target]

    if not target.is_dir():
        raise ValueError(f"Target path is neither a file nor a directory: {target}")

    ext_set = {
        (e.lower() if e.startswith(".") else f".{e.lower()}")
        for e in (extensions if extensions is not None else DEFAULT_VIDEO_EXTENSIONS)
    }
    iterator = target.rglob("*") if recursive else target.iterdir()
    files = [p for p in iterator if p.is_file() and p.suffix.lower() in ext_set]
    return sorted(files)


def parse_sidecar_metadata(
    video_path: Path,
    sidecar_path: Path,
) -> tuple[Optional[str], bool, Optional[str]]:
    """Infer (language, forced, track_name) from a sidecar filename relative to the video.

    Examples for video `Movie.mkv`:
    - `Movie.en.srt` -> ("eng", False, None)
    - `Movie.spa.forced.srt` -> ("spa", True, None)
    - `Movie.eng.Commentary.ac3` -> ("eng", False, "Commentary")
    """
    stem = video_path.stem
    sidecar_stem = sidecar_path.stem
    if sidecar_stem == stem:
        return None, False, None

    remainder = sidecar_stem[len(stem) :]
    if remainder.startswith("."):
        remainder = remainder[1:]
    tokens = [tok for tok in remainder.split(".") if tok]

    language: Optional[str] = None
    forced = False
    name_parts: list[str] = []

    for tok in tokens:
        low = tok.lower()
        if low == "forced":
            forced = True
        elif language is None and (low in ISO2_TO_ISO3 or low in KNOWN_ISO3):
            language = normalize_language(low)
        else:
            name_parts.append(tok)

    track_name = " ".join(name_parts) if name_parts else None
    return language, forced, track_name


TEXT_SUBTITLE_EXTENSIONS: frozenset[str] = frozenset({".srt", ".ass", ".ssa", ".vtt"})


def _parse_bool(val: str) -> bool:
    low = val.strip().lower()
    if low in {"1", "true", "yes", "y", "on"}:
        return True
    if low in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {val!r}")


def _parse_kv_fields(raw_fields: str) -> dict[str, str]:
    """Parse comma-separated `key=value` pairs."""
    result: dict[str, str] = {}
    for part in raw_fields.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Expected key=value in {part!r}")
        key, val = part.split("=", 1)
        result[key.strip().lower()] = val.strip()
    return result


def parse_sidecar_rule(raw: str) -> SidecarRule:
    """Parse `<ext|glob>:lang=...,name=...,default=yes|no,forced=yes|no,delay=0`."""
    if ":" not in raw:
        raise ValueError(f"Sidecar rule must be '<ext|glob>:<key=val,...>', got: {raw!r}")
    selector_part, kv_part = raw.split(":", 1)
    selector = selector_part.strip()
    if not selector:
        raise ValueError(f"Empty selector in sidecar rule: {raw!r}")

    is_pattern = any(ch in selector for ch in ("/", "\\", "*", "?", "["))
    pattern: Optional[str] = None
    if is_pattern:
        pattern = selector.replace("\\", "/")
        ext = Path(pattern).suffix.lower()
    else:
        ext = selector.lower()
        if not ext.startswith("."):
            ext = f".{ext}"

    fields = _parse_kv_fields(kv_part)
    return SidecarRule(
        extension=ext,
        language=normalize_language(fields.get("lang")),
        name=fields.get("name"),
        default=_parse_bool(fields["default"]) if "default" in fields else None,
        forced=_parse_bool(fields["forced"]) if "forced" in fields else None,
        delay_ms=int(fields["delay"]) if "delay" in fields else 0,
        pattern=pattern,
        charset=fields.get("charset"),
    )


def parse_track_flag_edit(raw: str) -> TrackFlagEdit:
    """Parse `<track_id>:lang=...,name=...,default=yes|no,forced=yes|no`."""
    if ":" not in raw:
        raise ValueError(f"Track spec must be '<id>:<key=val,...>', got: {raw!r}")
    id_part, kv_part = raw.split(":", 1)
    track_id = int(id_part.strip())
    fields = _parse_kv_fields(kv_part)
    return TrackFlagEdit(
        track_id=track_id,
        language=normalize_language(fields.get("lang")) if "lang" in fields else None,
        name=fields.get("name"),
        default=_parse_bool(fields["default"]) if "default" in fields else None,
        forced=_parse_bool(fields["forced"]) if "forced" in fields else None,
    )


def detect_subtitle_charset(path: Path, max_bytes: int = 16384) -> Optional[str]:
    """Detect non-UTF-8 legacy encoding for text subtitle files, or return None if UTF-8/Unicode."""
    if path.suffix.lower() not in TEXT_SUBTITLE_EXTENSIONS or not path.is_file():
        return None
    try:
        raw = path.read_bytes()[:max_bytes]
    except OSError:
        return None
    if not raw:
        return None
    if raw.startswith((b"\xef\xbb\xbf", b"\xff\xfe", b"\xfe\xff")):
        return None
    try:
        raw.decode("utf-8")
        return None
    except UnicodeDecodeError:
        pass

    # Check Windows-1251 (Cyrillic) by counting decoded Cyrillic characters
    cp1251_text = raw.decode("cp1251", errors="ignore")
    cyrillic = sum(1 for ch in cp1251_text if 0x0400 <= ord(ch) <= 0x04FF)
    non_ascii = sum(1 for b in raw if b >= 0x80)
    if cyrillic >= 10 or (cyrillic >= 5 and non_ascii > 0 and cyrillic / non_ascii > 0.5):
        return "cp1251"

    # Check Shift-JIS / CP932 (Japanese)
    try:
        sjis_text = raw.decode("cp932")
        kana = sum(1 for ch in sjis_text if (0x3040 <= ord(ch) <= 0x309F) or (0x30A0 <= ord(ch) <= 0x30FF))
        if kana >= 5:
            return "cp932"
    except UnicodeDecodeError:
        pass

    # Check GBK (Chinese) and EUC-KR (Korean)
    for enc, lo, hi in (("gbk", 0x4E00, 0x9FFF), ("euc-kr", 0xAC00, 0xD7AF)):
        try:
            decoded = raw.decode(enc)
            if sum(1 for ch in decoded if lo <= ord(ch) <= hi) >= 10:
                return enc
        except UnicodeDecodeError:
            pass

    return None


def detect_subtitle_language(path: Path, max_bytes: int = 16384) -> Optional[str]:
    """Heuristically detect non-Latin subtitle language from text content."""
    if path.suffix.lower() not in TEXT_SUBTITLE_EXTENSIONS or not path.is_file():
        return None
    try:
        raw = path.read_bytes()[:max_bytes]
    except OSError:
        return None
    try:
        sample = raw.decode("utf-8")
    except UnicodeDecodeError:
        enc = detect_subtitle_charset(path, max_bytes=max_bytes)
        sample = raw.decode(enc or "utf-8", errors="ignore")

    counts = {"rus": 0, "jpn": 0, "kor": 0, "chi": 0, "ara": 0, "heb": 0, "gre": 0}
    for ch in sample:
        code = ord(ch)
        if 0x0400 <= code <= 0x04FF:
            counts["rus"] += 1
        elif (0x3040 <= code <= 0x309F) or (0x30A0 <= code <= 0x30FF):
            counts["jpn"] += 1
        elif 0xAC00 <= code <= 0xD7AF:
            counts["kor"] += 1
        elif 0x4E00 <= code <= 0x9FFF:
            counts["chi"] += 1
        elif 0x0600 <= code <= 0x06FF:
            counts["ara"] += 1
        elif 0x0590 <= code <= 0x05FF:
            counts["heb"] += 1
        elif 0x0370 <= code <= 0x03FF:
            counts["gre"] += 1

    best_lang, best_count = max(counts.items(), key=lambda item: item[1])
    # Japanese uses Kanji (0x4E00..0x9FFF) alongside Kana; prefer jpn if Kana is present
    if counts["jpn"] >= 5:
        return "jpn"
    return best_lang if best_count >= 10 else None


def _escape_glob_brackets(pattern: str) -> str:
    """Escape literal `[` and `]` so folder names like `[AniMedia]` match literally."""
    out: list[str] = []
    for ch in pattern:
        if ch == "[":
            out.append("[[]")
        elif ch == "]":
            out.append("[]]")
        else:
            out.append(ch)
    return "".join(out)


def _match_glob_with_literal_brackets(target: PurePosixPath, pat: str) -> bool:
    """Match a glob pattern, preferring literal `[...]` folder names over character classes."""
    if "[" in pat or "]" in pat:
        if target.match(_escape_glob_brackets(pat)):
            return True
    return target.match(pat)


def _match_sidecar_rule(
    candidate: Path,
    pattern_rules: list[SidecarRule],
    ext_rules: dict[str, SidecarRule],
) -> Optional[SidecarRule]:
    """Return the first matching path-pattern rule, falling back to extension rules."""
    if pattern_rules:
        cand_posix = PurePosixPath(candidate.as_posix().lower())
        parent_posix = PurePosixPath(candidate.parent.name.lower())
        for rule in pattern_rules:
            pat = (rule.pattern or "").lower()
            if pat.startswith("**/"):
                pat = pat[3:]
            if not pat:
                continue
            if _match_glob_with_literal_brackets(cand_posix, pat):
                return rule
            if "/" not in pat and _match_glob_with_literal_brackets(parent_posix, pat):
                return rule
    return ext_rules.get(candidate.suffix.lower())


_TAG_RE = re.compile(r"\[[^\]]+\]")


def _render_sidecar_name(template: Optional[str], candidate: Path) -> Optional[str]:
    """Expand `{parent}`, `{tag}`, `{stem}`, and `{ext}` placeholders in a sidecar track name."""
    if template is None:
        return None
    tag_match = _TAG_RE.search(candidate.parent.name)
    tag = tag_match.group(0) if tag_match else ""
    return (
        template.replace("{parent}", candidate.parent.name)
        .replace("{tag}", tag)
        .replace("{stem}", candidate.stem)
        .replace("{ext}", candidate.suffix.lstrip("."))
    )


def _expand_sidecar_dir(video_dir: Path, directory: Path) -> list[Path]:
    """Resolve a single `--sidecar-dir` entry (including globs and video-relative paths)."""
    if not directory.is_absolute():
        rel_candidate = video_dir / directory
        if rel_candidate.is_dir():
            return [rel_candidate]
        if directory.is_dir():
            return [directory]
    elif directory.is_dir():
        return [directory]

    dir_str = str(directory)
    has_glob = any(ch in dir_str for ch in ("*", "?", "["))
    if not has_glob:
        return []

    if not directory.is_absolute():
        rel_matches = sorted(p for p in video_dir.glob(dir_str) if p.is_dir())
        if rel_matches:
            return rel_matches
        return sorted(p for p in Path(".").glob(dir_str) if p.is_dir())

    anchor = Path(directory.anchor) if directory.anchor else Path("/")
    rel_pat = str(directory.relative_to(anchor))
    return sorted(p for p in anchor.glob(rel_pat) if p.is_dir())


def _resolve_sidecar_dirs(
    video_path: Path,
    search_dir: Optional[Path],
    search_dirs: Optional[Iterable[Path]],
) -> list[Path]:
    """Resolve and deduplicate sidecar search directories."""
    raw_dirs: list[Path] = []
    if search_dir is not None:
        raw_dirs.append(Path(search_dir))
    if search_dirs is not None:
        raw_dirs.extend(Path(d) for d in search_dirs)
    if not raw_dirs:
        raw_dirs.append(video_path.parent)

    resolved: list[Path] = []
    seen: set[Path] = set()
    for raw in raw_dirs:
        for directory in _expand_sidecar_dir(video_path.parent, raw):
            key = directory.resolve()
            if key not in seen:
                seen.add(key)
                resolved.append(directory)
    return resolved


def find_sidecar_tracks(
    video_path: Path,
    search_dir: Optional[Path] = None,
    rules: Optional[Iterable[SidecarRule]] = None,
    search_dirs: Optional[Iterable[Path]] = None,
    recursive: bool = False,
) -> list[TrackAddition]:
    """Find sidecar audio/subtitle files matching `<video_stem>.*` in sidecar directory(ies)."""
    directories = _resolve_sidecar_dirs(video_path, search_dir, search_dirs)
    if not directories:
        return []

    pattern_rules: list[SidecarRule] = []
    ext_rules: dict[str, SidecarRule] = {}
    for rule in rules or ():
        if rule.pattern:
            pattern_rules.append(rule)
        else:
            ext = rule.extension.lower() if rule.extension.startswith(".") else f".{rule.extension.lower()}"
            ext_rules[ext] = rule

    stem = video_path.stem
    video_resolved = video_path.resolve()
    seen_files: set[Path] = set()
    matches: list[TrackAddition] = []

    for directory in directories:
        iterator = sorted(directory.rglob("*")) if recursive else sorted(directory.iterdir())
        for candidate in iterator:
            if not candidate.is_file():
                continue
            cand_resolved = candidate.resolve()
            if cand_resolved == video_resolved or cand_resolved in seen_files:
                continue
            ext = candidate.suffix.lower()
            if ext not in SIDECAR_EXTENSIONS:
                continue
            c_stem = candidate.stem
            if c_stem == stem or c_stem.startswith(f"{stem}."):
                seen_files.add(cand_resolved)
                lang, forced, name = parse_sidecar_metadata(video_path, candidate)
                rule = _match_sidecar_rule(candidate, pattern_rules, ext_rules)
                if rule:
                    lang = rule.language or lang
                    name = _render_sidecar_name(rule.name, candidate) if rule.name is not None else name
                    forced_val = rule.forced if rule.forced is not None else (True if forced else None)
                    default_val = rule.default
                    delay_ms = rule.delay_ms
                    charset_val = rule.charset
                else:
                    forced_val = True if forced else None
                    default_val = None
                    delay_ms = 0
                    charset_val = None

                if lang is None:
                    lang = detect_subtitle_language(candidate)
                if charset_val is None and ext in TEXT_SUBTITLE_EXTENSIONS:
                    charset_val = detect_subtitle_charset(candidate)

                matches.append(
                    TrackAddition(
                        path=candidate,
                        language=lang,
                        name=name,
                        default=default_val,
                        forced=forced_val,
                        delay_ms=delay_ms,
                        charset=charset_val,
                    )
                )
    return matches
