---
name: video-tool
description: >-
  Expert guide for using the AI-Toolkit lossless (zero-reencode) video container
  and track manipulation toolkit (`video tracks`, `video --install-skills`, and
  `video.core` Python API). Activate this skill whenever the user asks to inspect,
  add, extract, or remove audio tracks or subtitles, edit track language/default/forced
  flags, or batch-process video folders without re-encoding.
license: MIT
metadata:
  version: v1
---

# Video Track & Container Skill (`ai-toolkit`)

This skill teaches agents how to inspect and edit video containers (`.mkv`, `.mp4`, `.mov`, `.webm`, `.ts`, etc.) **without re-encoding** using `video tracks`, `video.core`, or the `video-mcp` / `sanchousf-ai-toolkit-video` MCP server (`video_check_backends`, `video_tracks_info`, `video_tracks_cli`).

---

## Prerequisites & Installation

Before running `video` or `video-tracks`, verify the CLI is installed on `PATH`:

```bash
video --version
```

If `video` is not found (for example, when this skill was installed standalone via `npx skills add sanchousf/ai-toolkit`), install the package first:

```bash
pip install sanchousf-ai-toolkit-video
# Upgrade an existing installation if a command or flag is missing:
pip install -U sanchousf-ai-toolkit-video
# (or if managed via ai-toolkit: ai-toolkit update)

# Verify native backends (FFmpeg is bundled; optionally install MKVToolNix for Matroska):
video setup --check
```

---

## Core Principles

1. **Zero Re-Encoding**: All operations use **MKVToolNix** (`mkvmerge`, `mkvextract`, `mkvpropedit`) for Matroska files or **FFmpeg** (`-c copy`, `ffprobe`) for universal containers. Video/audio bitstreams are never transcoded.
2. **Preview Before Destructive Edits**: Pass `--dry-run` before running `--in-place` on user media libraries so the exact underlying `mkvmerge` / `mkvpropedit` / `ffmpeg` commands are verified first.
3. **Safe Defaults**: Without `--output`, `--output-dir`, or `--in-place`, modifying commands write to `<stem>.edited<ext>` instead of overwriting source files.

---

## CLI Commands (`video` / `python -m video`)

| Command | Purpose |
| :--- | :--- |
| `video tracks info <target>` | List video, audio, and subtitle tracks (`--json`, `-r/--recursive`). |
| `video tracks add <target>` | Losslessly mux audio/subtitle tracks (`--track`, `--auto-sidecars`, `--lang`, `--name`, `--default`, `--forced`, `--delay-ms`, `--sub-charset`). |
| `video tracks extract <target>` | Demux/extract audio or subtitle tracks (`--id`, `--type`, `--lang`, `--output-dir`). |
| `video tracks remove <target>` | Strip tracks (`--id`, `--type`, `--no-audio`, `--no-subtitles`, `--lang`, `--keep-lang`). |
| `video tracks set-flags <target>` | Instant in-place MKV header edits via `mkvpropedit` (`--id`, `--lang`, `--name`, `--default`/`--no-default`, `--forced`/`--no-forced`, `--spec`). |
| `video tracks sample <file>` | Cut a short lossless audio-only `.mka` clip (`--id`, `--start`, `--duration`, `--output`) to verify spoken audio language. |
| `video --install-skills [dest]` | Install bundled `video-*` agent skills (`workspace`, `global`, `print`, or custom path). |

---

## Common Workflows

### 1. Inspect a File or Folder
```bash
video tracks info movie.mkv
video tracks info ./library --recursive --json
```

### 2. Add Subtitles or Audio Without Re-Encoding
```bash
# Single file
video tracks add movie.mkv --track movie.en.srt --lang eng --default

# Batch folder using sidecar naming (<stem>.<lang>[.forced][.<name>].<ext>)
# + per-extension rules when sidecar filenames don't contain language tags
video tracks add ./library --auto-sidecars \
  --sidecar-rule ".mka:lang=eng,name=English (AAC),default=no" \
  --sidecar-rule ".ass:lang=rus,name=Russian (ASS),default=yes" \
  --output-dir ./merged --jobs 4

# Subfolder sidecars (repeatable/glob --sidecar-dir resolved per video folder, --sidecar-recursive,
# path-glob rules with literal [...] brackets, {parent} and {tag} templates, and optional charset=)
video tracks add ./library --auto-sidecars \
  --sidecar-dir "Rus Sound *" --sidecar-dir "RUS Subs" --sidecar-recursive \
  --sidecar-rule "*[AniMedia]*:lang=rus,name=Russian {tag},default=no" \
  --sidecar-rule "*[OSLIKt]*:lang=rus,name=Russian {tag},default=no" \
  --sidecar-rule ".srt:lang=rus,name=Russian (SRT),charset=cp1251,default=no" \
  --sidecar-rule ".ass:lang=rus,name=Russian (ASS),default=yes" \
  --in-place --jobs 4
```

### 3. Extract Tracks
```bash
# Extract all audio + subtitle tracks
video tracks extract movie.mkv

# Extract only English/Spanish subtitles into ./subs
video tracks extract ./library --type subtitles --lang eng,spa --output-dir ./subs
```

### 4. Remove Unwanted Tracks
```bash
video tracks remove movie.mkv --no-subtitles --output movie.clean.mkv
video tracks remove ./library --keep-lang eng --in-place
```

### 5. Edit Track Flags In-Place (Instant MKV Header Update)
```bash
video tracks set-flags movie.mkv --id 1 --lang eng --name "English 5.1" --default

# Update multiple tracks in one pass
video tracks set-flags ./library \
  --spec "1:lang=jpn,name=Japanese (FLAC),default=yes" \
  --spec "2:lang=eng,name=English (AAC),default=no" \
  --spec "3:lang=rus,name=Russian (ASS),default=yes"
```

### 6. Auto-Detecting Unknown Audio or Subtitle Language
When the user does not specify a language and metadata is missing (`lang=und`) or untrusted:
1. **Text subtitles (`.srt`, `.ass`, `.ssa`, `.vtt`)**: `add --auto-sidecars` and `--track` automatically detect legacy non-UTF-8 encodings (`cp1251`, `cp932`, `gbk`, `euc-kr` — override with `--sub-charset` or `charset=` in `--sidecar-rule`) and non-Latin scripts (Russian/Cyrillic, Japanese, Korean, Chinese, etc.). For Latin-script subtitles, read the first ~30 dialogue lines.
2. **Audio tracks / `.mka` sidecars**: Cut a short 45-second `.mka` sample (into a scratch/temp directory) and inspect it with `read_file` to listen to the spoken language before tagging:
   ```bash
   video tracks sample movie.mkv --id 2 --start 00:01:00 --duration 45 --output /tmp/sample.mka
   ```
   Then read `/tmp/sample.mka` with your file-reading tool to verify the spoken language, and apply it via `--sidecar-rule` or `video tracks set-flags`.

---

## Python API (`video.core.operations`)

```python
from pathlib import Path
from video.core.operations import (
    inspect_target,
    add_tracks,
    extract_tracks,
    remove_tracks,
    set_track_flags,
)
from video.core.models import TrackAddition

infos = inspect_target(Path("movie.mkv"))
add_tracks(
    Path("movie.mkv"),
    tracks=[TrackAddition(path=Path("movie.en.srt"), language="eng", default=True)],
    in_place=True,
)
```
