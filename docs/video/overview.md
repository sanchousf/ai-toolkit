# Video Toolkit Overview

The **Video Toolkit** (`sanchousf-ai-toolkit-video`) provides fast, lossless (**zero-reencode**) video container and audio/subtitle track manipulation via **MKVToolNix** and **FFmpeg** (`-c copy`), with a CLI, Python API, and built-in **Model Context Protocol (MCP) server** (`video-mcp` / `uvx sanchousf-ai-toolkit-video`, see [MCP Servers](../getting-started/mcp.md)).

## Backend Setup

```bash
pip install sanchousf-ai-toolkit-video
video setup --check                 # Check MKVToolNix & FFmpeg paths
video setup --install-mkvtoolnix    # Install MKVToolNix via system package manager
```

## Common Track Commands (`video tracks`)

```bash
# Inspect single file or recursive folder as JSON
video tracks info movie.mkv
video tracks info ./movies --recursive --json

# Add audio or subtitle tracks losslessly (zero re-encoding)
video tracks add movie.mkv --track audio_fr.ac3 --lang fre --name "French 5.1"
video tracks add movie.mkv --track subs_en.srt --lang eng --default
video tracks add movie.mkv --track subs_jp.srt --lang jpn --sub-charset cp932

# Extract or remove tracks by ID or language
video tracks extract movie.mkv --track 2 --output ./extracted/
video tracks remove movie.mkv --lang ger --in-place

# Instant in-place MKV header flag edits via mkvpropedit
video tracks set-flags movie.mkv --spec "a:1:lang=eng,default=true;s:1:forced=false"

# Batch auto-sidecars across a folder with parallel workers, glob --sidecar-dir, and rules
# (auto-detects non-Latin scripts and legacy subtitle charsets like cp1251/cp932/gbk/euc-kr)
video tracks add ./episodes --recursive --auto-sidecars --jobs 4 --dry-run
video tracks add ./episodes --auto-sidecars --sidecar-dir "Dubs *" \
  --sidecar-rule "*[Dub]*:lang=eng,name=English {tag},default=no" --in-place --jobs 4
```
