# AI Agent Skills

AI Toolkit ships **7 bundled AI agent skills** for Antigravity, Claude Code, Cursor, Codex, Windsurf, Copilot, and OpenCode:

- **`cad-tool`** — Core 3D modeling, noise/diorama recipes, scene authoring, CLI & `cad-bridge` error handling
- **`cad-rigging`** — Skeletal rigging, Guide-Pin auto-rigging, DQS/LBS skinning, IK & FBX I/O
- **`cad-macro-automator`** — Headless CLI/IPC/REST bridge automation & recovery matrix
- **`cad-mesh-surgery`** — External mesh healing, unpinching, and watertight hole filling
- **`cad-slicer-sandbox`** — Layer cross-section slicing and printability auditing
- **`cad-visual-inspector`** — Headless multi-view renders and clipping-plane QA
- **`video-tool`** — Lossless MKVToolNix/FFmpeg container and track manipulation

## Install via `skills.sh` / `npx skills`

```bash
# List all available skills
npx skills add sanchousf/ai-toolkit --list

# Install all skills or specific ones
npx skills add sanchousf/ai-toolkit
npx skills add sanchousf/ai-toolkit --skill cad-tool --skill cad-rigging
npx skills add sanchousf/ai-toolkit --skill video-tool
```

## Install via `ai-toolkit` or Toolkit CLIs

```bash
# Install skills for all installed subprojects
ai-toolkit install-skills
ai-toolkit install-skills --scope global --agent claude

# Or per toolkit
cad --install-skills
cad --install-skill workspace --skill cad-rigging
video --install-skills
```
