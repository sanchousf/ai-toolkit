# Contributing to AI Toolkit

Thank you for your interest in contributing to **AI Toolkit**!

## Guiding Philosophy

AI Toolkit is built around **human–AI collaboration**: people and AI agents should be able to work together on the exact same live workspace, with full automation as a welcome bonus rather than a rigid black box.

When adding or improving features, please keep these principles in mind:

1. **Human + Agent Parity**: Where practical, expose new capabilities both interactively (in the viewer/CLI) and programmatically (via Python API / `CollabBridge` / JSON output) over the same editable state.
2. **Cross-Platform First**: Keep core features working across Windows, macOS, and Linux. Prefer pure Python (`numpy`, `scipy`, `trimesh`) or well-supported cross-platform wheels over platform-specific C++ dependencies.
3. **In-Memory Safety**: Avoid writing unsolicited files to a user's workspace or modifying files on disk without explicit intent.
4. **Type Stubs & Skills**: Keep `.pyi` stubs (PEP 561) and bundled agent skills (`cad/skills/`, `video/skills/`) in sync with public API changes.

---

## Repository Structure

| Directory | Package | Focus |
| :--- | :--- | :--- |
| `ai_toolkit/` | `sanchousf-ai-toolkit` | Root manager CLI (`ai-toolkit`) & subproject registry |
| `cad/` | `sanchousf-ai-toolkit-cad` | 3D CAD viewer, modeling, SDF, auto-rigging, printability & CollabBridge |
| `video/` | `sanchousf-ai-toolkit-video` | Lossless video container & track manipulation CLI/API |
| `tests/` | Root test suite | Tests for the root `ai-toolkit` manager CLI |

---

## Development Setup

Clone the repository and install development dependencies for the subproject you are working on:

```bash
git clone https://github.com/sanchousf/ai-toolkit.git
cd ai-toolkit

# Root manager CLI
python -m pip install -e . -r requirements-dev.txt

# 3D CAD Toolkit (recommended: use cad/.venv)
cd cad
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -e ".[dev]"
```

For `video/`, install [MKVToolNix](https://mkvtoolnix.download/) and/or FFmpeg (or run `video setup`), then install `video` in editable mode (`pip install -e video`).

---

## Running Tests & Coverage

### Root Manager Tests
```bash
pytest tests/
```

### 3D CAD Toolkit Tests (90% coverage gate on `core/`)
Run from inside `cad/` so `cad/pytest.ini` is picked up:
```bash
cd cad
CAD_DISABLE_SETTINGS_SAVE=1 pytest
```

### Video Toolkit Tests
```bash
pytest video/tests/
```

### Validating Type Stubs & Syncing Skills
Whenever you update public APIs or bundled skills in `cad/`:
```bash
# Verify all .pyi type stubs parse cleanly
pytest --no-cov cad/tests/test_introspection_and_observability.py -k test_all_pyi_type_stubs_syntax

# Sync updated skills into .agents/skills/
python -m cad.view --install-skills workspace --all
```

---

## Pull Request Checklist

- [ ] Changes are focused, well-documented, and cross-platform.
- [ ] New features and bug fixes include unit/regression tests.
- [ ] All relevant test suites pass (including `cad/`'s 90% coverage check on `core/`).
- [ ] `.pyi` type stubs are updated if public signatures changed.
- [ ] `README.md` / subproject `README.md` / bundled `SKILL.md` files are updated for user-facing changes.
- [ ] No personal paths, secrets, temporary artifacts, or `.cad/` settings files are committed.

---

## Reporting Issues

When opening an issue, please include:
- Your OS, Python version, and package version (`cad --version` / `video --version`).
- Minimal steps or a short script to reproduce the problem.
- Full traceback or CLI output if applicable.
