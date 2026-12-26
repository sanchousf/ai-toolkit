# Projects & Configuration

This section covers how CAD projects are structured, what each configuration file does, how scenes work, how to group objects, how caching keeps the viewer fast, and how to build animated scenes.

## Project Directory Layout

A typical CAD project created with `cad init` looks like this:

```text
my_cad_project/
├── cad.config.json        # Project configuration (shared with team / git)
├── cad_project.json       # Project metadata (created by `cad project init`)
├── .cad/
│   ├── settings.json      # Workspace viewer settings (UI layout, camera, gizmo)
│   ├── cache/             # Persistent scoped geometry cache (.npz, pickle-free)
│   └── tmp/               # Ephemeral strict-sandbox run dirs (auto-cleaned)
├── scenes/                # Python scene scripts (.py)
│   ├── simple_box.py
│   └── assembly.py
├── assets/                # Bundled 3D/2D assets (STL, FBX, STEP, SVG, etc.)
└── output/                # Exported STL / 3MF / GLB / PNG files
```

## Project Configuration File (`cad.config.json`, `.cadrc`, or `pyproject.toml`)

The **project file** tells `cad`, `cad save`, `cad check`, and `cad-bridge` where to find your scenes and how to build/validate them. Discovery searches upward from your current directory to the Git root in priority order: `.cadrc` → `cad.config.json` → `pyproject.toml` (`[tool.cad]`).

```json
{
  "name": "My Enclosure Project",
  "scenes_dir": ["scenes", "../shared_parts"],
  "default_scene": "assembly",
  "export_dir": "output",
  "units": "mm",
  "printer_bed": "bambu",
  "bridge_port": 8765,
  "merge": true
}
```

| Key | Purpose |
| :--- | :--- |
| `scenes_dir` / `scenes_dirs` | Single folder (`"scenes"`) or list of folders (`["scenes", "../shared_parts"]`) scanned for `.py` scene scripts (resolved relative to the config file). |
| `default_scene` | Scene stem or class name opened automatically when running `cad` with no arguments. |
| `export_dir` | Default output directory for `cad save` exports. |
| `printer_bed` | Printer build-volume preset (`"bambu"`, `"k1_max"`, `"voron350"`, etc.) or `"WxDxH"` string used by `cad check` and **Print Check**. |
| `bridge_port` | TCP port for the CollabBridge HTTP server (default `8765`). |
| `merge` / `voxel_size` | Default boolean merge and SDF meshing settings for headless exports. |

## Viewer Settings File (`.cad/settings.json` & Global `settings.json`)

The **viewer settings file** stores your personal interactive UI preferences — separate from `cad.config.json` so tweaking viewport options doesn't dirty your project config:

- **Workspace Viewer Settings**: `<project>/.cad/settings.json` — overrides settings for the current project only.
- **Global Viewer Settings**:
    - Windows: `%APPDATA%\ai-toolkit-cad\settings.json`
    - macOS: `~/Library/Application Support/ai-toolkit-cad/settings.json`
    - Linux: `~/.config/ai-toolkit-cad/settings.json`
- **Layering Order**: `Built-in Defaults` → `Global settings.json` → `Workspace .cad/settings.json`.
- **What is stored**: Render mode (`Shaded + Wireframe`, `Shaded`, etc.), selection highlight style, grid/axes/HUD visibility, camera speed & mouse inversion, gizmo space & snap steps, rigging display options, and **`panel_sections`** (which properties panels and inner sections are folded or expanded).

You can inspect or edit viewer settings from the **Editor Settings** section in the viewer or via CLI:

```bash
cad config set selection_highlight_mode Silhouette --global
cad config get selection_highlight_mode
cad config reset --global
```

## Scene Isolation, `.cadpkg` Packaging & Trusted Project Folders

All scene execution (`cad`, `cad save`, `cad check`, `cad-bridge push-code`) and static 3D asset imports (`.fbx`, `.stl`, `.glb`, `.step`, …) run inside an **out-of-process OS sandbox** (`1 scene = 1 isolated worker`, pickle-free IPC, OS-enforced kernel isolation via **Windows AppContainer** + Hidden Win32 Desktop + Job Object, **Linux `bwrap`**, and **macOS Seatbelt** — blocking network/localhost, child processes, unauthorized files, and display/desktop access even from native DLLs / `ctypes` — plus RAM/CPU/timeout caps):

| Input / Tier | Filesystem Access | Cache Scope |
| :--- | :--- | :--- |
| **Standalone `.py` / `push_code`** | None (script sent over IPC) | Ephemeral per-session cache |
| **Static 3D Asset (`.fbx`, `.stl`, `.step`, …)** | Single file read-only | Ephemeral per-session cache |
| **Packaged `.cadpkg`** | Read-only isolated extracted dir | Prepacked RO `.cad/cache/` + ephemeral session cache |
| **Trusted Project Folder** | Scoped to that project folder only | `<project>/.cad/cache/` |

- **Create, exclude & pack projects:**
  - `cad project init ./my_robot [--name "My Robot"] [--no-trust]` scaffolds `cad_project.json`, `scenes/main.py`, `assets/`, and a prefilled `.cadignore`.
  - `cad project init-ignore [dir]` writes a default `.cadignore` into an existing project (fails if one already exists).
  - `cad project pack ./my_robot [-o my_robot.cadpkg] [--include-cache] [--entry rel.py] [--name title] [--exclude glob]... [--sign [KEY_FILE]]` honors `.cadignore` (with `!pattern` negation), records SHA-256 `file_hashes` + `content_digest` in `manifest.json` (leaving `params.json` tweakable), optionally signs with Ed25519 (defaulting to `~/.cad/.cadkey.json` when `--sign` has no argument), and runs a post-pack security check.
  - `cad project inspect my_robot.cadpkg [--json]` performs zero-execution pre-flight inspection (file/asset/cache sizes, SHA-256 integrity, Ed25519 signature status, and static Python AST scan).
  - `cad project unpack my_robot.cadpkg ./edit_dir [--trust]` extracts safely into an empty directory.
- **Pre-flight risk prompts & approvals:** Opening a `.cadpkg`, `.py` scene, or project directory runs zero-execution inspection automatically. Clean targets open silently; `medium`/`high`-risk targets display flagged items (plus any Reduced Safety Mode / Sandbox OFF warning upfront) and offer `[y]` open once, `[a]` always open until files change or isolation weakens (stored in host-owned `approved_targets.json`), or `[N]` cancel (`-y`/`--yes` skips interactive prompts). In the Viewer, a foldable **Security & Signature** panel displays a vivid status card (`[VERIFIED SIGNATURE]`, `[SIGNED — UNKNOWN KEY]`, `[INVALID SIGNATURE]`, or `[UNSIGNED]`) alongside Isolation and SHA-256 Integrity status.
- **Manage trust registry & Ed25519 signing keys (host-owned, never inside a project):**
  - Folders: `cad trust list`, `cad trust add <dir> --yes`, `cad trust remove <dir>`. Broad/sensitive folders (`C:\`, `~`, `Downloads`, `.ssh`, etc.) are rejected, and Windows Mark-of-the-Web (`Zone.Identifier`) files inside trusted folders are automatically downgraded to zero-FS sandbox.
  - Signing keys (zero-dependency RFC 8032 Ed25519):
    - `cad trust new-signature [--name AUTHOR] [--file PATH] [--no-trust] [-y|--yes]` — creates your Ed25519 keypair (defaults to `~/.cad/.cadkey.json` + `~/.cad/.cadpub` so keys survive Python upgrades), automatically adds the public key to your host keyring (`trusted_keys.json`), and prints the shareable `cadpub1:...` string. Prompts before overwriting an existing key.
    - `cad trust keygen [prefix] [--name AUTHOR]` — lower-level keypair generator writing `<prefix>.cadkey.json` and `<prefix>.cadpub` without auto-trusting (default prefix `./cad_author`).
    - `cad trust key-add <name> <pubkey_or_file>` — registers an author/library public key (accepts a `.cadpub` file path or raw `cadpub1:...` string) under local label `<name>` in host app-data `trusted_keys.json`.
    - `cad trust key-list` / `cad trust key-remove <name_or_key_id>` — lists or removes trusted keys by display name or 16-char `key_id`.
- **Host-owned sandbox limits & strict signature policy:** Configure defaults globally in `%LOCALAPPDATA%\ai-toolkit\cad\sandbox.json` (Windows) / `~/.config/ai-toolkit/cad/sandbox.json` (Linux/macOS), or pass `--sandbox-config <file>`, `--sandbox-strict`, `--sandbox-require-signed` (`"require_signed_packages": true` to reject unsigned/unverified `.cadpkg` files), `--sandbox-timeout`, `--sandbox-max-memory`, `--sandbox-max-cpu-percent`, `--sandbox-max-cpu-count`, `--sandbox-max-cpu-time`, `--sandbox-max-package-size`, or `--unsafe-no-sandbox` via CLI.

> For a plain-English guide to how OS sandboxing, pre-flight inspection, SHA-256 hashes, and Ed25519 signatures work, see the dedicated **[Security](../security/index.md)** documentation section.

## In This Section

- **[Scenes & Multi-Module Composition](scenes.md)** — `CadScene` lifecycle, simple single-box example, and parent + child scenes across modules.
- **[Custom Scene UI & HUDs](custom-ui/index.md)** — Sandbox-safe `SceneUI` widgets, dynamic code-driven UI, `ui.async_button()`, custom viewport HUDs, draggable 3D handles, and sidebar ↔ HUD syncing.
- **[Loading Progress & Stages](progress.md)** — Scene loading progress bar, default output, `report_progress()`, and custom stages.
- **[ObjectGroup vs. SDFGroup](groups.md)** — Choosing between hierarchical assemblies and volumetric SDF fusion.
- **[Scene Caching & Performance](caching.md)** — Automatic `get_model()` / GPU VBO caching, `@memoize_geometry`, and good vs. bad practices.
- **[Animated Scenes](animation.md)** — Building smooth 60 FPS live animations with `is_animated` and `get_model()`.
