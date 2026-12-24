# Packaging, `.cadignore` & Pre-Flight Inspection

## Sharing Projects as `.cadpkg` Archives

A **`.cadpkg`** file is a self-contained, shareable bundle of your CAD project — containing your `.py` scenes, helper modules, 3D/image assets, `manifest.json` (with SHA-256 hashes and optional Ed25519 signature), `params.json` (user tweaks), and optionally prepacked `.cad/cache/*.npz` geometry for instant loading.

```bash
# 1. Create a new project (automatically creates a prefilled .cadignore)
cad project init ./my_robot --name "My Robot"

# 2. Or add a default .cadignore to an existing project folder
cad project init-ignore ./existing_project

# 3. Pack into a shareable .cadpkg archive
cad project pack ./my_robot -o my_robot.cadpkg --include-cache

# 4. Unpack a .cadpkg into an empty folder when you want to edit its code
cad project unpack my_robot.cadpkg ./my_robot_edit --trust
```

- **Omitting optional flags:** `--name` defaults to the folder name, `-o` defaults to `<parent>/<folder>.cadpkg`, and `--entry` defaults to the first `.py` scene alphabetically.
- **Zip-slip & bomb protection:** Extraction blocks path traversal (`../`), symlinks, NTFS Alternate Data Streams (`:`), Windows reserved device names (`CON`, `NUL`, `COM1`), and header-spoofed zip bombs via streaming byte counting.

---

## Controlling What Gets Packed (`.cadignore` & `--exclude`)

To keep packages clean and avoid accidentally bundling AI agent scripts, IDE settings, or old `.cadpkg` files, `cad project pack` uses **`.cadignore`** (gitignore-style glob patterns with `!pattern` negation):

- New projects created with `cad project init` automatically include a prefilled `.cadignore` excluding `.agents/`, `.claude/`, `.cursor/`, `.gemini/`, `.vscode/`, `.idea/`, `.git/`, `.venv/`, `__pycache__/`, `*.pyc`, `*.cadpkg`, `node_modules/`, `.DS_Store`, and `Thumbs.db`.
- If `.cadignore` **exists** in your project (even if empty), `cad project pack` obeys **only** your `.cadignore` + any `--exclude` flags — giving you 100% control (including `!path` to re-include a specific file inside an ignored folder).
- If an existing folder has **no `.cadignore`**, `cad project pack` applies the safe built-in defaults automatically (pass `--no-default-ignore` to disable, or run `cad project init-ignore` to generate an editable `.cadignore`).
- You can also exclude files on the fly with repeatable `-e` / `--exclude <glob>` flags:

```bash
cad project pack ./my_robot --exclude "scratch/*" --exclude "*.blend1"
```

---

## Zero-Execution Pre-Flight Inspection

Before running a single line of Python from an unknown `.cadpkg`, `.py` scene, or project folder, CAD can inspect it completely statically:

```bash
# Human-readable inspection report
cad project inspect mystery_model.cadpkg

# Machine-readable JSON (for CI or AI agents)
cad project inspect mystery_model.cadpkg --json
```

What the inspector checks **without extracting or running any code**:

1. **Archive & manifest integrity:** Validates `manifest.json` signature, zip-slip/symlink safety, file count, size limits, and every file's **SHA-256 hash**.
2. **File & size breakdown:** Lists every scene `.py`, asset, prepacked `.cad/cache/` file, and metadata file with exact sizes.
3. **Static Python AST security scan:** Parses every `.py` file with `ast.parse()` and flags suspicious imports/calls:
   - **High risk:** `ctypes`, `cffi`, `win32api`, `subprocess`, `socket`, `urllib`, `requests`, `httpx`, `pickle`, `eval()`, `exec()`, `__import__()`, `os.system()`, `os.popen()`, `os.startfile()`.
   - **Medium risk:** `importlib`, `webbrowser`, `multiprocessing`, `compile()`, `os.remove()`, `shutil.rmtree()`, syntax errors.
   - **Low risk:** `open()`, `shutil`.
4. **Automatic post-pack check:** `cad project pack` runs this scan automatically right after creating your `.cadpkg` and warns you if any accidental dev/helper script triggered a `MEDIUM` or `HIGH` finding.

---

## Automatic Risk Prompts & "Always Open Until Changed"

Whenever you open a `.cadpkg`, `.py` scene, or project folder from the CLI or Viewer `Load / Import`:

- **Clean (or low-risk only) targets:** Open immediately with **zero prompts**.
- **`MEDIUM`- or `HIGH`-risk targets:** CAD displays the flagged `file:line` items — along with any **Reduced Safety Mode** or **Sandbox OFF** warning *before* asking — and gives you three choices:
  - **`y` / Open in Sandbox:** Open once.
  - **`a` / Always Open (Until Changed):** Saves a **SHA-256 content fingerprint** and the active **isolation mode** in host-owned `approved_targets.json` (never inside the project). Future opens skip the prompt silently **unless** any scanned `.py` file or `.cadpkg` changes **or** isolation weakens.
  - **`N` / Cancel:** Abort immediately without executing any code.
- Pass **`-y` / `--yes`** on the CLI to auto-confirm in automated scripts.
