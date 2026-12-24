# OS Sandboxing & Resource Limits

## What Is a Sandbox? (Plain-English Guide)

Think of the sandbox as a **locked glass studio room** for each 3D scene:

- You can see the 3D model the scene builds and adjust its sliders safely.
- The scene **cannot reach outside the room** — it cannot read your Documents, browser cookies, passwords, or `.ssh` keys.
- The room has **no internet connection** (not even `localhost`), so a scene cannot phone home or download malware.
- The scene **cannot launch other programs** (`cmd.exe`, PowerShell, bash, installers) or pop up fake windows on your desktop.
- If a buggy or malicious scene enters an infinite loop or tries to eat all your RAM, the OS automatically caps and terminates it without crashing the Viewer.

All of this happens **automatically** whenever you run `cad`, `cad save`, `cad check`, or `cad-bridge push-code` — including when importing static 3D files (`.fbx`, `.stl`, `.glb`, `.step`, …).

---

## How OS Isolation Works Under the Hood

Each scene runs in its own out-of-process worker communicating over a **pickle-free binary IPC protocol** (no arbitrary code deserialization), enforced at the **operating system kernel level** so even native DLLs or `ctypes` calls are blocked:

| Platform | Primary Kernel Backend | What It Enforces |
| :--- | :--- | :--- |
| **Windows** | **Win32 AppContainer** + **Hidden Win32 Desktop** + **Job Object** | Zero-capability AppContainer blocks raw Win32 file/socket APIs; Hidden Desktop blocks GUI hijacking; Job Object caps RAM, CPU %, processes, and kills workers on exit. |
| **Linux** | **Bubblewrap (`bwrap`)** + `RLIMIT_CPU` / affinity | Isolated mount & network namespaces (`--unshare-net`, read-only mounts, no display server). |
| **macOS** | **Seatbelt (`sandbox-exec`)** + `RLIMIT_CPU` | Kernel profile denying network and unauthorized filesystem reads/writes. |

!!! warning "Reduced Safety Mode & Cloud Drives"
    On **Windows**, AppContainer requires real **NTFS** Access Control Lists (ACLs). Virtual/cloud mounts like **Google Drive (`G:\`)** report `FAT32` and do not support NTFS ACLs, so opening a *live folder* directly from `G:\` automatically falls back to **Hidden Desktop + Job Object** (`Reduced Safety Mode`) and displays a visible amber banner plus `[UNSAFE MODE]` in the title bar.

    - **To get full Windows AppContainer isolation:** copy the project to a local NTFS drive (like `C:\`), **or** pack/open it as a `.cadpkg` archive (`.cadpkg` extracts to a local NTFS temp directory, so it always gets full AppContainer isolation even when stored on `G:\`).
    - On **Linux**, if `bubblewrap` (`bwrap`) is not installed, CAD falls back to Python-only isolation and shows a visible warning advising you to install `bubblewrap`.

---

## The 4 Trust Tiers

CAD grants only the minimum access each kind of input needs:

| Input / Tier | Filesystem Access | Cache Scope | Typical Use |
| :--- | :--- | :--- | :--- |
| **Standalone `.py` / `push_code`** | **None** (script text sent over IPC; cannot import sibling `.py` files) | Ephemeral per-session cache | Opening a single downloaded script |
| **Static 3D Asset (`.stl`, `.fbx`, `.glb`, `.step`, …)** | Single file read-only | Ephemeral per-session cache | Viewing or converting a 3D mesh/B-rep |
| **Packaged `.cadpkg`** | Read-only isolated extracted directory | Prepacked RO `.cad/cache/` + ephemeral session cache | Sharing multi-file parametric models |
| **Trusted Project Folder** | Scoped strictly to that project folder only | `<project>/.cad/cache/` | Actively developing your own multi-module project |

### Managing Trusted Project Folders

Trusted folders are stored in a **host-owned registry** outside your projects (so a downloaded folder can never trust itself):

```bash
# Create a new empty project and automatically trust it
cad project init ./my_robot --name "My Robot"

# List, add, or remove trusted project folders
cad trust list
cad trust add ./existing_project --yes
cad trust remove ./existing_project
```

- **Safety guardrails:** Broad or sensitive directories (`C:\`, `/`, `~`, `Downloads`, `Desktop`, `Documents`, `.ssh`, etc.) are automatically refused.
- **Mark of the Web (Windows):** If a `.py` file downloaded from the internet (`Zone.Identifier`) is dropped into a Trusted Project Folder, CAD automatically downgrades it to the **Zero-FS Untrusted Sandbox** until you explicitly unblock it.
- **Live hot-reload:** Editing either the active scene `.py` file *or* any imported helper `.py` module inside a Trusted Project Folder automatically reloads the sandboxed worker.

---

## Resource Profiles & Configuration

Sandbox limits adapt automatically to the scene's trust profile:

| Profile | RAM Limit | CPU Limit | Wall-Clock Timeout |
| :--- | :--- | :--- | :--- |
| **`trusted`** *(Trusted Project Folder)* | 100% of system RAM | 100% of logical cores | Unlimited |
| **`untrusted`** *(Standalone `.py`, `.cadpkg`, static 3D)* | 25% of system RAM | 50% of logical cores | 30 minutes (`1800s`) |
| **`strict`** *(`--sandbox-strict`)* | 12.5% of system RAM | 25% of logical cores | 5 minutes (`300s`) |

### Strict Mode (`--sandbox-strict`)

Pass `--sandbox-strict` for extra containment:

- Keeps all temporary/env/cache files inside `.cad/tmp/` (auto-cleaned on exit and swept on next startup).
- Mounts even Trusted Project Folders **read-only**.
- Applies the stricter `12.5%` RAM / `25%` CPU / `5 min` timeout profile.

### Global Host Config (`sandbox.json`) & CLI Flags

You can configure persistent defaults in host-owned app-data (project-local configs are **never** allowed to weaken sandbox settings):

- **Windows:** `%LOCALAPPDATA%\ai-toolkit\cad\sandbox.json`
- **Linux / macOS:** `~/.config/ai-toolkit/cad/sandbox.json`

```json
{
  "strict": false,
  "require_signed_packages": false,
  "package_max_mb": 4096,
  "profiles": {
    "untrusted": {
      "timeout_s": 1800,
      "max_memory_percent": 25,
      "max_cpu_percent": 50
    }
  }
}
```

Available CLI flags on `cad`, `cad save`, and `cad check`:

| Flag | Description |
| :--- | :--- |
| `--sandbox-config <file>` | Load a specific host-owned JSON/TOML sandbox config file |
| `--sandbox-strict` | Enable strict read-only & `.cad/tmp` isolation profile |
| `--sandbox-require-signed` | Refuse to open any `.cadpkg` without a verified trusted signature |
| `--sandbox-timeout <sec>` | Wall-clock timeout in seconds (`0` = unlimited) |
| `--sandbox-max-memory <MiB>` | Hard RAM cap in MiB (`0` = unlimited) |
| `--sandbox-max-cpu-percent <pct>` | Worker CPU percentage cap (`100` or `0` = unlimited) |
| `--sandbox-max-cpu-count <n>` | Exact logical CPU/thread cap (takes priority over percent) |
| `--sandbox-max-cpu-time <sec>` | Hard CPU time cap in seconds (`0` = unlimited) |
| `--sandbox-max-package-size <MiB>` | Max uncompressed `.cadpkg` size in MiB (`0` = unlimited; default `4096`) |
| `--unsafe-no-sandbox` | Disable sandboxing completely (triggers prominent red warnings & `[UNSAFE MODE]` title bar) |
