# Installation

## Prerequisites (Python 3.9+)

> **Using MCP via `uvx`?** You do **not** need to install Python manually — [`uv`](mcp.md#prerequisites-uv-uvx) automatically downloads and manages Python for you.

For `pip` or local CLI installations, install **Python 3.9+** (3.11–3.13 recommended) from [python.org/downloads](https://www.python.org/downloads/) or via your package manager:

- **Windows (winget):**
  ```powershell
  winget install --id=Python.Python.3.12 -e
  ```
- **macOS (Homebrew):**
  ```bash
  brew install python
  ```
- **Ubuntu / Debian:**
  ```bash
  sudo apt update && sudo apt install -y python3 python3-pip python3-venv bubblewrap
  ```

### Linux OS Sandboxing (`bubblewrap`)

Windows and macOS ship kernel sandboxing built-in (AppContainer / Seatbelt). On Linux, install `bubblewrap` (`bwrap`) for full OS-level scene isolation (many desktop distros include it already):

- **Ubuntu / Debian:**
  ```bash
  sudo apt install -y bubblewrap
  ```
- **Fedora / RHEL:**
  ```bash
  sudo dnf install -y bubblewrap
  ```
- **Arch Linux:**
  ```bash
  sudo pacman -S bubblewrap
  ```

See [OS Sandboxing & Resource Limits](../cad/security/sandboxing.md) for details.

## PyPI & `ai-toolkit` Manager CLI (Recommended)

```bash
# Install only the manager CLI
pip install sanchousf-ai-toolkit

# Install with specific toolkits
pip install "sanchousf-ai-toolkit[cad]"
pip install "sanchousf-ai-toolkit[cad-all]"   # includes optional B-rep (cadquery-ocp), remesh (pyvista) & blender (bpy)
pip install "sanchousf-ai-toolkit[video]"
pip install "sanchousf-ai-toolkit[all]"       # installs both CAD and Video toolkits
```

You can also install each toolkit directly from PyPI:

```bash
pip install sanchousf-ai-toolkit-cad
pip install "sanchousf-ai-toolkit-cad[brep]"  # optional OpenCascade B-rep kernel (STEP/IGES/BREP, exact fillets/booleans)
pip install sanchousf-ai-toolkit-video
```

### Managing Toolkits with `ai-toolkit`

```bash
ai-toolkit list                       # List available & installed subprojects
ai-toolkit install cad video          # Install subprojects (supports cad[all], all)
ai-toolkit update --self              # Update all installed subprojects & manager CLI
ai-toolkit install-skills             # Install bundled AI agent skills
ai-toolkit uninstall video -y         # Uninstall a subproject
```

## Local Source Setup (Contributors)

```bash
git clone https://github.com/sanchousf/ai-toolkit.git
cd ai-toolkit
```

- **Root CLI (`ai-toolkit`)**: `pip install -e ".[dev]" && pytest tests/ -v`
- **3D CAD Toolkit (`cad/`)**:
    - Linux / macOS / Termux: `cd cad && ./setup_dev.sh && ./run_tests.sh`
    - Windows: `cd cad && setup_dev.bat && run_tests.bat`
- **Video Toolkit (`video/`)**: `cd video && pip install -e ".[dev]" && pytest -v --cov=core`

## Building These Docs Locally

```bash
pip install -r requirements-docs.txt
mkdocs serve    # Live preview at http://127.0.0.1:8000
mkdocs build    # Static HTML output in site/
```
