#!/usr/bin/env bash
set -e

# scripts/setup_base.sh
# Usage: scripts/setup_base.sh <runtime|developer>

MODE="${1:-runtime}"
if [ $# -gt 0 ]; then
    shift
fi

while [ $# -gt 0 ]; do
    case "$1" in
        --retest-gl|--retest-opengl)
            export CAD_RETEST_GL=1
            ;;
        -env|--env)
            if [ $# -lt 2 ]; then
                echo "ERROR: $1 requires a virtual environment name or path." >&2
                exit 1
            fi
            export CAD_VENV_NAME="$2"
            shift
            ;;
        -env=*|--env=*)
            export CAD_VENV_NAME="${1#*=}"
            ;;
    esac
    shift
done

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPTS_DIR/env.sh"

cd "$CAD_ROOT_DIR"

failed() {
    echo ""
    if [ "$MODE" = "developer" ]; then
        echo "Setup did not complete. Review the error above and run ./setup_dev.sh again." >&2
    else
        echo "Setup did not complete. Review the error above and run ./setup.sh again." >&2
    fi
    exit 1
}

if [ "$MODE" = "developer" ]; then
    REQ_FILE="$DEV_REQUIREMENTS_FILE"
    REQ_LABEL="development and test dependencies from requirements-dev.txt"
    VERIFY_LABEL="development and test tooling"
    VERIFY_CODE="import dearpygui.dearpygui, numpy, manifold3d, shapely, pytest, pytest_cov, OCP, mypy; print('All runtime, B-rep, static analysis, and test libraries are ready.')"
else
    REQ_FILE="$REQUIREMENTS_FILE"
    REQ_LABEL="application runtime libraries from requirements.txt"
    VERIFY_LABEL="application libraries"
    VERIFY_CODE="import dearpygui.dearpygui, numpy, manifold3d, shapely; print('Application libraries are ready.')"
fi

echo ""
echo "[1/5] Checking Python installation..."

SYSTEM_PYTHON="$(find_system_python 2>/dev/null || true)"
if [ -z "$SYSTEM_PYTHON" ]; then
    echo "ERROR: Python is unavailable." >&2
    echo "Install Python 3.10 or later and run this script again." >&2
    failed
fi

if ! "$SYSTEM_PYTHON" --version; then
    echo "ERROR: Python could not be started." >&2
    failed
fi

if [ ! -f "$REQ_FILE" ]; then
    echo "ERROR: $(basename "$REQ_FILE") was not found in \"$CAD_ROOT_DIR\"." >&2
    failed
fi

echo ""
echo "[2/5] Creating virtual environment..."

if [ -n "$VENV_PYTHON" ] && [ -f "$VENV_PYTHON" ]; then
    if ! "$VENV_PYTHON" --version >/dev/null 2>&1 || ! "$VENV_PYTHON" -m pip --version >/dev/null 2>&1; then
        echo "Existing virtual environment is incomplete or broken. Recreating it..."
        rm -rf "$VENV_DIR"
        VENV_PYTHON=""
    fi
fi

# Auto-detect Python major.minor version for OS package installation if needed
PY_MAJOR_MINOR="$("$SYSTEM_PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || true)"

_run_as_root() {
    if [ "$(id -u 2>/dev/null || echo 1)" = "0" ]; then
        "$@"
    elif command -v sudo >/dev/null 2>&1; then
        sudo "$@"
    else
        return 1
    fi
}

if [ -z "$VENV_PYTHON" ] || [ ! -f "$VENV_PYTHON" ]; then
    if ! "$SYSTEM_PYTHON" -c "import ensurepip" >/dev/null 2>&1; then
        if command -v apt-get >/dev/null 2>&1; then
            VENV_PKG="python${PY_MAJOR_MINOR}-venv"
            echo "Python venv/ensurepip is missing. Installing $VENV_PKG via apt..."
            _run_as_root apt-get update && (_run_as_root apt-get install -y "$VENV_PKG" || _run_as_root apt-get install -y python3-venv) || true
        fi
    fi

    if ! "$SYSTEM_PYTHON" -m venv "$VENV_DIR"; then
        rm -rf "$VENV_DIR"
        if command -v apt-get >/dev/null 2>&1; then
            VENV_PKG="python${PY_MAJOR_MINOR}-venv"
            echo "Retrying after installing $VENV_PKG..."
            if _run_as_root apt-get update && (_run_as_root apt-get install -y "$VENV_PKG" || _run_as_root apt-get install -y python3-venv); then
                "$SYSTEM_PYTHON" -m venv "$VENV_DIR" || { rm -rf "$VENV_DIR"; echo "ERROR: Virtual environment creation failed." >&2; failed; }
            else
                echo "ERROR: Virtual environment creation failed." >&2
                failed
            fi
        else
            echo "ERROR: Virtual environment creation failed." >&2
            failed
        fi
    fi

    if [ -f "$VENV_DIR/bin/python" ]; then
        VENV_PYTHON="$VENV_DIR/bin/python"
    elif [ -f "$VENV_DIR/Scripts/python.exe" ]; then
        VENV_PYTHON="$VENV_DIR/Scripts/python.exe"
    else
        echo "ERROR: Python binary not found in created virtual environment." >&2
        failed
    fi
else
    echo "Existing virtual environment found."
fi

# On Linux, ensure bubblewrap (bwrap) is installed for full OS-level scene sandboxing
if [ "$(uname -s 2>/dev/null || true)" = "Linux" ] && ! command -v bwrap >/dev/null 2>&1; then
    echo "Installing bubblewrap (bwrap) for Linux OS scene sandboxing..."
    if command -v apt-get >/dev/null 2>&1; then
        _run_as_root apt-get install -y bubblewrap || echo "[WARNING] Could not install bubblewrap automatically. Install it with: sudo apt install -y bubblewrap"
    elif command -v dnf >/dev/null 2>&1; then
        _run_as_root dnf install -y bubblewrap || echo "[WARNING] Could not install bubblewrap automatically. Install it with: sudo dnf install -y bubblewrap"
    elif command -v pacman >/dev/null 2>&1; then
        _run_as_root pacman -S --noconfirm bubblewrap || echo "[WARNING] Could not install bubblewrap automatically. Install it with: sudo pacman -S bubblewrap"
    fi
fi

# On Linux, ensure libGLU (libglu1-mesa) is installed for OpenGL preview rendering
if [ "$(uname -s 2>/dev/null || true)" = "Linux" ]; then
    if ! (command -v ldconfig >/dev/null 2>&1 && ldconfig -p 2>/dev/null | grep -q "libGLU\.so\.1"); then
        echo "Installing OpenGL GLU library (libglu1-mesa) for Linux 3D viewport rendering..."
        if command -v apt-get >/dev/null 2>&1; then
            _run_as_root apt-get install -y libglu1-mesa || echo "[WARNING] Could not install libglu1-mesa automatically. Install it with: sudo apt install -y libglu1-mesa"
        elif command -v dnf >/dev/null 2>&1; then
            _run_as_root dnf install -y mesa-libGLU || echo "[WARNING] Could not install mesa-libGLU automatically. Install it with: sudo dnf install -y mesa-libGLU"
        elif command -v pacman >/dev/null 2>&1; then
            _run_as_root pacman -S --noconfirm glu || echo "[WARNING] Could not install glu automatically. Install it with: sudo pacman -S glu"
        fi
    fi
fi

# On Linux developer setup, ensure xvfb-run is installed for headless GUI/OpenGL tests
if [ "$MODE" = "developer" ] && [ "$(uname -s 2>/dev/null || true)" = "Linux" ] && ! command -v xvfb-run >/dev/null 2>&1; then
    echo "Installing xvfb for headless Linux GUI/OpenGL testing..."
    if command -v apt-get >/dev/null 2>&1; then
        _run_as_root apt-get install -y xvfb || echo "[WARNING] Could not install xvfb automatically. Install it with: sudo apt install -y xvfb"
    elif command -v dnf >/dev/null 2>&1; then
        _run_as_root dnf install -y xorg-x11-server-Xvfb || echo "[WARNING] Could not install xvfb automatically. Install it with: sudo dnf install -y xorg-x11-server-Xvfb"
    elif command -v pacman >/dev/null 2>&1; then
        _run_as_root pacman -S --noconfirm xorg-server-xvfb || echo "[WARNING] Could not install xvfb automatically. Install it with: sudo pacman -S xorg-server-xvfb"
    fi
fi

echo ""
echo "[3/5] Upgrading pip..."
if ! "$VENV_PYTHON" -m pip install --upgrade pip; then
    echo "ERROR: pip upgrade failed." >&2
    failed
fi

echo ""
echo "[4/5] Installing $REQ_LABEL..."
if ! "$VENV_PYTHON" -m pip install --progress-bar on -r "$REQ_FILE"; then
    echo "ERROR: Library installation failed." >&2
    failed
fi

echo ""
echo "[5/5] Verifying $VERIFY_LABEL..."
if ! "$VENV_PYTHON" -c "$VERIFY_CODE"; then
    echo "ERROR: Verification failed." >&2
    failed
fi
if [ "$MODE" = "developer" ]; then
    if [ -x "$VENV_DIR/bin/ruff" ]; then
        "$VENV_DIR/bin/ruff" --version
    elif [ -x "$VENV_DIR/Scripts/ruff.exe" ]; then
        "$VENV_DIR/Scripts/ruff.exe" --version
    elif ! "$VENV_PYTHON" -m ruff --version; then
        echo "ERROR: ruff verification failed." >&2
        failed
    fi
fi

echo ""
if [ "$MODE" = "developer" ]; then
    echo "========================================"
    echo "Developer setup complete!"
    echo ""
    echo "Run the CAD application:"
    echo "  ./run.sh"
    echo ""
    echo "Run the test suite:"
    echo "  ./run_tests.sh"
    echo "========================================"
else
    echo "Setup complete."
    echo "Run the application with:"
    echo "  ./run.sh"
    echo ""
    echo "Note: To install testing and development tools, run ./setup_dev.sh"
fi
exit 0
