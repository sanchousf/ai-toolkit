#!/usr/bin/env bash
set -e

# scripts/setup_base.sh
# Usage: scripts/setup_base.sh <runtime|developer>

MODE="${1:-runtime}"

for arg in "$@"; do
    case "$arg" in
        --retest-gl|--retest-opengl)
            export CAD_RETEST_GL=1
            ;;
    esac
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
    if ! "$VENV_PYTHON" --version >/dev/null 2>&1; then
        echo "Existing virtual environment is broken. Recreating it..."
        rm -rf "$VENV_DIR"
        VENV_PYTHON=""
    fi
fi

if [ -z "$VENV_PYTHON" ] || [ ! -f "$VENV_PYTHON" ]; then
    if ! "$SYSTEM_PYTHON" -m venv "$VENV_DIR"; then
        echo "ERROR: Virtual environment creation failed." >&2
        failed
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
