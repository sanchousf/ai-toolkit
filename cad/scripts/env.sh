#!/usr/bin/env bash
# scripts/env.sh - Centralized environment resolution for CAD scripts

# Resolve project root directory (parent directory of scripts/)
CAD_ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Virtual environment configuration (allows override via CAD_VENV_NAME or CAD_VENV_DIR)
VENV_NAME="${CAD_VENV_NAME:-.venv}"
VENV_DIR="${CAD_VENV_DIR:-$CAD_ROOT_DIR/$VENV_NAME}"
REQUIREMENTS_FILE="$CAD_ROOT_DIR/requirements.txt"
DEV_REQUIREMENTS_FILE="$CAD_ROOT_DIR/requirements-dev.txt"

# Locate Python in the virtual environment (supports Unix bin/ and Windows/Git-Bash Scripts/)
if [ -f "$VENV_DIR/bin/python" ]; then
    VENV_PYTHON="$VENV_DIR/bin/python"
elif [ -f "$VENV_DIR/Scripts/python.exe" ]; then
    VENV_PYTHON="$VENV_DIR/Scripts/python.exe"
else
    VENV_PYTHON=""
fi

# Locate pytest in the virtual environment
if [ -f "$VENV_DIR/bin/pytest" ]; then
    VENV_PYTEST="$VENV_DIR/bin/pytest"
elif [ -f "$VENV_DIR/Scripts/pytest.exe" ]; then
    VENV_PYTEST="$VENV_DIR/Scripts/pytest.exe"
else
    VENV_PYTEST=""
fi

# Helper to locate system python
find_system_python() {
    if command -v python3 >/dev/null 2>&1; then
        echo "python3"
    elif command -v python >/dev/null 2>&1; then
        echo "python"
    else
        return 1
    fi
}

# Helper to require virtual environment or exit
require_venv() {
    if [ -z "$VENV_PYTHON" ] || [ ! -f "$VENV_PYTHON" ]; then
        echo "ERROR: Project virtual environment was not found ($VENV_DIR)." >&2
        echo "Run ./setup.sh first, then run this file again." >&2
        exit 1
    fi
}
