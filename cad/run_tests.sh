#!/usr/bin/env bash
set -e

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/env.sh"
cd "$CAD_ROOT_DIR"

if [ -n "$VENV_PYTEST" ] && [ -f "$VENV_PYTEST" ]; then
    exec "$VENV_PYTEST" "$@"
elif [ -n "$VENV_PYTHON" ] && [ -f "$VENV_PYTHON" ]; then
    if ! "$VENV_PYTHON" -c "import pytest" >/dev/null 2>&1; then
        echo "[ERROR] pytest is not installed in the virtual environment." >&2
        echo "Please run ./setup_dev.sh to install testing and development dependencies." >&2
        exit 1
    fi
    exec "$VENV_PYTHON" -m pytest "$@"
else
    echo "[WARNING] Project virtual environment not found at $VENV_DIR. Trying system pytest..."
    if command -v pytest >/dev/null 2>&1; then
        exec pytest "$@"
    elif command -v python3 >/dev/null 2>&1 && python3 -c "import pytest" >/dev/null 2>&1; then
        exec python3 -m pytest "$@"
    elif command -v python >/dev/null 2>&1 && python -c "import pytest" >/dev/null 2>&1; then
        exec python -m pytest "$@"
    else
        echo "[ERROR] pytest is not installed on the system." >&2
        echo "Please run ./setup_dev.sh to set up the environment and install pytest." >&2
        exit 1
    fi
fi
