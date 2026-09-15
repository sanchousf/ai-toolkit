#!/usr/bin/env bash
set -e

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/env.sh"

PYTHON="${VENV_PYTHON:-$(find_system_python 2>/dev/null || true)}"
if [ -z "$PYTHON" ]; then
    echo "ERROR: Neither virtual environment nor system Python was found." >&2
    exit 1
fi

exec "$PYTHON" "$CAD_ROOT_DIR/core/bridge/bridge.py" "$@"
