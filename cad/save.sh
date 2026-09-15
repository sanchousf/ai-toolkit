#!/usr/bin/env bash
set -e

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/env.sh"
require_venv

cd "$CAD_ROOT_DIR"
exec "$VENV_PYTHON" save.py "$@"
