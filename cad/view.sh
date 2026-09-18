#!/usr/bin/env bash
set -e

CAD_ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Filter --retest-gl / --retest-opengl for OpenGL driver re-probing
PASSTHRU_ARGS=()
for arg in "$@"; do
    case "$arg" in
        --retest-gl|--retest-opengl)
            export CAD_RETEST_GL=1
            ;;
        *)
            PASSTHRU_ARGS+=("$arg")
            ;;
    esac
done

source "$CAD_ROOT_DIR/scripts/env.sh"
require_venv

exec "$VENV_PYTHON" "$CAD_ROOT_DIR/view.py" "${PASSTHRU_ARGS[@]}"
