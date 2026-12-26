#!/usr/bin/env bash
set -e

PASSTHRU_ARGS=()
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
        *)
            PASSTHRU_ARGS+=("$1")
            ;;
    esac
    shift
done

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/env.sh"

PYTHON="${VENV_PYTHON:-$(find_system_python 2>/dev/null || true)}"
if [ -z "$PYTHON" ]; then
    echo "ERROR: Neither virtual environment nor system Python was found." >&2
    exit 1
fi

exec "$PYTHON" "$CAD_ROOT_DIR/core/bridge/bridge.py" "${PASSTHRU_ARGS[@]}"
