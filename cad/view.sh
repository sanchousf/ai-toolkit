#!/usr/bin/env bash
set -e

CAD_ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Filter --retest-gl / --retest-opengl and -env / --env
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

source "$CAD_ROOT_DIR/scripts/env.sh"
require_venv

exec "$VENV_PYTHON" "$CAD_ROOT_DIR/view.py" "${PASSTHRU_ARGS[@]}"
