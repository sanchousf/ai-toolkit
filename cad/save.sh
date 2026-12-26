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
require_venv

cd "$CAD_ROOT_DIR"
exec "$VENV_PYTHON" -m cad.save "${PASSTHRU_ARGS[@]}"
