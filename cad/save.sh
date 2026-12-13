#!/usr/bin/env bash
set -e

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

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/env.sh"
require_venv

cd "$CAD_ROOT_DIR"
exec "$VENV_PYTHON" -m cad.save "${PASSTHRU_ARGS[@]}"
