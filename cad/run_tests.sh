#!/usr/bin/env bash
set -e

RUN_LINT=1
PASSTHRU_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --retest-gl|--retest-opengl)
            export CAD_RETEST_GL=1
            ;;
        --no-lint)
            RUN_LINT=0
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
cd "$CAD_ROOT_DIR"

if [ "$RUN_LINT" = "1" ]; then
    if [ -n "$VENV_DIR" ] && [ -x "$VENV_DIR/bin/ruff" ]; then
        echo "[Static Analysis] Running ruff..."
        "$VENV_DIR/bin/ruff" check .
    elif [ -n "$VENV_PYTHON" ] && [ -f "$VENV_PYTHON" ] && "$VENV_PYTHON" -m ruff --version >/dev/null 2>&1; then
        echo "[Static Analysis] Running ruff..."
        "$VENV_PYTHON" -m ruff check .
    elif command -v ruff >/dev/null 2>&1; then
        echo "[Static Analysis] Running ruff..."
        ruff check .
    else
        echo "[WARNING] ruff not installed. Run ./setup_dev.sh to enable static analysis."
    fi

    if [ -n "$VENV_DIR" ] && [ -x "$VENV_DIR/bin/mypy" ]; then
        echo "[Static Analysis] Running mypy..."
        "$VENV_DIR/bin/mypy" core scene save check viewer mcp_server
    elif [ -n "$VENV_PYTHON" ] && [ -f "$VENV_PYTHON" ] && "$VENV_PYTHON" -m mypy --version >/dev/null 2>&1; then
        echo "[Static Analysis] Running mypy..."
        "$VENV_PYTHON" -m mypy core scene save check viewer mcp_server
    elif command -v mypy >/dev/null 2>&1; then
        echo "[Static Analysis] Running mypy..."
        mypy core scene save check viewer mcp_server
    else
        echo "[WARNING] mypy not installed. Run ./setup_dev.sh to enable type checking."
    fi
fi

XVFB_PREFIX=()
if [ "$(uname -s 2>/dev/null || true)" = "Linux" ] && [ -z "${DISPLAY:-}" ] && [ -z "${WAYLAND_DISPLAY:-}" ]; then
    if command -v xvfb-run >/dev/null 2>&1; then
        echo "[Display] No desktop display detected; running tests under xvfb-run..."
        XVFB_PREFIX=(xvfb-run -a -s "-screen 0 1024x768x24")
    else
        echo "[WARNING] No DISPLAY/WAYLAND_DISPLAY detected and xvfb-run is not installed. GUI/OpenGL tests may fail." >&2
    fi
fi

if [ -n "$VENV_PYTEST" ] && [ -f "$VENV_PYTEST" ]; then
    exec "${XVFB_PREFIX[@]}" "$VENV_PYTEST" "${PASSTHRU_ARGS[@]}"
elif [ -n "$VENV_PYTHON" ] && [ -f "$VENV_PYTHON" ]; then
    if ! "$VENV_PYTHON" -c "import pytest" >/dev/null 2>&1; then
        echo "[ERROR] pytest is not installed in the virtual environment." >&2
        echo "Please run ./setup_dev.sh to install testing and development dependencies." >&2
        exit 1
    fi
    exec "${XVFB_PREFIX[@]}" "$VENV_PYTHON" -m pytest "${PASSTHRU_ARGS[@]}"
else
    echo "[WARNING] Project virtual environment not found at $VENV_DIR. Trying system pytest..."
    if command -v pytest >/dev/null 2>&1; then
        exec "${XVFB_PREFIX[@]}" pytest "${PASSTHRU_ARGS[@]}"
    elif command -v python3 >/dev/null 2>&1 && python3 -c "import pytest" >/dev/null 2>&1; then
        exec "${XVFB_PREFIX[@]}" python3 -m pytest "${PASSTHRU_ARGS[@]}"
    elif command -v python >/dev/null 2>&1 && python -c "import pytest" >/dev/null 2>&1; then
        exec "${XVFB_PREFIX[@]}" python -m pytest "${PASSTHRU_ARGS[@]}"
    else
        echo "[ERROR] pytest is not installed on the system." >&2
        echo "Please run ./setup_dev.sh to set up the environment and install pytest." >&2
        exit 1
    fi
fi
