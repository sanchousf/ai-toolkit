#!/usr/bin/env bash
# scripts/env.sh - Centralized environment resolution for CAD scripts

# Resolve project root directory (parent directory of scripts/)
CAD_ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Virtual environment configuration (allows override via CAD_VENV_NAME, CAD_VENV_DIR, or -env/--env)
VENV_NAME="${CAD_VENV_NAME:-.venv}"
if [ -n "${CAD_VENV_DIR:-}" ]; then
    VENV_DIR="$CAD_VENV_DIR"
elif [[ "$VENV_NAME" == /* ]]; then
    VENV_DIR="$VENV_NAME"
elif [[ "$VENV_NAME" == "~/"* ]]; then
    VENV_DIR="$HOME/${VENV_NAME#~/}"
else
    VENV_DIR="$CAD_ROOT_DIR/$VENV_NAME"
fi
REQUIREMENTS_FILE="$CAD_ROOT_DIR/requirements.txt"
DEV_REQUIREMENTS_FILE="$CAD_ROOT_DIR/requirements-dev.txt"

# Direct script execution: delegate to check_gl.sh
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    exec "$CAD_ROOT_DIR/scripts/check_gl.sh" "$@"
fi

# Retest flag can be triggered by CAD_RETEST_GL=1, RETEST_GL=1, or check_gl.sh
CHECK_GL_ARGS="--quiet"
if [ "${CAD_RETEST_GL:-0}" = "1" ] || [ "${RETEST_GL:-0}" = "1" ]; then
    CHECK_GL_ARGS="--retest"
fi

# Probe OpenGL compatibility if GALLIUM_DRIVER is unset or a retest was requested
if [ -z "$GALLIUM_DRIVER" ] || [ "${CAD_RETEST_GL:-0}" = "1" ] || [ "${RETEST_GL:-0}" = "1" ]; then
    if [ -x "$CAD_ROOT_DIR/scripts/check_gl.sh" ]; then
        if ! "$CAD_ROOT_DIR/scripts/check_gl.sh" $CHECK_GL_ARGS; then
            export GALLIUM_DRIVER="softpipe"
        else
            # Default driver passed test; ensure softpipe is not lingering if retested
            [ "${CAD_RETEST_GL:-0}" = "1" ] || [ "${RETEST_GL:-0}" = "1" ] && unset GALLIUM_DRIVER
        fi
    fi
fi

# Helper function to manually re-probe OpenGL drivers from any shell session
retest_gl() {
    if [ -x "$CAD_ROOT_DIR/scripts/check_gl.sh" ]; then
        if "$CAD_ROOT_DIR/scripts/check_gl.sh" --retest "$@"; then
            unset GALLIUM_DRIVER
            echo "[retest_gl] Default OpenGL driver passed. GALLIUM_DRIVER unset."
        else
            export GALLIUM_DRIVER="softpipe"
            echo "[retest_gl] Default driver failed. Set GALLIUM_DRIVER=softpipe."
        fi
    fi
}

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
