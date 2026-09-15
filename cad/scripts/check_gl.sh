#!/usr/bin/env bash
# scripts/check_gl.sh - Tests OpenGL driver compatibility and manages probe caching.
# Usage:
#   scripts/check_gl.sh [--retest|--force] [--status] [--quiet] [--help]
#
# Exit codes:
#   0 - Default OpenGL works cleanly (no fallback needed).
#   1 - Default OpenGL fails/crashes (softpipe fallback is needed).

set -e

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAD_ROOT_DIR="$(cd "$SCRIPTS_DIR/.." && pwd)"

# Configuration & Cache location
VENV_NAME="${CAD_VENV_NAME:-.venv}"
VENV_DIR="${CAD_VENV_DIR:-$CAD_ROOT_DIR/$VENV_NAME}"

if [ -d "$VENV_DIR" ]; then
    CACHE_FILE="${VENV_DIR}/.gallium_probe"
else
    CACHE_FILE="${CAD_ROOT_DIR}/.gallium_probe"
fi

RETEST=0
PRINT_STATUS=0
QUIET=0

for arg in "$@"; do
    case "$arg" in
        --retest|--force|-f|-r)
            RETEST=1
            ;;
        --status|-s)
            PRINT_STATUS=1
            ;;
        --quiet|-q)
            QUIET=1
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --retest, -f    Ignore cache, retest OpenGL drivers, and update cache"
            echo "  --status, -s    Print current detected driver requirement (ok or softpipe)"
            echo "  --quiet, -q     Suppress informative output"
            echo "  --help, -h      Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 2
            ;;
    esac
done

# If cache exists and not retesting, return cached result
if [ "$RETEST" -eq 0 ] && [ -f "$CACHE_FILE" ]; then
    CACHED_VAL="$(cat "$CACHE_FILE" 2>/dev/null || echo "")"
    if [ "$CACHED_VAL" = "ok" ]; then
        [ "$PRINT_STATUS" -eq 1 ] && echo "ok"
        exit 0
    elif [ "$CACHED_VAL" = "softpipe" ]; then
        [ "$PRINT_STATUS" -eq 1 ] && echo "softpipe"
        exit 1
    fi
fi

# Locate Python binary to execute the probe
if [ -f "$VENV_DIR/bin/python" ]; then
    PY_BIN="$VENV_DIR/bin/python"
elif [ -f "$VENV_DIR/Scripts/python.exe" ]; then
    PY_BIN="$VENV_DIR/Scripts/python.exe"
elif command -v python3 >/dev/null 2>&1; then
    PY_BIN="python3"
elif command -v python >/dev/null 2>&1; then
    PY_BIN="python"
else
    # No python available yet; fail safe
    exit 0
fi

PROBE_SCRIPT="$SCRIPTS_DIR/probe_gl.py"
if [ ! -f "$PROBE_SCRIPT" ]; then
    exit 0
fi

[ "$QUIET" -eq 0 ] && [ "$RETEST" -eq 1 ] && echo "[probe] Testing default OpenGL driver..."

# Test 1: Check default driver without overrides
if (unset GALLIUM_DRIVER; "$PY_BIN" "$PROBE_SCRIPT") >/dev/null 2>&1; then
    echo "ok" > "$CACHE_FILE" 2>/dev/null || true
    [ "$QUIET" -eq 0 ] && [ "$RETEST" -eq 1 ] && echo "[probe] Default OpenGL driver passed. No fallback needed."
    [ "$PRINT_STATUS" -eq 1 ] && echo "ok"
    exit 0
fi

# Test 2: Default driver failed. Test if softpipe works
[ "$QUIET" -eq 0 ] && [ "$RETEST" -eq 1 ] && echo "[probe] Default driver failed. Testing softpipe fallback..."
if (GALLIUM_DRIVER=softpipe "$PY_BIN" "$PROBE_SCRIPT") >/dev/null 2>&1; then
    echo "softpipe" > "$CACHE_FILE" 2>/dev/null || true
    [ "$QUIET" -eq 0 ] && [ "$RETEST" -eq 1 ] && echo "[probe] Verified softpipe works. Saved to cache ($CACHE_FILE)."
    [ "$PRINT_STATUS" -eq 1 ] && echo "softpipe"
    exit 1
fi

# Fallback: neither passed (e.g. glfw/display not available), do not force softpipe
echo "ok" > "$CACHE_FILE" 2>/dev/null || true
[ "$PRINT_STATUS" -eq 1 ] && echo "ok"
exit 0
