#!/usr/bin/env bash
set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$ROOT_DIR/.venv-docs"
VENV_PYTHON="$VENV_DIR/bin/python"
VENV_MKDOCS="$VENV_DIR/bin/mkdocs"
REQ_FILE="$ROOT_DIR/requirements-docs.txt"

MODE="serve"
OPEN_BROWSER=1
REINSTALL=0
PORT="8000"
PASSTHRU_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build|build)
            MODE="build"
            shift
            ;;
        --serve|serve)
            MODE="serve"
            shift
            ;;
        --no-open)
            OPEN_BROWSER=0
            shift
            ;;
        --reinstall)
            REINSTALL=1
            shift
            ;;
        -p|--port)
            PORT="$2"
            shift 2
            ;;
        -h|--help)
            cat <<EOF
Usage: ./docs.sh [OPTIONS]

Build and preview AI Toolkit documentation locally with MkDocs Material.

Options:
  --serve, serve      Start live-reload dev server and open browser (default)
  --build, build      Build static HTML into site/ and open site/index.html
  --no-open           Do not automatically open the browser
  -p, --port PORT     Port for dev server (default: 8000)
  --reinstall         Reinstall requirements-docs.txt in .venv-docs
  -h, --help          Show this help message
EOF
            exit 0
            ;;
        *)
            PASSTHRU_ARGS+=("$1")
            shift
            ;;
    esac
done

if [[ ! -x "$VENV_PYTHON" ]]; then
    echo "[docs] Creating virtual environment in .venv-docs..."
    python3 -m venv "$VENV_DIR"
    REINSTALL=1
fi

if [[ ! -x "$VENV_MKDOCS" ]]; then
    REINSTALL=1
fi

if [[ "$REINSTALL" -eq 1 ]]; then
    echo "[docs] Installing documentation dependencies..."
    "$VENV_PYTHON" -m pip install --upgrade pip >/dev/null
    "$VENV_PYTHON" -m pip install -r "$REQ_FILE"
fi

cd "$ROOT_DIR"

if [[ "$MODE" == "build" ]]; then
    echo "[docs] Building static documentation..."
    "$VENV_MKDOCS" build --clean "${PASSTHRU_ARGS[@]}"
    if [[ "$OPEN_BROWSER" -eq 1 ]]; then
        INDEX_HTML="$ROOT_DIR/site/index.html"
        echo "[docs] Opening $INDEX_HTML..."
        if command -v xdg-open >/dev/null 2>&1; then
            xdg-open "$INDEX_HTML" >/dev/null 2>&1 &
        elif command -v open >/dev/null 2>&1; then
            open "$INDEX_HTML"
        fi
    fi
else
    SERVE_ARGS=(--dev-addr "127.0.0.1:$PORT")
    if [[ "$OPEN_BROWSER" -eq 1 ]]; then
        SERVE_ARGS+=(--open)
    fi
    echo "[docs] Serving live documentation at http://127.0.0.1:$PORT/ (Ctrl+C to stop)"
    exec "$VENV_MKDOCS" serve "${SERVE_ARGS[@]}" "${PASSTHRU_ARGS[@]}"
fi
