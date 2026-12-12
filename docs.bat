@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "ROOT_DIR=%~dp0"
set "VENV_DIR=%ROOT_DIR%.venv-docs"
set "VENV_PYTHON=%VENV_DIR%\Scripts\python.exe"
set "VENV_MKDOCS=%VENV_DIR%\Scripts\mkdocs.exe"
set "REQ_FILE=%ROOT_DIR%requirements-docs.txt"

set "MODE=serve"
set "OPEN_BROWSER=1"
set "REINSTALL=0"
set "PORT=8000"
set "PASSTHRU_ARGS="

:parse_args
if "%~1"=="" goto after_args

set "ARG=%~1"
if /i "%ARG%"=="--build" (
    set "MODE=build"
    shift
    goto parse_args
)
if /i "%ARG%"=="build" (
    set "MODE=build"
    shift
    goto parse_args
)
if /i "%ARG%"=="--serve" (
    set "MODE=serve"
    shift
    goto parse_args
)
if /i "%ARG%"=="serve" (
    set "MODE=serve"
    shift
    goto parse_args
)
if /i "%ARG%"=="--no-open" (
    set "OPEN_BROWSER=0"
    shift
    goto parse_args
)
if /i "%ARG%"=="--reinstall" (
    set "REINSTALL=1"
    shift
    goto parse_args
)
if /i "%ARG%"=="--port" (
    set "PORT=%~2"
    shift
    shift
    goto parse_args
)
if /i "%ARG%"=="-p" (
    set "PORT=%~2"
    shift
    shift
    goto parse_args
)
if /i "%ARG%"=="-h" goto show_help
if /i "%ARG%"=="--help" goto show_help

set "PASSTHRU_ARGS=%PASSTHRU_ARGS% %1"
shift
goto parse_args

:show_help
echo Usage: docs.bat [OPTIONS]
echo.
echo Build and preview AI Toolkit documentation locally with MkDocs Material.
echo.
echo Options:
echo   --serve, serve      Start live-reload dev server and open browser (default)
echo   --build, build      Build static HTML into site\ and open site\index.html
echo   --no-open           Do not automatically open the browser
echo   -p, --port PORT     Port for dev server (default: 8000)
echo   --reinstall         Reinstall requirements-docs.txt in .venv-docs
echo   -h, --help          Show this help message
exit /b 0

:after_args
if not exist "%VENV_PYTHON%" (
    echo [docs] Creating virtual environment in .venv-docs...
    where py >nul 2>&1
    if !errorlevel! equ 0 (
        py -3 -m venv "%VENV_DIR%"
    ) else (
        python -m venv "%VENV_DIR%"
    )
    if !errorlevel! neq 0 (
        echo ERROR: Failed to create virtual environment. Ensure Python 3 is installed.
        exit /b 1
    )
    set "REINSTALL=1"
)

if not exist "%VENV_MKDOCS%" set "REINSTALL=1"

if "%REINSTALL%"=="1" (
    echo [docs] Installing documentation dependencies...
    "%VENV_PYTHON%" -m pip install --upgrade pip >nul
    "%VENV_PYTHON%" -m pip install -r "%REQ_FILE%"
    if !errorlevel! neq 0 (
        echo ERROR: Failed to install documentation dependencies.
        exit /b 1
    )
)

pushd "%ROOT_DIR%"
if /i "%MODE%"=="build" (
    echo [docs] Building static documentation...
    "%VENV_MKDOCS%" build --clean%PASSTHRU_ARGS%
    set "EXIT_CODE=!errorlevel!"
    if !EXIT_CODE! equ 0 if "%OPEN_BROWSER%"=="1" (
        echo [docs] Opening site\index.html...
        start "" "%ROOT_DIR%site\index.html"
    )
    popd
    exit /b !EXIT_CODE!
) else (
    set "SERVE_FLAGS=--dev-addr 127.0.0.1:%PORT%"
    if "%OPEN_BROWSER%"=="1" set "SERVE_FLAGS=!SERVE_FLAGS! --open"
    echo [docs] Serving live documentation at http://127.0.0.1:%PORT%/ ^(Ctrl+C to stop^)
    "%VENV_MKDOCS%" serve !SERVE_FLAGS!%PASSTHRU_ARGS%
    set "EXIT_CODE=!errorlevel!"
    popd
    exit /b !EXIT_CODE!
)
