@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "CAD_ROOT_DIR=%~dp0"

set "PASSTHRU_ARGS="

:parse_args
if "%~1"=="" goto after_args

set "ARG=%~1"

if /i "%ARG%"=="--retest-gl" (
    set "CAD_RETEST_GL=1"
    shift
    goto parse_args
)
if /i "%ARG%"=="--retest-opengl" (
    set "CAD_RETEST_GL=1"
    shift
    goto parse_args
)
if /i "%ARG%"=="-env" (
    if "%~2"=="" (
        echo ERROR: %~1 requires a virtual environment name or path.
        exit /b 1
    )
    set "CAD_VENV_NAME=%~2"
    shift
    shift
    goto parse_args
)
if /i "%ARG%"=="--env" (
    if "%~2"=="" (
        echo ERROR: %~1 requires a virtual environment name or path.
        exit /b 1
    )
    set "CAD_VENV_NAME=%~2"
    shift
    shift
    goto parse_args
)

set "PASSTHRU_ARGS=%PASSTHRU_ARGS% %1"
shift
goto parse_args

:after_args

call "%CAD_ROOT_DIR%scripts\env.bat"

if not exist "%VENV_PYTHON%" (
    echo ERROR: Project virtual environment was not found.
    echo Run setup.bat first, then run this file again.
    exit /b 1
)

"%VENV_PYTHON%" "%CAD_ROOT_DIR%view.py"%PASSTHRU_ARGS%
exit /b %errorlevel%
