@echo off
setlocal EnableExtensions

set "PASSTHRU_ARGS="
:parse_args
if "%~1"=="" goto done_args
if /I "%~1"=="-env" (
    if "%~2"=="" (
        echo ERROR: %~1 requires a virtual environment name or path.
        exit /b 1
    )
    set "CAD_VENV_NAME=%~2"
    shift
    shift
    goto parse_args
)
if /I "%~1"=="--env" (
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
:done_args

call "%~dp0scripts\env.bat"

if exist "%VENV_PYTHON%" (
    "%VENV_PYTHON%" -m cad.check%PASSTHRU_ARGS%
) else (
    python -m cad.check%PASSTHRU_ARGS%
)
exit /b %errorlevel%

