@echo off
rem scripts\env.bat - Common environment variables for CAD batch scripts

if "%CAD_ROOT_DIR%"=="" (
    for %%I in ("%~dp0..") do set "CAD_ROOT_DIR=%%~fI\"
)

if "%CAD_VENV_NAME%"=="" set "CAD_VENV_NAME=.venv"
if not "%CAD_VENV_DIR%"=="" (
    set "VENV_DIR=%CAD_VENV_DIR%"
) else (
    echo "%CAD_VENV_NAME%" | findstr /r "^\"[A-Za-z]:" >nul 2>&1
    if not errorlevel 1 (
        set "VENV_DIR=%CAD_VENV_NAME%"
    ) else (
        set "VENV_DIR=%CAD_ROOT_DIR%%CAD_VENV_NAME%"
    )
)
set "VENV_PYTHON=%VENV_DIR%\Scripts\python.exe"
set "VENV_PYTEST=%VENV_DIR%\Scripts\pytest.exe"
set "REQUIREMENTS_FILE=%CAD_ROOT_DIR%requirements.txt"
set "DEV_REQUIREMENTS_FILE=%CAD_ROOT_DIR%requirements-dev.txt"
