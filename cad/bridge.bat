@echo off
setlocal

call "%~dp0scripts\env.bat"

if exist "%VENV_PYTHON%" (
    "%VENV_PYTHON%" "%CAD_ROOT_DIR%core\bridge\bridge.py" %*
) else (
    python "%CAD_ROOT_DIR%core\bridge\bridge.py" %*
)
