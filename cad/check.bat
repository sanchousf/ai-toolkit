@echo off
setlocal EnableExtensions

call "%~dp0scripts\env.bat"

if exist "%VENV_PYTHON%" (
    "%VENV_PYTHON%" "%CAD_ROOT_DIR%check.py" %*
) else (
    python "%CAD_ROOT_DIR%check.py" %*
)
exit /b %errorlevel%

