@echo off
setlocal EnableExtensions

call "%~dp0scripts\env.bat"

if not exist "%VENV_PYTHON%" (
    echo ERROR: Project virtual environment was not found.
    echo Run setup.bat first, then run this file again.
    exit /b 1
)

cd /d "%CAD_ROOT_DIR%"
"%VENV_PYTHON%" -m cad.save %*
exit /b %errorlevel%
