@echo off
setlocal EnableExtensions

set "PROJECT_DIR=%~dp0"
set "PYTHON=%PROJECT_DIR%.venv\Scripts\python.exe"

cd /d "%PROJECT_DIR%"

if not exist "%PYTHON%" (
    echo ERROR: Project virtual environment was not found.
    echo Run setup.bat first, then run this file again.
    exit /b 1
)

"%PYTHON%" scripts\tools\check_intersections.py %*
exit /b %errorlevel%

