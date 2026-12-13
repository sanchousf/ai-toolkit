@echo off
setlocal EnableExtensions

call "%~dp0scripts\env.bat"

if exist "%VENV_PYTHON%" (
    "%VENV_PYTHON%" -m cad.check %*
) else (
    python -m cad.check %*
)
exit /b %errorlevel%

