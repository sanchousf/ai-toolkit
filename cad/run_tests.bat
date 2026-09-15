@echo off
setlocal EnableExtensions

call "%~dp0scripts\env.bat"

cd /d "%CAD_ROOT_DIR%"

if exist "%VENV_PYTEST%" (
    "%VENV_PYTEST%" %*
) else if exist "%VENV_PYTHON%" (
    "%VENV_PYTHON%" -c "import pytest" >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] pytest is not installed in the virtual environment.
        echo Please run setup_dev.bat to install testing and development dependencies.
        exit /b 1
    )
    "%VENV_PYTHON%" -m pytest %*
) else (
    echo [WARNING] Project virtual environment not found at %VENV_DIR%. Trying system pytest...
    pytest %*
)

exit /b %errorlevel%
