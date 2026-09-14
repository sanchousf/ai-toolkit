@echo off
setlocal EnableExtensions

set "PROJECT_DIR=%~dp0"
set "PYTEST=%PROJECT_DIR%.venv\Scripts\pytest.exe"
set "PYTHON=%PROJECT_DIR%.venv\Scripts\python.exe"

cd /d "%PROJECT_DIR%"

if exist "%PYTEST%" (
    "%PYTEST%" %*
) else if exist "%PYTHON%" (
    "%PYTHON%" -c "import pytest" >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] pytest is not installed in the virtual environment.
        echo Please run setup_dev.bat to install testing and development dependencies.
        exit /b 1
    )
    "%PYTHON%" -m pytest %*
) else (
    echo [WARNING] Project virtual environment not found at .venv. Trying system pytest...
    pytest %*
)

exit /b %errorlevel%

