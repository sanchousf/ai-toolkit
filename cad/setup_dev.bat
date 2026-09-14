@echo off
setlocal EnableExtensions

set "PROJECT_DIR=%~dp0"
set "VENV_DIR=%PROJECT_DIR%.venv"
set "DEV_REQUIREMENTS_FILE=%PROJECT_DIR%requirements-dev.txt"

cd /d "%PROJECT_DIR%"
echo.
echo [1/5] Checking Python installation...

where py >nul 2>&1
if not errorlevel 1 (
    set "PYTHON=py -3"
    goto :python_ready
)

where python >nul 2>&1
if not errorlevel 1 (
    set "PYTHON=python"
    goto :python_ready
)

echo Python was not found. Installing Python 3.12 with winget...
where winget >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python and winget are unavailable.
    echo Install Python 3.12 or later from https://www.python.org/downloads/ and run this script again.
    goto :failed
)

winget install --id Python.Python.3.12 --exact --accept-package-agreements --accept-source-agreements
if errorlevel 1 (
    echo ERROR: Python installation failed.
    goto :failed
)

where py >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python was installed, but the Python launcher is not available yet.
    echo Close this window, open a new Command Prompt, and run setup_dev.bat again.
    goto :failed
)
set "PYTHON=py -3"

:python_ready
%PYTHON% --version
if errorlevel 1 (
    echo ERROR: Python could not be started.
    goto :failed
)

if not exist "%DEV_REQUIREMENTS_FILE%" (
    echo ERROR: requirements-dev.txt was not found in "%PROJECT_DIR%".
    goto :failed
)

echo.
echo [2/5] Creating virtual environment...
if exist "%VENV_DIR%\Scripts\python.exe" (
    "%VENV_DIR%\Scripts\python.exe" --version >nul 2>&1
    if errorlevel 1 (
        echo Existing virtual environment is broken. Recreating it...
        rmdir /s /q "%VENV_DIR%"
    )
)

if not exist "%VENV_DIR%\Scripts\python.exe" (
    %PYTHON% -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo ERROR: Virtual environment creation failed.
        goto :failed
    )
) else (
    echo Existing virtual environment found.
)

set "VENV_PYTHON=%VENV_DIR%\Scripts\python.exe"

echo.
echo [3/5] Upgrading pip...
"%VENV_PYTHON%" -m pip install --upgrade pip
if errorlevel 1 (
    echo ERROR: pip upgrade failed.
    goto :failed
)

echo.
echo [4/5] Installing development and test dependencies from requirements-dev.txt...
"%VENV_PYTHON%" -m pip install --progress-bar on -r "%DEV_REQUIREMENTS_FILE%"
if errorlevel 1 (
    echo ERROR: Library installation failed.
    goto :failed
)

echo.
echo [5/5] Verifying development and test tooling...
"%VENV_PYTHON%" -c "import dearpygui.dearpygui, numpy, manifold3d, shapely, pytest, pytest_cov; print('All runtime, test, and coverage libraries are ready.')"
if errorlevel 1 (
    echo ERROR: Tooling verification failed.
    goto :failed
)

echo.
echo ========================================
echo Developer setup complete!
echo.
echo Run the CAD application:
echo   .\run.bat
echo.
echo Run the test suite:
echo   .\run_tests.bat
echo ========================================
exit /b 0

:failed
echo.
echo Setup did not complete. Review the error above and run setup_dev.bat again.
exit /b 1

