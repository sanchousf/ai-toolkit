@echo off
setlocal EnableExtensions

set "MODE=%~1"
shift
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
shift
goto parse_args
:done_args

call "%~dp0env.bat"

cd /d "%CAD_ROOT_DIR%"
if "%MODE%"=="developer" (
    set "SETUP_REQ_FILE=%DEV_REQUIREMENTS_FILE%"
    set "REQ_LABEL=development and test dependencies from requirements-dev.txt"
    set "VERIFY_LABEL=development and test tooling"
    set "VERIFY_CMD=import dearpygui.dearpygui, numpy, manifold3d, shapely, pytest, pytest_cov, OCP, mypy; print('All runtime, B-rep, static analysis, and test libraries are ready.')"
) else (
    set "SETUP_REQ_FILE=%REQUIREMENTS_FILE%"
    set "REQ_LABEL=application runtime libraries from requirements.txt"
    set "VERIFY_LABEL=application libraries"
    set "VERIFY_CMD=import dearpygui.dearpygui, numpy, manifold3d, shapely; print('Application libraries are ready.')"
)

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
    echo Close this window, open a new Command Prompt, and run this script again.
    goto :failed
)
set "PYTHON=py -3"

:python_ready
%PYTHON% --version
if errorlevel 1 (
    echo ERROR: Python could not be started.
    goto :failed
)

if not exist "%SETUP_REQ_FILE%" (
    echo ERROR: %SETUP_REQ_FILE% was not found in "%CAD_ROOT_DIR%".
    goto :failed
)

echo.
echo [2/5] Creating virtual environment...
if exist "%VENV_PYTHON%" (
    "%VENV_PYTHON%" --version >nul 2>&1
    if errorlevel 1 (
        echo Existing virtual environment is broken. Recreating it...
        rmdir /s /q "%VENV_DIR%"
    )
)

if not exist "%VENV_PYTHON%" (
    %PYTHON% -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo ERROR: Virtual environment creation failed.
        goto :failed
    )
) else (
    echo Existing virtual environment found.
)

echo.
echo [3/5] Upgrading pip...
"%VENV_PYTHON%" -m pip install --upgrade pip
if errorlevel 1 (
    echo ERROR: pip upgrade failed.
    goto :failed
)

echo.
echo [4/5] Installing %REQ_LABEL%...
"%VENV_PYTHON%" -m pip install --progress-bar on -r "%SETUP_REQ_FILE%"
if errorlevel 1 (
    echo ERROR: Library installation failed.
    goto :failed
)

echo.
echo [5/5] Verifying %VERIFY_LABEL%...
"%VENV_PYTHON%" -c "%VERIFY_CMD%"
if errorlevel 1 (
    echo ERROR: Verification failed.
    goto :failed
)
if "%MODE%"=="developer" (
    "%VENV_DIR%\Scripts\ruff.exe" --version
    if errorlevel 1 (
        echo ERROR: ruff verification failed.
        goto :failed
    )
)

echo.
if "%MODE%"=="developer" (
    echo ========================================
    echo Developer setup complete!
    echo.
    echo Run the CAD application:
    echo   .\run.bat
    echo.
    echo Run the test suite:
    echo   .\run_tests.bat
    echo ========================================
) else (
    echo Setup complete.
    echo Run the application with:
    echo   .\run.bat
    echo.
    echo Note: To install testing and development tools, run setup_dev.bat
)
exit /b 0

:failed
echo.
if "%MODE%"=="developer" (
    echo Setup did not complete. Review the error above and run setup_dev.bat again.
) else (
    echo Setup did not complete. Review the error above and run setup.bat again.
)
exit /b 1
