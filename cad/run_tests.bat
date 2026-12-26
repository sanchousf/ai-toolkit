@echo off
setlocal EnableExtensions

set "RUN_LINT=1"
set "PYTEST_ARGS="
:parse_args
if "%~1"=="" goto done_args
if /I "%~1"=="--no-lint" (
    set "RUN_LINT=0"
) else if /I "%~1"=="-env" (
    if "%~2"=="" (
        echo ERROR: %~1 requires a virtual environment name or path.
        exit /b 1
    )
    set "CAD_VENV_NAME=%~2"
    shift
) else if /I "%~1"=="--env" (
    if "%~2"=="" (
        echo ERROR: %~1 requires a virtual environment name or path.
        exit /b 1
    )
    set "CAD_VENV_NAME=%~2"
    shift
) else (
    set "PYTEST_ARGS=%PYTEST_ARGS% %1"
)
shift
goto parse_args
:done_args

call "%~dp0scripts\env.bat"

cd /d "%CAD_ROOT_DIR%"

if "%RUN_LINT%"=="1" (
    if exist "%VENV_DIR%\Scripts\ruff.exe" (
        echo [Static Analysis] Running ruff...
        "%VENV_DIR%\Scripts\ruff.exe" check .
        if errorlevel 1 exit /b %errorlevel%
    ) else if exist "%VENV_PYTHON%" (
        "%VENV_PYTHON%" -m ruff --version >nul 2>&1
        if not errorlevel 1 (
            echo [Static Analysis] Running ruff...
            "%VENV_PYTHON%" -m ruff check .
            if errorlevel 1 exit /b %errorlevel%
        ) else (
            echo [WARNING] ruff not installed in venv. Run setup_dev.bat to enable static analysis.
        )
    )

    if exist "%VENV_DIR%\Scripts\mypy.exe" (
        echo [Static Analysis] Running mypy...
        "%VENV_DIR%\Scripts\mypy.exe" core scene save check viewer mcp_server
        if errorlevel 1 exit /b %errorlevel%
    ) else if exist "%VENV_PYTHON%" (
        "%VENV_PYTHON%" -m mypy --version >nul 2>&1
        if not errorlevel 1 (
            echo [Static Analysis] Running mypy...
            "%VENV_PYTHON%" -m mypy core scene save check viewer mcp_server
            if errorlevel 1 exit /b %errorlevel%
        ) else (
            echo [WARNING] mypy not installed in venv. Run setup_dev.bat to enable type checking.
        )
    )
)

if exist "%VENV_PYTEST%" (
    "%VENV_PYTEST%" %PYTEST_ARGS%
) else if exist "%VENV_PYTHON%" (
    "%VENV_PYTHON%" -c "import pytest" >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] pytest is not installed in the virtual environment.
        echo Please run setup_dev.bat to install testing and development dependencies.
        exit /b 1
    )
    "%VENV_PYTHON%" -m pytest %PYTEST_ARGS%
) else (
    echo [WARNING] Project virtual environment not found at %VENV_DIR%. Trying system pytest...
    pytest %PYTEST_ARGS%
)

exit /b %errorlevel%
