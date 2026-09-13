@echo off
setlocal
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0core\bridge\bridge.py" %*
) else (
    python "%~dp0core\bridge\bridge.py" %*
)
