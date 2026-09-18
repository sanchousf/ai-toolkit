@echo off
setlocal EnableExtensions

set "SCRIPT_DIR=%~dp0"
call "%SCRIPT_DIR%view.bat" "%SCRIPT_DIR%scenes" %*
exit /b %errorlevel%
