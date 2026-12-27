@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" goto setup
if not exist "runtime\archives.json" goto setup
".venv\Scripts\python.exe" -B -u contribute.py %*
exit /b %errorlevel%

:setup
echo Complete setup.ps1 -Ice on this PC first.
exit /b 1
