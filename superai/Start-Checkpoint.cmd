@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PY%" goto setup
if not exist "runtime\ice-actor.txt" goto setup
set "ICE_INTEL_TUNE=1"
"%PY%" -B -u published_selfplay.py %*
exit /b %errorlevel%

:setup
echo Run setup.ps1 with -Ice in this folder before starting self-play.
exit /b 1
