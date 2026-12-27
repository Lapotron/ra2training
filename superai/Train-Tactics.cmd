@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" goto setup
if not exist "runtime\archives.json" goto setup
set "ICE_INTEL_TUNE=0"
".venv\Scripts\python.exe" -B -u published_selfplay.py --from v0047 --tactics %*
exit /b %errorlevel%

:setup
echo Run setup.ps1 with -Ice in this folder before starting self-play.
exit /b 1
