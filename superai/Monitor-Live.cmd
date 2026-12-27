@echo off
setlocal
cd /d "%~dp0" || exit /b 1
".venv\Scripts\python.exe" -B -u monitor.py --port 8767 --live --open
if errorlevel 1 pause
