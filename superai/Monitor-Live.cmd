@echo off
setlocal
cd /d "%~dp0" || exit /b 1
echo Direct training view at http://127.0.0.1:8767/live
".venv\Scripts\python.exe" -B -u monitor.py --port 8767 --live --open
if errorlevel 1 pause
