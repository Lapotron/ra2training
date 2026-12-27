@echo off
setlocal
cd /d "%~dp0" || exit /b 1
".venv\Scripts\python.exe" -B -u evaluate_tactics.py --watch
if errorlevel 1 pause
