@echo off
setlocal
cd /d "%~dp0" || exit /b 1
".venv\Scripts\python.exe" -B -u fight_ice.py %*
if errorlevel 1 (
    pause
    exit /b 1
)
