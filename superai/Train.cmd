@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -B ice8.py --resume %*
if errorlevel 1 pause
