@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -B battle8.py --resume %*
if errorlevel 1 pause
