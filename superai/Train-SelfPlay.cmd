@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -B selfplay8.py --resume %*
if errorlevel 1 pause
