@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -B play_gems.py --watch
if errorlevel 1 pause
