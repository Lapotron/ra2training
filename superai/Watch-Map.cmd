@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -B map_trial.py --practice --watch %*
if errorlevel 1 pause
