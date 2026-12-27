@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -B map_league.py %*
if errorlevel 1 pause
