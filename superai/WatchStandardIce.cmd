@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" ice_highlights.py 27 610371 --watch
if errorlevel 1 pause
