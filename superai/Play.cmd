@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" showcase.py --new
if errorlevel 1 pause
