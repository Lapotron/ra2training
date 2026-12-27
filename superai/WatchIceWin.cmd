@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" showcase.py --ice-win
if errorlevel 1 pause
