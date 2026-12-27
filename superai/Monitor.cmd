@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" monitor.py --open --port 8766
if errorlevel 1 pause
