@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -B paired_session.py --rounds 128 --minutes 480 --workers 32
if errorlevel 1 pause
