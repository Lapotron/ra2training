@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -B paired_session.py --recover --rounds 128 --workers 16
if errorlevel 1 pause
