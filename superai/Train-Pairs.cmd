@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -B paired_session.py --minutes 30 --rounds 1 %*
if errorlevel 1 pause
