@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u fast_train.py %*
if errorlevel 1 (
  pause
  exit /b 1
)
pause
