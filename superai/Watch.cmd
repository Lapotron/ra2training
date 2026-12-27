@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" showcase.py
if errorlevel 1 pause
