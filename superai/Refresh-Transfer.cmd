@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -B remote_pack.py
if errorlevel 1 goto failed
echo Copy the Windows-Transfer folder only after this message.
if not defined ICE_UNATTENDED pause
exit /b 0
:failed
echo Transfer refresh failed. Do not copy a partial package.
if not defined ICE_UNATTENDED pause
exit /b 1
