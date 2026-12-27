@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" goto setup
if not exist "runtime\archives.json" goto setup
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0windows\optimize-verification.ps1" %*
exit /b %errorlevel%

:setup
echo Run setup.ps1 with -Ice and complete a self-play round before timing verification.
exit /b 1
