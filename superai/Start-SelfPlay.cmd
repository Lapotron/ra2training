@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PY%" goto setup
if not exist "runtime\ice-actor.txt" goto setup
if exist "runs\ice-remote-v0036\STOP" (
    echo Paused. Remove runs\ice-remote-v0036\STOP when ready to resume.
    exit /b 1
)
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "windows\ice-model.ps1"
if errorlevel 1 exit /b 1
if not exist "runs\ice-remote-v0036\state.json" (
    "%PY%" -B ice_start.py --device cuda --check --init "runs\hf-v0036\ice-8m.pt"
    if errorlevel 1 exit /b 1
)
echo Ice Remote Self-play 8M from v0036. See the monitor window for its local URL.
start "Ice training monitor" "%PY%" -B monitor.py --open --port 8766
"%PY%" -B remote_selfplay.py %*
exit /b %errorlevel%

:setup
echo Run setup.ps1 with -Ice before starting the monitor and trainer.
exit /b 1
