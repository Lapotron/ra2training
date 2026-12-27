@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PY%" goto setup
if not exist "runtime\ice-actor.txt" goto setup
if exist "runs\local-ice\league\state.json" goto resume
if exist "runs\local-ice" (
    echo runs\local-ice already exists without a saved league. Inspect it before starting a new run.
    exit /b 1
)
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "windows\ice-model.ps1"
if errorlevel 1 exit /b 1
set "MODEL=runs\hf-v0036\ice-8m.pt"
"%PY%" -B ice_start.py --device cuda --check --init "%MODEL%"
if errorlevel 1 exit /b 1
set "MODE=--init %MODEL%"
goto launch

:resume
if exist "runs\local-ice\league\STOP" (
    echo Paused. Remove runs\local-ice\league\STOP when you want to resume.
    exit /b 1
)
echo Resuming the saved local Ice league.
set "MODE=--resume"

:launch
echo See the monitor window for its local URL.
start "Ice training monitor" "%PY%" -B monitor.py --open --port 8766
"%PY%" -B ice_start.py --device cuda %MODE% --workers 14 --rounds 128 --minutes 480 %*
exit /b %errorlevel%

:setup
echo Run setup.ps1 with -Ice before starting the monitor and trainer.
exit /b 1
