@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if "%~1"=="" (
    call Fight-Ice.cmd --resume last-draw
) else (
    call Fight-Ice.cmd --resume %*
)
exit /b %errorlevel%
