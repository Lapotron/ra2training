@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "ICE_INTEL_TUNE=1"
call Start-SelfPlay.cmd %*
exit /b %errorlevel%
