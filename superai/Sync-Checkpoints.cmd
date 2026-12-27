@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "UV=%CD%\runtime\tools\uv-0.13.8\uv.exe"
if exist "%UV%" goto run
set "UV=%USERPROFILE%\.local\bin\uv.exe"
if exist "%UV%" goto run
set "UV=%UV_INSTALL_DIR%\uv.exe"
if defined UV_INSTALL_DIR if exist "%UV%" goto run
where.exe uv.exe >nul 2>nul
if errorlevel 1 (
    echo uv.exe not found. Use this launcher from a configured superai folder.
    exit /b 1
)
set "UV=uv.exe"
:run
set "PYTHONUNBUFFERED=1"
set "UV_HTTP_TIMEOUT=120"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
"%UV%" run --no-project --python 3.12 --script "%CD%\checkpoint_sync.py" %*
exit /b %errorlevel%
