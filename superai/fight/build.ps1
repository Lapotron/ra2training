$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
& "$root\windows\msvc.ps1"
& "$root\windows\training-tools.ps1"
& "$root\.venv\Scripts\python.exe" -B "$PSScriptRoot\build.py"
if ($LASTEXITCODE) { throw "Challenge client build failed ($LASTEXITCODE)" }
