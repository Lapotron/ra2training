$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
& "$PSScriptRoot\training-tools.ps1"
& "$PSScriptRoot\msvc.ps1"
& "$root\.venv\Scripts\python.exe" -B -u "$root\replay_speed.py" @args
exit $LASTEXITCODE
