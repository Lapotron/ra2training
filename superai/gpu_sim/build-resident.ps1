# Separate from the simulator build. Never overwrite a sealed training DLL.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vs = & "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    & "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
}
Push-Location $root
try {
    $dir = & $python -B -m gpu_sim.resident_build
    if ($LASTEXITCODE) { throw 'Learner build ID failed' }
    if (Test-Path -LiteralPath (Join-Path $dir 'build.json')) {
        & $python -B -m gpu_sim.resident_build --verify
        if ($LASTEXITCODE) { throw 'Sealed resident build is invalid' }
        return
    }
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    Push-Location $dir
    try {
        & "$env:CUDA_PATH\bin\nvcc.exe" -std=c++17 -arch=native -O3 --fmad=false -Xcompiler "/O2,/utf-8" --shared "$PSScriptRoot\resident.cu" -o resident.dll
        if ($LASTEXITCODE) { throw 'CUDA resident build failed' }
    } finally { Pop-Location }
    & $python -B -m gpu_sim.resident_build --seal $dir
    if ($LASTEXITCODE) { throw 'Learner build verification failed' }
    Write-Output $dir
} finally { Pop-Location }

