$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vs = & "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    & "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
}
$python = Join-Path $root '.venv\Scripts\python.exe'
$dst = & $python "$PSScriptRoot\bindings.py" --build-dir
if ($LASTEXITCODE) { throw 'Build ID failed' }
New-Item -ItemType Directory -Force -Path $dst | Out-Null
Push-Location $dst
try {
    foreach ($test in 'combat','economy') {
        cl.exe /nologo /std:c++20 /O2 /EHsc /utf-8 /permissive- /W4 "$PSScriptRoot\test_$test.cpp"
        if ($LASTEXITCODE) {throw "$test test build failed"}
        & ".\test_$test.exe"
        if ($LASTEXITCODE) {throw "$test test failed"}
    }
    & "$env:CUDA_PATH\bin\nvcc.exe" -std=c++17 -arch=native -O3 -Xcompiler "/O2,/openmp,/utf-8" --shared "$PSScriptRoot\device.cu" -o battles.dll
    if ($LASTEXITCODE) {throw "Simulation build failed"}
    & $python "$PSScriptRoot\bindings.py" --seal
    if ($LASTEXITCODE) {throw "Build record failed"}
    Write-Output $dst
} finally {Pop-Location}
