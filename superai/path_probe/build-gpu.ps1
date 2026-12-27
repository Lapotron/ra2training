$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    & "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
}
Push-Location (Join-Path $root "runtime")
try {
    & "$env:CUDA_PATH\bin\nvcc.exe" -std=c++17 -arch=native -O3 -Xcompiler "/O2,/openmp,/utf-8" --shared "$PSScriptRoot\ore_paths.cu" -o ore_paths.dll
    if ($LASTEXITCODE) {throw "CUDA build failed"}
} finally {Pop-Location}
