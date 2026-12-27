param([Parameter(Mandatory=$true)][string]$OutputDir)
$ErrorActionPreference = 'Stop'
$dir = (Resolve-Path -LiteralPath $OutputDir).Path
if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vs=& "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    & "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
}
Push-Location $dir
try {
    & "$env:CUDA_PATH\bin\nvcc.exe" -std=c++17 -O3 -arch=native -shared -cudart=static -Xcompiler "/O2,/utf-8" "$PSScriptRoot\sight.cu" -o arena_sight.dll
    if ($LASTEXITCODE) { throw "CUDA library build failed" }
    rustc +1.98.0 --edition=2024 --crate-name arena_sight --crate-type=rlib -C opt-level=3 "$PSScriptRoot\sight_bridge.rs" -o libarena_sight.rlib
    if ($LASTEXITCODE) { throw "Rust GPU interface build failed" }
} finally { Pop-Location }
