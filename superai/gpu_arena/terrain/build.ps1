param([switch]$Probe,[switch]$DllOnly,[switch]$TestOnly)
$ErrorActionPreference = "Stop"
if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vs = & "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    & "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
}
$src = $PSScriptRoot
$base = (Resolve-Path "$src\..\..").Path
$dir = New-Item -ItemType Directory -Path "$base\runtime\gpu-arena-terrain" -Force
Push-Location $dir.FullName
try {
    $env:TMP = $dir.FullName
    $env:TEMP = $dir.FullName
    $deps = (Resolve-Path "$base\..\ra-arena\target\release\deps").Path
    $stock = '9816FB593ED7D6E15AF055B29AAAD89D9A1CFEB042DC0459BBDB4D8DD2BAE381'
    $lib = Get-ChildItem -LiteralPath $deps -Filter 'libvera20k_core-*.rlib' -File |
        Where-Object { (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash -eq $stock } |
        Select-Object -First 1
    if (!$lib) {throw "Stock VERA core SHA-256 $stock was not found under $deps"}
    $rflags = @('+1.98.0','--edition=2024','-C','opt-level=3','-L',"dependency=$deps",'--extern',"vera20k_core=$($lib.FullName)")
    if ($Probe) {
        rustc @rflags "$src\stock_probe.rs" -o stock_probe.exe
        if ($LASTEXITCODE) {throw "Stock probe compilation failed"}
        .\stock_probe.exe
        if ($LASTEXITCODE) {throw "Stock fixture failed"}
        return
    }
    if (!$TestOnly) {
        & "$env:CUDA_PATH\bin\nvcc.exe" -std=c++17 -arch=native -O3 -Xcompiler "/O2,/utf-8,/Zc:preprocessor" --shared "$src\terrain.cu" -o arena_terrain.dll
        if ($LASTEXITCODE) {throw "CUDA build failed"}
    }
    if ($DllOnly) {return}
    rustc @rflags -L "native=$($dir.FullName)" "$src\test.rs" -o test.exe
    if ($LASTEXITCODE) {throw "Rust test compilation failed"}
} finally {Pop-Location}
