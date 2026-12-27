# Build a research-only executable against the pinned Arena libraries.
# The lesson generator is never linked into the player or the ranked game host.
$ErrorActionPreference = 'Stop'
& "$PSScriptRoot\windows\msvc.ps1"
& "$PSScriptRoot\windows\training-tools.ps1"
$arena = (Resolve-Path "$PSScriptRoot\..\ra-arena").Path
$folder = New-Item -Path "$PSScriptRoot\runtime\crush-school" -ItemType Directory -Force
$env:CARGO_TARGET_DIR = "$arena\target"
Push-Location $arena
try {
    $dependencies = @{}
    cargo.exe +1.98.0 build --locked --release --lib -p ra-arena-vera --message-format=json | ForEach-Object {
        $row = $_ | ConvertFrom-Json
        if ($row.reason -eq 'compiler-artifact' -and $row.target.name -in 'ra_arena_vera','vera20k_core','serde_json') {
            foreach ($file in $row.filenames) {
                if ($file.EndsWith('.rlib')) { $dependencies[$row.target.name] = $file }
            }
        }
    }
    if ($LASTEXITCODE -or $dependencies.Count -ne 3) { throw 'Could not identify the Arena library dependencies' }
    $extra = @()
    foreach ($name in $dependencies.Keys) { $extra += @('--extern', "$name=$($dependencies[$name])") }
    rustc.exe +1.98.0 --edition 2024 -C opt-level=2 -L "dependency=$arena\target\release\deps" @extra "$PSScriptRoot\crush_lab.rs" -o "$($folder.FullName)\crush_lab.exe"
    if ($LASTEXITCODE) { throw 'Could not compile the tactical simulator' }
} finally { Pop-Location }
