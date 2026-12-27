# Optional equal-economy opponents. Keep retail material under runtime.
$ErrorActionPreference='Stop'
$env:CARGO_BUILD_JOBS=3
$arena=(Resolve-Path "$PSScriptRoot\..\ra-arena").Path
function Confirm-Step {if ($LASTEXITCODE -ne 0) {throw "Build failed ($LASTEXITCODE)"}}
Push-Location $arena
try {
    Remove-Item Env:CARGO_TARGET_DIR -ErrorAction SilentlyContinue
    Set-Location "$arena\sparring\rust\ares"
    cargo fetch --locked
    Confirm-Step
    cargo build --profile fast --locked --offline -p ares-bot
    Confirm-Step
    Set-Location "$arena\sparring\rust\vanguard"
    cargo fetch --locked
    Confirm-Step
    cargo build --release --locked --offline
    Confirm-Step
    Set-Location $arena
    $env:CARGO_TARGET_DIR="$arena\target"
    & "$PSScriptRoot\viewer.ps1" -WithIni
    Set-Location "$PSScriptRoot\runtime"
    & "$arena\target\fast\extract-ini.exe" "$PSScriptRoot\runtime\yr"
    Confirm-Step
} finally { Pop-Location }
