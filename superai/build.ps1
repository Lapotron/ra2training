param([switch]$Stack, [switch]$Viewer, [switch]$Agent, [switch]$Test, [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Name='player')
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
& "$root\windows\msvc.ps1"
$arena=(Resolve-Path "$root\..\ra-arena").Path
$runtime=Join-Path $root 'runtime'
New-Item -ItemType Directory -Force $runtime | Out-Null
function Assert-BuildSuccess { if ($LASTEXITCODE -ne 0) { throw "Build failed ($LASTEXITCODE)" } }
$env:DOTNET_ROOT="$runtime\dotnet"
$env:DOTNET_CLI_TELEMETRY_OPTOUT=1
$env:CARGO_TARGET_DIR="$arena\target"
Push-Location $arena
try {
  if ($Stack) {
    & "$env:DOTNET_ROOT\dotnet.exe" build dotnet/Arena -c Release -p:RestoreLockedMode=true
    Assert-BuildSuccess
    & "$env:DOTNET_ROOT\dotnet.exe" dotnet/Arena/bin/Release/net8.0/RaArena.dll self-test
    Assert-BuildSuccess
    cargo build --release --locked -p ra-arena-vera
    Assert-BuildSuccess
  }
  if ($Viewer) {
    # This is Arena's patched replay client, not standalone VERA20K.
    & "$root\viewer.ps1"
  }
  if ($Agent -or $Test -or !($Stack -or $Viewer)) {
    Set-Location $runtime
    if ($Agent -or !$Test) {
      cl.exe /nologo /std:c++20 /O2 /EHsc /utf-8 /permissive- /W4 "/I$arena\examples\cpp-sdk" "$root\agent\main.cpp" "/Fe:$runtime\$Name.exe"
      Assert-BuildSuccess
    }
    if ($Test) {
      cl.exe /nologo /std:c++20 /EHsc /utf-8 /permissive- /W4 "/I$arena\examples\cpp-sdk" "$root\agent\test_strategy.cpp"
      Assert-BuildSuccess
      & "$runtime\test_strategy.exe"
      Assert-BuildSuccess
    }
  }
} finally {Pop-Location}
