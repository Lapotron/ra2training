param([switch]$Reference, [switch]$Tests, [switch]$Tactics, [switch]$Reuse)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$mode = if ($Reference) {'reference'} else {'fast'}
$name = if ($Reference) {'ice-reference'} else {'ice-v2'}
if ($Reference -and ($Tactics -or $Reuse)) { throw 'Reference is a separate build' }
$flags=@()
if ($Reuse) { $mode='reuse'; $name='ice-reuse' }
if ($Tactics) { $mode='tactics'; $name='ice-tactics'; $flags=@('/DICE_TACTICS_V3') }
$dir = "$root\runtime\sdk-$mode"
if (Test-Path "$root\runs\ice-v2\state.json") {
    $state=Get-Content "$root\runs\ice-v2\state.json" -Raw | ConvertFrom-Json
    if (($name -eq 'ice-v2' -or ($name -eq 'ice-reuse' -and $state.decoder)) -and (Test-Path "$root\runtime\$name.exe")) {
        $name="$name-candidate"
    }
}
New-Item -ItemType Directory -Force -Path $dir | Out-Null
if ($Tactics -or $Reuse) {
    & "$root\.venv\Scripts\python.exe" "$root\agent\sdk_experiment.py"
    Copy-Item -LiteralPath "$root\runtime\sdk-experiment\ra_arena_bot.hpp" -Destination "$dir\ra_arena_bot.hpp"
} else {
    & "$root\.venv\Scripts\python.exe" "$root\agent\sdk_v2.py" "$dir\ra_arena_bot.hpp" $mode
}
if ($LASTEXITCODE -ne 0) { throw "SDK preparation failed" }
Push-Location $dir
try {
    if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
      $vs=& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
      & "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
    }
    cl.exe @flags /nologo /std:c++20 /O2 /EHsc /utf-8 /permissive- /W4 "/I$dir" "$root\agent\main_v2.cpp" "/Fe:$root\runtime\$name.exe"
    if ($LASTEXITCODE -ne 0) { throw "Build failed" }
    if ($Tests) {
        $testname = if ($Tactics) {'test_strategy_v3'} else {'test_strategy_v2'}
        cl.exe /nologo /std:c++20 /EHsc /utf-8 /permissive- /W4 "/I$dir" "$root\agent\$testname.cpp"
        if ($LASTEXITCODE -ne 0) { throw "Test build failed" }
        & ".\$testname.exe"
        if ($LASTEXITCODE -ne 0) { throw "Controller tests failed" }
    }
} finally { Pop-Location }
