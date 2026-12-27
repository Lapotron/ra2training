param([switch]$NoSwarm,[switch]$Tests)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$dir=Join-Path $root 'runtime\sdk-economy'
New-Item -ItemType Directory -Force $dir|Out-Null
$flags=@('/DICE_ECONOMY')
$name='economy'
if (!$NoSwarm) { $flags+='/DICE_SWARM'; $name='squad' }
& "$root\.venv\Scripts\python.exe" "$root\agent\sdk_experiment.py"
if ($LASTEXITCODE) {throw 'SDK generation failed'}
Copy-Item -LiteralPath "$root\runtime\sdk-experiment\ra_arena_bot.hpp" -Destination "$dir\ra_arena_bot.hpp"
Push-Location $dir
try {
    if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        $vs=& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        & "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
    }
    $common=@('/nologo','/std:c++20','/EHsc','/utf-8','/permissive-','/W4',"/I$dir")
    cl.exe @flags @common /O2 "$root\agent\main_v2.cpp" "/Fe:$dir\ice-$name.exe"
    if ($LASTEXITCODE) {throw 'Candidate build failed'}
    if ($Tests) {
        foreach ($test in @('test_miner_control','test_swarm_control','test_technology')) {
            cl.exe @common "$root\agent\$test.cpp" "/Fe:$dir\$test.exe"
            if ($LASTEXITCODE) {throw "Could not build $test"}
            & "$dir\$test.exe"
            if ($LASTEXITCODE) {throw "Failed $test"}
        }
    }
    $id=(Get-FileHash -LiteralPath "$dir\ice-$name.exe").Hash.ToLowerInvariant().Substring(0,12)
    $path="$root\runtime\ice-$name-$id.exe"
    if (!(Test-Path -LiteralPath $path)) { Copy-Item -LiteralPath "$dir\ice-$name.exe" -Destination $path }
    Write-Output $path
} finally { Pop-Location }
