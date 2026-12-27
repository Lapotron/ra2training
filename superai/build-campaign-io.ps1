param([switch]$Field,[switch]$Mining,[switch]$Combat,[switch]$Budget,[switch]$Tests,[switch]$Assault,[string]$Tactics,[switch]$Reserve,[string]$Sweep,[switch]$Recon,[switch]$Income,[switch]$Salvage,[switch]$Detection,[switch]$Crush,[switch]$ArmorFirst,[switch]$RadarReserve,[switch]$Research,[ValidateSet(256,512,768,1536)][int]$GruWidth=256,[switch]$Lessons)
# Isolated V1 build. The campaign actor and the shared SDK are never modified.
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$dir = New-Item -ItemType Directory -Path "$root\runtime\campaign-io\$([guid]::NewGuid().ToString('N').Substring(0,10))"
Push-Location $root
try {
    @'
from pathlib import Path
from agent.sdk_experiment import experimental, SDK
import sys
source = experimental(SDK.read_text(encoding="utf-8"))
after = 'std::cin.tie(nullptr);'
assert source.count(after) == 1
source = '#include "campaign_input.hpp"\n' + source.replace(after, after+'\n    ObservationBuffer buffer;')
Path(sys.argv[1], 'ra_arena_bot.hpp').write_text(source,encoding='utf-8')
'@ | & "$root\.venv\Scripts\python.exe" - $dir.FullName
    if ($LASTEXITCODE -ne 0) { throw 'SDK generation failed' }
    if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        $vs=& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        & "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
    }
    if ($Tactics) {
        if (!$Field -or !$Assault) {throw 'The skirmish policy requires -Field -Assault'}
        & "$root\.venv\Scripts\python.exe" -B -m gpu_sim.export $Tactics $dir.FullName
        if ($LASTEXITCODE) {throw 'Could not export skirmish weights'}
    }
    if ($Sweep) {
        if (!$Field -or !$Assault -or $Tactics -or $Reserve) {throw 'Sweep requires -Field -Assault and its own player'}
        & "$root\.venv\Scripts\python.exe" -B -m gpu_sim.export_sweep $Sweep $dir.FullName
        if ($LASTEXITCODE) {throw 'Could not export tactic choices'}
    }
    Set-Location $dir.FullName
    cl.exe /nologo /std:c++20 /O2 /EHsc /utf-8 /permissive- /W4 "/I$dir" "/I$root\agent" "$root\agent\test_short_game.cpp"
    if ($LASTEXITCODE -ne 0) { throw 'Test build failed' }
    & ".\test_short_game.exe"
    if ($LASTEXITCODE -ne 0) { throw 'Endgame guard failed' }
    cl.exe /nologo /std:c++20 /O2 /EHsc /utf-8 /permissive- /W4 "/I$dir" "/I$root\agent" "$root\agent\test_spy_guard.cpp"
    if ($LASTEXITCODE -ne 0) { throw 'Spy guard build failed' }
    & ".\test_spy_guard.exe"
    if ($LASTEXITCODE -ne 0) { throw 'Spy guard test failed' }
    foreach ($suite in @('contact_guard','squad','engagement','economy','miner_guard','gem_mining','gem_placement','map_memory')) {
        cl.exe /nologo /std:c++20 /O2 /EHsc /utf-8 /permissive- /W4 "/I$dir" "/I$root\agent" "$root\agent\test_$suite.cpp"
        if ($LASTEXITCODE) { throw "Build failed for test_$suite" }
        & ".\test_$suite.exe"
        if ($LASTEXITCODE) { throw "Check failed for test_$suite" }
    }
    $flags=@()
    if ($Field -or $Mining) { $flags+='/DFIELD_MINING' }
    if ($Research) {
        if (!$Income -or !$Sweep) { throw "Research needs -Field -Assault -Income -Sweep" }
        $flags+='/DFIELD_RESEARCH'
    }
    if ($Field -or $Combat -or $Assault) { $flags+='/DFIELD_COMBAT' }
    if ($Assault) { $flags+='/DFIELD_ASSAULT' }
    if ($RadarReserve) {
        if (!$Income) { throw "RadarReserve needs -Income" }
        $flags+='/DFIELD_RADAR_RESERVE'
    }
    if ($ArmorFirst) {
        if (!$Income) { throw "ArmorFirst needs -Income" }
        $flags+='/DFIELD_ARMOR_FIRST'
    }
    if ($Crush) {
        if (!$Field) { throw "Crushing requires -Field" }
        $flags+='/DFIELD_CRUSH'
    }
    if ($Detection) {
        if (!$Field) { throw "Detector support requires -Field" }
        $flags+='/DFIELD_DETECTION'
    }
    if ($Income -or $Salvage) {
        if (!$Field) { throw "Income and Salvage require -Field" }
        if ($Income) { $flags+='/DFIELD_INCOME' }
        if ($Salvage) { $flags+='/DFIELD_SALVAGE' }
    }
    if ($Recon) {
        if (!$Field -or !$Assault) { throw "Recon needs -Field -Assault" }
        $flags+='/DFIELD_RECON'
    }
    if ($Sweep) { $flags+='/DFIELD_SWEEP' }
    if ($Reserve) {
        if (!$Field -or !$Assault) { throw "Reserve needs -Field -Assault" }
        $flags+='/DFIELD_RESERVE'
    }
    if ($Tactics) {
        $flags+='/DWARP_TACTICS'
        cl.exe /nologo /std:c++20 /O2 /EHsc /utf-8 /permissive- /W4 "/I$dir" "/I$root\agent" "$root\agent\test_warp_tactics.cpp"
        if ($LASTEXITCODE) {throw 'Skirmish inference probe failed to compile'}
        & ".\test_warp_tactics.exe"
        if ($LASTEXITCODE) {throw 'Skirmish inference differs from PyTorch'}
    }
    if ($Field -or $Budget) { $flags+='/DFIELD_BUDGET' }
    if ($flags.Count) { $flags+='/DFIELD_LOG' }
    if ($GruWidth -ne 256) { $flags+="/DEXPERIMENTAL_GRU=$GruWidth" }
    if ($Tests) {
        $cases = @('terrain_lookup','field_mining','field_combat','field_budget','intent_trace','intent_index','opening_student','intercept_policy','cuda_client','micro_teacher')
        if ($Assault) { $cases+='assault' }
        if ($Recon) { $cases+='field_scout' }
        if ($Salvage) { $cases+='field_salvage' }
        if ($Detection) { $cases+='field_detection' }
        if ($Crush) { $cases+='field_crush' }
        if ($Research) { $cases+='field_prospect' }
        foreach ($case in $cases) {
            $extras = @()
            if ($Research -and $case -eq 'field_prospect') { $extras+=$flags }
            if ($Income -and $case -in 'field_budget','field_mining') { $extras+='/DFIELD_INCOME' }
            if ($ArmorFirst -and $case -eq 'field_budget') { $extras+='/DFIELD_ARMOR_FIRST' }
            if ($RadarReserve -and $case -eq 'field_budget') { $extras+='/DFIELD_RADAR_RESERVE' }
            if ($Reserve -and $case -in 'field_budget','assault') { $extras+='/DFIELD_RESERVE' }
            cl.exe @extras /nologo /std:c++20 /O2 /EHsc /utf-8 /permissive- /W4 "/I$dir" "/I$root\agent" "$root\agent\test_$case.cpp"
            if ($LASTEXITCODE -ne 0) { throw "Test build failed for $case" }
            & ".\test_$case.exe"
            if ($LASTEXITCODE -ne 0) { throw "Test failed for $case" }
        }
    }
    cl.exe @flags /nologo /std:c++20 /O2 /EHsc /utf-8 /permissive- /W4 "/I$dir" "/I$root\agent" "$root\agent\main.cpp" /Fe:frontier-io.exe
    if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
    if ($Lessons) {
        foreach ($task in @("micro","transport")) {
            cl.exe @flags /nologo /std:c++20 /O2 /EHsc /utf-8 /permissive- /W4 "/I$dir" "/I$root\agent" "$root\agent\${task}_scenarios.cpp"
            if ($LASTEXITCODE) { throw "Lesson generator build failed for $task" }
            & ".\${task}_scenarios.exe" ".\$task" 96
            if ($LASTEXITCODE) { throw "Lesson generation failed for $task" }
        }
    }
    if ($flags.Count) {
        $files = Get-ChildItem -Path "$root\agent\*.hpp","$root\agent\main.cpp",".\ra_arena_bot.hpp",".\frontier-io.exe" | Get-FileHash
        @{flags=$flags; hashes=$files} | ConvertTo-Json -Depth 3 | Set-Content -Encoding utf8 .\field.json
    }
    (Resolve-Path '.\frontier-io.exe').Path
} finally { Pop-Location }
