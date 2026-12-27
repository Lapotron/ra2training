# Ground combat in the batched training simulator

[combat.cuh](combat.cuh) runs on CPU and CUDA with the same integer arithmetic. Each lane owns a two-sided world. The combat step runs after mining and production, with 16 frames per step. Use this environment to generate tactical practice. Score every promotion candidate in the original Arena engine.

## What is checked against VERA

The local reference is the [pinned Rust engine](../../ra-arena/third_party/vera20k/src/sim/combat/) and the installed rules. [oracle.json](oracle.json) records the exact revision, input hashes, damage and range probes.

- **Direct hits.** [VERA's damage kernel](../../ra-arena/third_party/vera20k/src/sim/combat/damage/kernel.rs) truncates the product of damage and an armor coefficient. For this particular set of unmodified weapons, the decimal percentages that are not multiples of 25 are just below the exact fraction under the engine's truncated floating-point arithmetic. The integer correction in `hit` reproduces the stock center hit on each of the five armor groups. For example, the Rhino Tank deals 53 damage per shot to concrete. A different ruleset or a change of weapon requires a new comparison.
- **Flat direct range.** The [mapless direct gate](../../ra-arena/third_party/vera20k/src/sim/combat/in_range.rs) tests a whole-lepton distance against the inclusive maximum. The [table root](../../ra-arena/third_party/vera20k/src/util/native_x87.rs) retains the top 14 significant bits of the squared distance and truncates the root. For a weapon with maximum range R, the first excluded square is (R + 1)² rounded up to the next representable bin, including this bin if already exact. The GPU compares integer squares to that threshold. This preserves cases where a conventional Euclidean test would disagree. The direct range helper is bounded to the supplied ground weapons. Sight independently uses an exact 12-cell radius, shared by allied units.
- **Reload.** The [VERA countdown](../../ra-arena/third_party/vera20k/src/sim/combat/rof.rs) belongs to the weapon owner across retargets. The simulator tracks remaining frames across decision boundaries. The Apocalypse Tank fires two projectiles with a 3–5 frame burst gap. An ordinary reload takes the weapon's base ROF plus 0–2 frames at neutral modifiers. The draw uses an independent deterministic counter keyed by seed, frame and unit slot. It does not reproduce the full scenario's RNG sequence.

## Training assumptions

The policy assigns one posture and one target priority to each army. Shared sight limits target selection. A push with no contacts follows the supplied attack waypoint. Defenders engage nearby raiders, and withdrawing fighters move toward home even while firing at close contacts. Miners can fire within range but never receive movement orders from combat. Priority choices favor hostile fighters, income or production. Friendly shooters reserve projected damage and redirect once a target has enough pending damage. Units select shots and movement before either side loses health or moves, so simultaneous kills are possible. Kill and loss counters use a destroyed unit's full purchase price as a training statistic.

The model assumes flat terrain and straight paths, instantaneous impacts and one target per firing unit per interval. It omits projectile travel and scatter, area damage, elevation and line of sight obstacles, building foundation bonuses, collision resolution, veteran and house modifiers, aircraft, special weapons and native mission scheduling. Positions and sight are sampled at the interval boundary. These approximations can change timing, losses and tactical preferences. A matching arithmetic probe or CPU/GPU trajectory is insufficient to establish full VERA replay equivalence.

## Local checks

From a Visual Studio x64 developer shell in this directory, build the standalone checks in a temporary directory.

```powershell
$src = (Resolve-Path .\test_combat.cpp).Path
$work = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
Push-Location $work.FullName
try {
    cl.exe /std:c++20 /O2 /EHsc /utf-8 /permissive- /W4 /nologo $src
    if ($LASTEXITCODE) { throw "Compilation failed" }
    & .\test_combat.exe
    if ($LASTEXITCODE) { throw "Combat checks failed" }
} finally { Pop-Location }
```

The tests compare all 30 attacker and armor combinations, scan range boundaries against a separately calculated table root, and exercise mutual kills, overkill redirection, cooldown continuity, burst timing, target priorities, hidden contacts, defense, withdrawal and miner navigation.
