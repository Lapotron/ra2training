# Ice tactical training

## Run on Windows

Use an existing [Ice installation](../README.md) with a working CUDA trainer. Wait for the previous trainer to exit. Dashboard pause still holds the training lock. To let a v0047 run finish its current round, run `type nul > runs\ice-remote-v0047\STOP` in the superai directory.

```bat
cd /d C:\ra2training\source\superai
git pull --ff-only origin main && Train-Tactics.cmd --workers 32 --minutes 480
```

The command starts or resumes **Ice Tactical Self-play 8M**. It skips Intel calibration and builds a separate x64 player on first use. CPU workers simulate matches. CUDA trains the 7,847,173-parameter strategy network. This branch applies the tank tactic to both seats. It keeps the 32-game self-play schedule, the 60,000-frame limit, short game, shroud, full tech, superweapons and normal order limits.

The first launch freezes the latest committed, verified round from `runs\ice-remote-v0047` in `runs\tactics-seed`. If no local rounds exist it uses the pinned public v0047 checkpoint. A corrupt journal or changed model stops initialization. The optimizer moments, RNG, update counter and book carry over. The child has its own round numbering starting at v0000. Keep its seed folder and player executable. An update to the original league never replaces the child. To end after the next checkpoint, create `runs\ice-remote-tactics\STOP`. Remove that file before resuming. The optional sync command is `Sync-Checkpoints.cmd --run ice-remote-tactics`.

## Check strength separately

```bat
.venv\Scripts\python.exe -B -u evaluate_tactics.py --workers 12 --seeds 1 --seed 71001901
Watch-Tactics.cmd
```

After at least one child round, this compares the latest committed model to the child v0000 with identical tactical code. Each seed runs both starts against native Brutal America, Iraq and Yuri. Both players make greedy decisions. Every result must pass Arena replay verification. Use fresh seeds for later comparisons. With `--seeds 16` the cost is 96 matches per player, 192 total. Results and replays stay in `runtime\crush-school\comparison-*`. The launcher checks the replay digest and opens the highest-scoring candidate game in the newest completed panel. It needs the Arena viewer. No evaluation episode enters PPO or automatically replaces a player.

For a controlled comparison of the tank tactic alone, use `--maneuver-only`. This holds both players at published v0047, changes only the maneuver switch and uses no new PPO weights. Our two development panels used `--seed 7932610 --seeds 2 --sides 0` and `--seed 70645000 --seeds 1`.

| Opponent | Baseline W/D/L | Maneuver W/D/L |
| --- | --- | --- |
| America | 0/0/6 | 0/0/6 |
| Iraq | 0/0/2 | 1/0/1 |
| Yuri | 0/0/2 | 0/0/2 |

The Iraq win at waypoint 6 ended at frame 59,862. The first movement order for this tactic came at frame 12,720. Orders alone cannot confirm a kill. These ten paired settings and one changed outcome are insufficient to claim a higher win rate. The model stays experimental. No other maps have been evaluated here.

## Learning rate experiment

Each comparison restored the original pre-round network, Adam state and shuffle RNG. Within each archived v0040 to v0047 round, 36 player histories trained the candidate and 12 tested it. Whole seeds stayed together across seats and swapped starts. Each fit checked the recorded behavior probabilities and value estimates. The metric is the mean squared error of the predicted value against the discounted outcome including the bounded stall cost, averaged over observations within a round and then over rounds.

| Archived rounds | Original rate 0.0002 | Experimental rate 0.00005 |
| --- | ---: | ---: |
| v0044 to v0047, first comparison | 0.2584 | 0.2519 |
| v0040 to v0043, separate check | 0.3667 | 0.3456 |
| All eight rounds | 0.3125 | 0.2987 |

The lower rate improved this metric in six of eight rounds. Earlier and later checkpoints share a training lineage. This study measures short-term prediction quality on recorded games. A better score here does not establish better play. GAE lambda stays at 0.95, which beat both 0.98 and 0.99 on three of four initial rounds at the original rate. The original per-head policy drift limit and rollback still apply.

With an archive containing the original verified games and behavior checkpoints, reproduce the comparison with the commands below. The default path is `runs\ice-pairs`. Use `--root` to select another compatible paired archive.

```bat
.venv\Scripts\python.exe -B credit_study.py 44 45 46 47
.venv\Scripts\python.exe -B credit_study.py --rates-only 40 41 42 43
```

## Tank drills

The policy compares driving one cell beyond infantry with firing at the first soldier. In each paired VERA drill the tank and infantry start from the same position and stance for both actions. The label favors removing threats early and preserving tank HP, with a penalty for missing the exit. The model uses tank type, infantry type, distance, depth, width and diagonal direction. It receives no hidden deployment flag or future information. Only the offline generator can spawn units.

Six Ice sites provided 1,720 admitted training pairs. Two other sites and seeds provided 561 held-out pairs. The fitted table chose movement in 496. Of those, 465 scored better and 31 worse than firing. Across the 561 comparisons it recorded 646 additional infantry kills and retained 8,137 more tank HP than always firing. Average gain was 0.63325, close to 0.63355 for always driving on these deliberately simple lanes. The table showed no advantage over always driving there.

Safety checks run separately. In 470 drills against deployed Guardian GIs, firing killed 230 and movement killed four. In 458 drills with a normal GI beside a Guardian GI, movement killed 428 infantry and firing killed zero. This short test counts all infantry together. The controller conservatively avoids Guardian GIs even in mixed groups. It also skips retreats, wounded and infested vehicles, blocked lanes, nearby armor and visible defenses. It commits at most one healthy Rhino or Apocalypse, allowing the other squad members to keep their orders.

Rebuild the data locally with the pinned Rust toolchain and game installation. The resulting table goes under `runtime\crush-school` by default. Compare it to `agent\roll_values.hpp` before changing a player. The child trainer uses the checked-in table, so it can start without running the drills.

```bat
powershell -NoProfile -ExecutionPolicy RemoteSigned -File build-crush-lab.ps1
.venv\Scripts\python.exe -B crush_drills.py --workers 8
.venv\Scripts\python.exe -B train_crush.py
.venv\Scripts\python.exe -B crush_drills.py --guards --workers 8
```
