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

## How much does a decision change the game?

The controller can override a choice for reasons such as a missing prerequisite, a
defense emergency, or money reserved for technology. During training it checks legal
alternatives to each model choice using the same player-visible observations for up
to eight callbacks. A choice counts once when an alternative changes an order. This
measures immediate control, not how good the order was. Multiple choices can affect
the same window. See [the trace code](agent/intent_trace.hpp).

Across the 86,824 decision windows in paired self-play rounds v0040 through v0047,
the model could change economy orders in 7,278 windows, unit mix in **284**
(0.33%), targeting in 28,033 and stance in 30,222. This makes unit mix particularly
hard to learn from a win or loss at the end of a long game. The monitor now shows
these counts and shares for the latest timed batch.

## Can the GPU learn more from games we already have?

[AlphaStar](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf)
combined supervised training, reinforcement learning and a league of opponents.
[Phasic Policy Gradient](https://arxiv.org/abs/2009.04416) explores a separate phase
for learning from values. [Shallow Updates for Deep Reinforcement Learning](https://proceedings.neurips.cc/paper_files/paper/2017/hash/393c55aea738548df743a186d15f3bef-Abstract.html)
fits a linear readout on learned representations. Our small experiment borrows
ideas from those papers. It leaves the recurrent network and all twelve action
outputs fixed. A regularized least squares solve on CUDA estimates a change to
the value output, capped at 0.08 RMS on the fitting data.

Each comparison starts from the original checkpoint after round v and fits on
round v alone. We measure mean squared error against discounted returns including
stall costs in v+1, using all recorded learner seats. Each seat gets a fresh
recurrent state. We check disjoint seeds, exported weights and the original
behavior estimates. Every round has equal weight. Later comparisons start over
from the historical checkpoint, so there is no compounded learning in this test.

| Fitting rounds | Scoring rounds | Original MSE | Auxiliary MSE | Rounds improved |
| --- | --- | ---: | ---: | ---: |
| 25 through 32 | 26 through 33 | 0.23774 | 0.23468 | 5 of 8 |
| 34 through 46 | 35 through 47 | 0.27404 | 0.27292 | 8 of 13 |

We picked ridge 0.1 from 0.1, 1 and 10 on the first window, then fixed it.
The later improvement averaged **0.41%**. The median GPU fit including feature
extraction was about 0.17 seconds with data already loaded. This excludes
archive verification, loading, scoring and Arena. The rounds share a training
lineage. The evidence is too weak to change the live learner.

## Can a brief lesson teach counterproduction?

[TStarBot-X](https://arxiv.org/pdf/2011.13729) describes using rules as teachers in
selected situations. [Kickstarting Deep Reinforcement Learning](https://arxiv.org/abs/1803.03835)
explores learning from teachers while continuing reinforcement learning.
We tested a limited rule that suggests anti-air support for visible air contacts,
otherwise anti-infantry support for at least two visible infantry. It abstains
without two friendly tanks or a matching contact. These coarse categories can
include noncombat threats. They omit details such as existing coverage, local
strength and the cost of delaying the next tank.

Only archived windows where unit mix could affect an order enter the fit. The
model receives no influence flags or future sightings. The regularized update
changes only the three unit mix outputs, balances the two rules and abstentions,
and limits average KL divergence to 0.02 in each fitting group. It leaves the
other outputs fixed. A student for v0032 learned from v0025 through v0032 and
was scored on v0034 through v0047 with disjoint seeds. Of 152,095 later windows,
561 had relevant decisions. Greedy agreement with the air rule rose from 7/143
to 38/143. Agreement with the infantry rule rose from 96/304 to 187/304. The
student also changed 15/114 choices where the teacher abstained.

We applied the same recipe to published v0047 using rounds 40 through 47 and
ran 12 stock-verified matches on standard Ice. Both players used the same
tactical code and opening book. The test used one fresh seed, 361508271, both
starts and native Brutal America, Iraq and Yuri. The original scored **0 wins,
1 draw, 5 losses**. The student lost all six. In four pairs the first order
difference was a production choice. In the Iraq game at waypoint 0, the first
difference came at tick 4,609. The original reached the 60,000-frame draw and
the student lost at 19,281. This panel is too small to estimate general strength.
It shows why we require paired game outcomes before accepting new advice.

Both experiments are offline. Neither modifies an active league or uploads
weights. The following study tests one production choice in matched games.

### Reproduce locally

These studies need CUDA and a local archive with complete verified games,
original rollouts, checkpoints and opening books. A single downloaded model
cannot supply these histories. The commands below use `runs\ice-pairs` and
write only under `runtime`. Specify `--root` and available round numbers for a
different compatible archive. The optional Arena test also needs a tactical
actor and game data. Experiment players stay separate from the replay launcher.

```bat
.venv\Scripts\python.exe -B value_replay.py --first 25 --last 32
.venv\Scripts\python.exe -B value_replay.py --first 34 --last 46 --ridge 0.1
.venv\Scripts\python.exe -B composition_study.py --fit 25 32 --test 34 47
.venv\Scripts\python.exe -B composition_study.py --fit 40 47 --arena --seed 361508271 --workers 12
```

## Does buying a Flak Track earlier improve match outcomes?

**We kept the original player.** Neither purchase order produced a win in
34 verified pairs against native Brutal. Only three pairs changed the result.
There was too little evidence to learn when to substitute a Flak Track.

The experiment borrows the idea of comparing actions through simulation from
[Rollout Sampling Approximate Policy Iteration](https://arxiv.org/abs/0805.2027).
We used a fixed schedule of six seeds, both starts and America, Iraq and Yuri
on standard Ice. In each pair, the same greedy v0047 Iraq player played two
games from the beginning. The [probe](purchase_probe.py) waited until both
vehicles were affordable and the base was secure. The minimum tank count
alternated between two and three by seed. One game ordered a Rhino and the
other ordered a Flak Track at that point. The player then resumed normal play.

All 72 replays passed Arena verification. Two of the 36 pairs never offered
an eligible purchase. The [analyzer](purchase_study.py) checked the remaining
pairs for identical starting conditions, commands and state hashes through
the decision frame, with matching player observations. It required exactly
one changed production order on the next tick and confirmed each vehicle
entered production. Snapshots 3,072 frames later are descriptive. Only final
scores can teach a preference, with a draw worth half a point.

| Sample | Pairs | Rhino W/D/L | Flak Track W/D/L |
| --- | ---: | ---: | ---: |
| First four seeds | 23 | 0/1/22 | 0/1/22 |
| Last two seeds, reserved for evaluation | 11 | 0/0/11 | 0/1/10 |
| All admitted pairs | 34 | 0/1/33 | 0/2/32 |

The Flak Track improved two results, worsened one and tied 31. Only two
training seeds contained a score difference. The [preference model](paired_outcomes.py)
requires at least three such seeds, so it abstained on all 11 reserved pairs.
Its default Rhino choice lost all 11. No model or opening book was promoted.

### Economy and technology

We counted a milestone once per game if the learner's `cash.csv` showed
that inventory at any observation. The 68 games in the admitted pairs
shared many early observations. They represent 34 matched comparisons.

| Games | Three or more miners | Radar | Battle Lab | Industrial Plant |
| --- | ---: | ---: | ---: | ---: |
| Rhino first, 34 | 0 | 0 | 0 | 0 |
| Flak Track first, 34 | 0 | 0 | 0 | 0 |
| Separate self-play pool pilot, 32 | 30 | 26 | 16 | 3 |

The separate pilot was the first round of a disposable pool run starting
from v0047. It sampled actions and mixed standard, cover, technology and
bunker openings. Its opponents also differed. This comparison cannot
attribute the economy gap to sampling, openings or opponent pressure alone.

In the 68 Brutal games, the model made 8,995 new economy decisions while
it had exactly two miners and at least two tanks. It selected the default
plan 8,677 times, growth 318 times and technology **zero** times. Each
decision lasts eight callbacks. Counting all qualifying 16-frame observations
instead gives 69,195 default, 2,515 growth and zero technology. The controller
can override these preferences. A useful next test would hold the opponents,
seeds, starts and opening fixed while changing the economy decision alone.

### Reproduce the paired purchase study

From `superai` on a configured Windows Ice installation, run the following
command to build a separate probe and play all 72 games. It uses the published
v0047 model and the local Arena installation. It leaves the training league
unchanged.

```bat
.venv\Scripts\python.exe -B -u purchase_study.py --seed 476981521 --seeds 6 --workers 12
```

To recheck an existing panel without playing, replace `pairs-ID` with the
folder printed by the collector. Keep the original probe, policy, book and
game files in place. The command rebuilds `pairs.json` and `report.json`.
The report includes excluded fixtures, the two seed groups and economy
counts for both purchases.

```bat
.venv\Scripts\python.exe -B purchase_study.py --analyze runtime\purchase-lab\pairs-ID
```
