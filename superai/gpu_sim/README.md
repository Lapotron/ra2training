# GPU skirmish training

This prototype trains tactics in thousands of simplified ground battles at once. The [latest tactic search](../runs/field-trials/practice-0-sweep/summary.json) transferred to two draws and six losses in verified Arena games. The [comparison actor](../runs/field-trials/practice-0-counter/summary.json) lost all eight. The campaign player is unchanged.

## Which work runs on the GPU

The full 42-game campaign uses up to 32 CPU processes. CUDA updates the neural network after collection. This directory has a separate GPU simulator with simplified rules. Its frames, games and outcomes never enter the campaign totals. See the [full engine measurements](../GPU-REPORT.md).

### Faster local experiments

From `superai` in PowerShell, build both source-checked DLLs once. Rebuild after changes to their kernels. The optimizer extension is optional. Pass `--fused` for the CUDA packing, generalized advantage estimation and PPO gradient kernels. Runs keep the exact build and training options required to resume.

```powershell
$py = '.\.venv\Scripts\python.exe'
& .\gpu_sim\build.ps1
& .\gpu_sim\build-learner.ps1
& $py -B -m gpu_sim.learn --aligned --fused --worlds 8192 --eval 1536 --bc 3 --rounds 50 --seed 628103
& $py -B -m gpu_sim.strategy_sweep --chunk 512 --chunks 12
& $py -B -m gpu_sim.league_probe --widths 45 180 360 --layouts 5760
```

The [paired search](strategy_sweep.py) plays 13 tactics on the same starting worlds, with three opponents and both starts. A selector uses visible armor, trucks and lab status. Sparse groups borrow evidence from the global mean. It saves `selection.json` before testing on other starts with new opposing scripts. [The renderer](export_sweep.py) checks the saved selection digest before generating a private experiment header. To reproduce an actor build, pass the new directory to `.\build-campaign-io.ps1 -Field -Assault -Sweep runs/gpu-sim/strategy-…`. The C++ adaptation uses existing Arena production, targeting and order checks. It selects at the first two-tank window, so it samples a narrower set of armor states than the GPU training bank.

The [cross-play benchmark](league_probe.py) pits every tactic against every other tactic including itself. All widths process the same 5,760 training layouts. With 13 × 13 matchups per layout, each timed pass has 973,440 skirmishes. The benchmark rejects any change in final frames or outcomes. The reported throughput includes policy execution, simulation and resets. It excludes loading the initial layout bank, warm-up, graph capture and the final copy of results. The three runs contribute the same unique games to one score matrix.

To check correctness on the local GPU, set `$env:WARP_GRAPH_TEST='1'` and run `& $py -B -m unittest test_warp_sim test_warp_graphs test_warp_fused test_strategy_sweep`.

## What the player learns

Every 128 simulated frames, a neural network chooses production, posture, target priority and mining strategy. It sees 32 features and legal action masks. Reward and outcome stay outside the policy inputs. [Training](learn.py) starts with imitation of a scripted teacher, then uses proximal policy optimization (PPO) against three scripted styles. Movement and firing remain scripted.

Each side starts with a base and army sharing 16 slots. Battles time out as draws at 6,144 frames. [Combat](combat.md) and [production](economy.md) use selected [VERA rule checks](oracle.json). The simulator omits terrain routing, collisions, aircraft and much of the tech tree. It cannot reproduce full replays or measure Arena speed.

## Run locally

Use PowerShell from [superai](../) with the project virtual environment, CUDA-enabled PyTorch, the CUDA Toolkit and Visual Studio C++ tools. [Build](build.ps1) runs the native checks and puts a separate DLL in `runtime/gpu-sim/<source-hash>/`. The following checks use synthetic worlds and need no match archive.

```powershell
$py = '.\.venv\Scripts\python.exe'
& .\gpu_sim\build.ps1
& $py -m unittest -v test_warp_sim
& $py -m gpu_sim.graphs --worlds 512 --repeats 4
```

[Benchmarking](bench.py), training and evaluation use local campaign trajectories from updates 13–30. [Scenario generation](scenarios.py) samples friendly positions, resources, army counts and surveyed ore, then randomizes the opposing army and deposits. Standard Ice updates 13–24 supply training templates. The `ice` split uses later standard Ice starts. The `test` split uses northern Ice starts and Deadman's Ridge. These source games are disjoint within this experiment. All came from the campaign training archive.

```powershell
& $py -m gpu_sim.bench --sizes 4096 8192 --workers 1 --repeats 5
& $py -m gpu_sim.learn --worlds 4096 --bc 6 --rounds 100 --epochs 3 --eval 1536 --seed 628103
$run = Read-Host 'Pilot directory printed by gpu_sim.learn'
& $py -m gpu_sim.challenge $run
```

- CUDA graphs and one CPU worker preparing the next batch are enabled by default. Use `--serial` to disable prefetch, `--eager` to disable graph capture, or both for the original training loop. `--device cpu` runs a CPU pilot.
- Add `--aligned` to **learn** for a separate transfer experiment. It lengthens approaches, adjusts the starting force, masks unavailable payment and casualty statistics, and prevents the learner from ordering infantry. [These changes](aligned.py) alter the task, so compare players on matching settings.
- A `STOP` file in `runs/gpu-sim/pilot-<id>/` requests a checkpoint after the current update. Remove it before resuming with the same arguments and `--resume $run`.
- In `history.json`, higher entropy means the policy spreads probability across more legal choices. Judge strength by held-out results. The number of available choices can itself change entropy.
- The [challenge](challenge.py) freezes the teacher, imitation and final PPO players. It requires the original build and matching inputs. After a rebuild, use the saved report for older pilots or run a new pilot.

## Local measurements

The three original pilots used the command above with the indicated flags, before the kernel changes and without `--aligned`. Each completed 434,176 skirmishes and 1,705,183,760 simulated frames. Times sum recorded setup, graph capture, rollout and learning across 106 updates. They exclude startup, checkpoint writes and final evaluation.

| Training mode | Extra flags | Update time, total | Million simulated frames/s |
|---|---|---:|---:|
| [Eager](../runs/gpu-sim/pilot-1798288258667398300/history.json) | `--eager --serial` | 37.11 s | 45.95 |
| [CUDA graphs](../runs/gpu-sim/pilot-1798288725612785600/history.json) | `--serial` | 17.34 s | 98.32 |
| [Graphs and prefetch](../runs/gpu-sim/pilot-1798289023508818500/history.json) | Previous kernel | 15.29 s | 111.56 |
| [Graphs, prefetch and optimized kernels](../runs/gpu-sim/pilot-1798289167562808500/history.json) | Default | **11.25 s** | **151.51** |

The fourth run processed the same 13,479,776 active decisions **3.30× faster** than eager execution. All 106 rounds matched on step counts, frames, results, entropy and both loss values. Final policy weights, optimizer state, CPU and GPU random states and evaluation scores also matched exactly. The [GPU readings](../runtime/warp-core-samples.csv) taken at 250 ms intervals had 87% median system load between config creation and final checkpoint write. The short pilot finishes before most full Arena batches.

The [seven-repeat benchmark](../runs/gpu-sim/bench-1798289321810520400.json) shows why the full game still uses CPU workers. At eight reduced worlds, 16 decisions took 0.56 ms on eight CPU threads and 6.05 ms on the GPU. At 4,096 worlds the GPU took 14.61 ms with resident data and 16.89 ms including copies. At 8,192 worlds those times were 19.59 and 23.93 ms. The CPU was sharing the PC with live matches. Use the paired original-versus-optimized GPU comparison below to isolate kernel speed.

### Kernel comparison

The optimized kernels share visibility checks across sides, scan visible targets in slot order, reuse threat estimates across mining routes and pack damage values checked at compile time. The new CPU and both CUDA implementations matched the original CPU across 11,455,518 integers per implementation over three validation seeds.

The [paired GPU benchmark](../runtime/warp-kernel-lab/validation.json) used seed 93173, one warm-up and nine timed repetitions in alternating order. Initial worlds and commands stayed on the GPU. Times below are medians for the complete sequence, including the state clone. Command generation, neural inference and learning were outside the timer. Every repetition matched the original final state and observations. The standard `bench` command compares current CPU and GPU backends separately.

| Commands per world | Worlds | Original | Optimized | Speedup |
|---|---:|---:|---:|---:|
| 16 random | 4,096 | 25.49 ms | 14.75 ms | 1.73× |
| 16 random | 8,192 | 30.90 ms | 19.66 ms | 1.57× |
| 48 scripted | 4,096 | 69.79 ms | 37.06 ms | 1.88× |
| 48 scripted | 8,192 | 87.37 ms | 51.08 ms | 1.71× |

### Generalization and Arena transfer

All three pilots had identical [standard evaluation counts](../runs/gpu-sim/pilot-1798289023508818500/evaluation.json). The [eager](../runs/gpu-sim/pilot-1798288258667398300/challenge.json) and [graph](../runs/gpu-sim/pilot-1798288725612785600/challenge.json) pilots also matched on a harder challenge using the original build. Each split used 256 fresh worlds, both seats and three unfamiliar opponent styles covering pressure, defense and trading. The six outcomes per world are related. Score gives one point per win and half per draw, divided by games played.

| Challenge split | Teacher score | Imitation score | PPO score | PPO wins / draws / losses |
|---|---:|---:|---:|---:|
| Standard Ice templates | 43.98% | 43.46% | 75.26% | 953 / 406 / 177 |
| Northern Ice and Ridge templates | 43.62% | 42.94% | 76.11% | 976 / 386 / 174 |

The optional [actor build](../build-campaign-io.ps1) exports only posture and target priority, checks C++ inference against PyTorch and prints a private executable path. The [Arena controller](../agent/warp_plan.hpp) reconstructs inputs from current observations. Production, mining and unit execution stay with the existing controller.

```powershell
& .\build-campaign-io.ps1 -Field -Assault -Tactics $run
```

Building the actor starts no matches and promotes no model. The first [field trial](../field_trials.py) used the eager pilot against America, Iraq and Yuri on standard Ice and Iraq on northern Ice, with both starts per matchup. Its eight losses leave transfer to native Brutal unproven.

### Longer approaches and deployment inputs

The first simulation used much shorter approaches than standard Ice. It also supplied cumulative destruction and payment information that the Arena actor could not measure. The aligned experiment masks those inputs in both training and deployment and adjusts starting forces from the training archive. Its C++ player rechecks visible strategic targets after choosing an objective. The network still supplies only posture and target advice.

| Aligned run | Updates, imitation + PPO | Time for 434,176 worlds | Standard Ice challenge W / D / L | Transfer challenge W / D / L |
|---|---:|---:|---:|---:|
| [4,096 at once](../runs/gpu-sim/pilot-1798289219174773100/challenge.json) | 6 + 100 | 11.84 s | 292 / 929 / 315 | 296 / 903 / 337 |
| [8,192 at once](../runs/gpu-sim/pilot-1798289786759447100/challenge.json) | 3 + 50 | 11.64 s | 293 / 894 / 349 | 297 / 854 / 385 |

The two schedules use the same total number of worlds and fixed evaluation cases. Batch size changes training trajectories. One short run each cannot establish which schedule is stronger. The larger batch saved 0.20 s and scored fewer points including draws, so 4,096 remains the default. For the longer approaches many games hit the 6,144-frame horizon. Do not compare these scores directly with the shorter task.

The [aligned actor](../runs/field-trials/practice-0-aligned/summary.json) used the 4,096-world model. Withdrawal proposals fell from 593/970 to 387/828, but it again lost 8/8 verified practice games. A proposal may be overridden by the scripted controller. No experimental model was promoted. In the monitor choose **Replays → A/B trials → Practice**, then select `counter`, `gpu` or `aligned`.
