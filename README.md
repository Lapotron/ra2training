# RA2 training

Train an Iraq player for Yuri’s Revenge on Windows x64. The [C++ player](superai/agent/main.cpp)
executes commands from player-visible observations. [RA Arena](https://github.com/kwadraten/ra-arena)
runs the games on CPU. PyTorch can train the 7,847,173-parameter recurrent policy on CUDA.
The [GPU simulator](superai/gpu_sim/README.md) is a separate tactical experiment.

## Install on a Windows training machine

Install Git. Use Visual Studio with Desktop development with C++ and the Windows SDK,
or add `-InstallMSVC` to the setup command below to install missing build tools.
For CUDA, install a compatible NVIDIA driver. Allow space for build
artifacts and keep at least 21 GiB free for the trainer after setup. You need your own
installed copy of Red Alert 2 and Yuri’s Revenge. Keep the game files outside the clone.

In **Command Prompt**, choose an empty destination and replace the example game path.

```bat
git clone --recurse-submodules https://github.com/Lapotron/ra2training.git C:\ra2training
cd /d C:\ra2training\superai
powershell -NoProfile -ExecutionPolicy RemoteSigned -File .\setup.ps1 -GameDir "D:\Games\Yuri" -Ice -Headless -InstallTools
.venv\Scripts\python.exe ice_start.py --device cuda --check
```

Setup searches the current PATH and the usual Windows user folders for Rustup and uv.
With `-InstallTools`, it downloads missing tools from the Rust and Astral releases,
checks their SHA-256 hashes, installs Rustup for the current user and places a
portable uv under `superai\runtime\tools`. The PATH changes apply only to setup and
its child processes. Omit the switch to require existing tools.

Setup loads the x64 Visual Studio environment before Cargo starts. If the compiler,
linker or SDK libraries are missing, `-InstallMSVC` downloads the Microsoft-signed
Visual Studio 2022 Build Tools installer and requests administrator approval for
the C++ workload and recommended components. It can also add the workload to
existing 2022 Build Tools. If Windows requires a restart, restart and run setup
again. After an interrupted build you can reuse the same checkout and game files.

If you already cloned this repository, run `git submodule update --init --recursive`
at the repository root. The two pinned checkouts are RA Arena and
[VERA20K](https://github.com/YuriPlanet/vera20k). Setup uses .NET, Rust, Python 3.12
and the [pinned Python packages](superai/requirements.txt). Omit `-Headless` to build the
[replay viewer](superai/viewer/README.md) too. Use `--device cpu` for a CPU check.

The check runs one 512-frame game on standard Ice, verifies the replay and compares
the C++ policy output with PyTorch. It does not update the model.

## Play against the Iraq model in VERA20K

After setup with `-Ice`, close any running VERA20K game or replay window.
Double-click `superai\Fight-Ice.cmd` or run it in CMD from the `superai` folder.
The first launch builds a separate offline client under `runtime\challenge`
using the pinned sources and checks the player files. The installed game
and its settings stay unchanged. No training or Hugging Face login is needed.

```bat
Fight-Ice.cmd
```

You play Iraq against the v0047 Iraq model on Heck Freezes Over. The match
starts immediately with $10,000, full tech, superweapons, short game and no
crates. The AI receives its own shrouded Arena observations every 16 frames.
Human matches have **no frame limit** by default. Use `Fight-Ice.cmd --timed`
to opt into a 60,000-frame draw. Use `Fight-Ice.cmd --side 0 --reverse` to play
America and swap starts, or `Fight-Ice.cmd --help` to list countries and options.
To challenge the last complete tactical round on the training PC, use
`Fight-Ice.cmd --latest`. Use `--latest v0047` for the separate v0047 training
league, or `--pool` for a network already synced to a contributor.

### Continue a challenge that reached the time limit

Double-click `superai\Resume-Ice.cmd` to continue the most recent timed draw.
To choose an older game, run `Fight-Ice.cmd --resume MATCH` from `superai`.
Replace `MATCH` with the folder name under `runs\challenges` or its full quoted path.
Keep the original result, map, spawn settings, replay and model files.

The game opens a normal window and shows recovery progress in the title bar.
The opening position stays still while the controller observes the recorded
battle again to rebuild its memory. The engine checks the simulation hashes
and verifies the forced exit on a copy. When the progress indicator clears,
you control your original side just before that exit. Play continues without
a time limit in a new folder. The original draw stays in the match history.
Recovery requires an intact timed challenge replay with a recorded pre-exit
hash. It cannot recover a crash or a normal defeat.

The game saves the replay, result and controller log in
`runs\challenges\<match>\`. You can run an invisible 1,024-frame test using
`Fight-Ice.cmd --smoke 1024 --speed 0`. To check window presentation after
recovery, run
`Fight-Ice.cmd --resume last-draw --smoke 512 --display-test`. This opens a
visible test window, captures a frame of the game and exits automatically.
Test files stay under `runtime\challenge`.

## Start remote Ice self-play and the dashboard

### Contribute games over a private ZeroTier network

See [Run a private training pool](superai/POOL.md) for setup and recovery.
One CUDA machine owns the 8M checkpoint. Other Windows PCs fetch the current
and historical networks and simulate self-play. The coordinator checks each
returned game and updates only after the entire 32-game round passes.
The training dashboard shows contributions per PC. On a contributor, use
`Fight-Ice.cmd --pool` to play the last network synced to that computer.

### Try the tactical player on a separate branch

After the current trainer exits, run `Train-Tactics.cmd --workers 32 --minutes 480` in
`superai`. This starts or resumes **Ice Tactical Self-play 8M** without CPU calibration.
The first run inherits the latest verified local round of `ice-remote-v0047`, or the
published v0047 checkpoint if that league has no rounds. The old league stays intact.
See [the Ice tactics study](superai/TACTICS.md) for the measured learning rate,
infantry drills, paired Brutal tests, replay launcher and limitations.

### Start from the published v0047 checkpoint

In an existing Git installation with CUDA, stop any active trainer at a
round boundary. Run this in Command Prompt from the `superai` directory.

```bat
git pull --ff-only origin main && Start-Checkpoint.cmd --from v0047 --workers 32 --minutes 480
```

The launcher downloads and verifies the [v0047 release](https://huggingface.co/azuss2/ra2-ice-8m/tree/97301fb1bb3fed7d20a32a0a0a73891ec9c70295)
without requiring a token. It checks the 8M player against a short verified
game, opens a new dashboard on an available local port and uses the Intel
tuner described below. Select **Ice Remote Self-play 8M (v0047)**. The first
local checkpoint is v0000 with the published weights and all 1,044 inherited
optimizer updates. Opponent history and Elo start fresh. Repeating the command
resumes `runs\ice-remote-v0047` without changing any earlier league.

On the dashboard's **Training** tab, select the run and click **Pause training**.
The current round finishes and saves before the next round can start.
Use **Cancel pause** while waiting or **Resume training** once paused. Leave the
trainer window open. The original session deadline still applies and the trainer
keeps its GPU allocation. An older trainer already running during the update
will save and exit instead. The button explains this before you click.

To exit after the current round from CMD, run
`type nul > runs\ice-remote-v0047\STOP`. After the trainer exits, remove its
`STOP` file before relaunching. To upload this league's checkpoints
separately, use `Sync-Checkpoints.cmd --run ice-remote-v0047` in another window.

New training games draw at 60,000 frames. Older 50,000-frame games retain their original results.

### Speed up full replay checks on this PC

After at least one completed local self-play round, let the trainer **exit** at a
checkpoint. A paused process still holds the campaign lock. In CMD run the following
from `superai` once, with the game installation and build tools from setup.

```bat
git pull --ff-only origin main && Optimize-Verification.cmd
```

This builds a CPU-specific, verification-only Arena executable in
`runtime\replay-accelerator`. The first build can take several minutes. It tests
eight complete local replays across the latest round's range of game lengths.
Use `--games 32` to time a whole round, or `--run ice-remote-v0047` to specify
the archive when several leagues exist. The trial runs three verifiers twice
in opposite order. All must reject a changed frame at the same tick and agree
on the original results and frame counts. A candidate must beat stock on each
pass and improve median throughput by at least 5%.

Resume with your usual `Train-Tactics.cmd` or `Start-Checkpoint.cmd` command.
The selected verifier applies only to self-play with matching build, CPU and
Rayon settings. Its startup message reports the local test result. If a check
fails the trainer retries with Arena within the remaining time budget and
switches to stock. To force stock for the current CMD session, run
`set ICE_VERIFY_STOCK=1`. Clear the override with `set ICE_VERIFY_STOCK=`.
The monitor shows elapsed verification time and the last batch's engines and
timing. Live matches and independent strength evaluations still use stock Arena.

The eight-replay trial covered 215,655 frames per pass.
Stock took 48.84 seconds at the median. Caching unchanged shroud records and
running the two digest branches in parallel took 39.86 seconds. This was a
22.5% increase in **verification throughput**. The benefit to total training
time depends on simulation, queueing and how long the slowest game takes.
A separate 59,862-frame victory and 60,000-frame draw matched stock verification.
A synthetic two-grid CUDA test took 1.82 ms with
sparse changes versus 0.11 ms on the cached CPU path. That
microbenchmark only covers one part of verification. CUDA stays on learning.
See [the Ice experiments](superai/TACTICS.md) for the learning studies.

### Continue the v0036 league

After setup with `-Ice`, run this in Command Prompt in the remote PC's `superai` folder.
If the previous v0030 self-play trainer is running, first run
`type nul > runs\ice-remote\STOP` from this folder in another Command Prompt.
Wait for it to exit and close the old monitor console before updating.

```bat
Start-SelfPlay.cmd --workers 32 --minutes 480
```

The launcher verifies or downloads the [published v0036 model and opening book](https://huggingface.co/azuss2/ra2-ice-8m/tree/c4f34ecc34fb803b9e55205aa64640f78f3c85a6).
On the first run it checks CUDA and the game installation before starting a new
league at v0000 with the published weights and optimizer. It opens the
[dashboard](http://127.0.0.1:8766/#training) on that machine. Select **Ice Remote
Self-play 8M (v0036)**. Keep the PC awake and leave both windows open. Use `Monitor.cmd`
alone to reopen the dashboard. Headless builds support monitoring. Replay playback
requires building the viewer.

Only Iraq learns. Each round contains 32 verified games on standard Ice with
shroud, full tech, superweapons and a 60,000-frame limit. Round one uses 32
current-policy mirrors with independent sampling. Subsequent rounds use 16
mirrors plus 16 games against frozen checkpoints playing eight other countries.
Each historical opponent plays both starts on one seed. Both current seats
contribute to PPO in mirrors. Frozen seats never contribute training targets.
Elo uses the completed historical pairs starting in round two. These ratings
are local to this league and do not measure win rates against Brutal.

Self-play defaults to 32 workers. Use `--workers` to select 1 to 32.
Each invocation allows up to eight hours or 128 rounds.
Game simulation runs on the CPU and the learner uses CUDA. Keep at least 21 GiB
free for checkpoints and replays. For a graceful stop in another Command Prompt
in the same directory, run `type nul > runs\ice-remote-v0036\STOP`. After the trainer
exits, remove that file and rerun the launcher to resume from the last committed
round. Only complete rounds update the model. Keep the same installation path,
actor, training code and game assets. Remote checkpoints stay in
`runs\ice-remote-v0036` on that PC. Any earlier v0030 league stays in `runs\ice-remote`.
The two histories are independent. Uploading is opt-in.

### Tune simulation for an Intel Windows PC

For the Git v0036 league, run this in Command Prompt from the same `superai`
folder. If a trainer is active, let it finish first. To pause after its current
round, run `type nul > runs\ice-remote-v0036\STOP`, wait for the trainer to
exit, then run `del runs\ice-remote-v0036\STOP`.

```bat
git pull --ff-only origin main && Start-Intel.cmd --workers 32 --minutes 480
```

This resumes the same checkpoint and optimizer. The worker count is a ceiling.
Each learning round still uses all 32 games. Windows chooses core placement.
The launcher reads the available logical CPUs, physical cores and performance
classes. On a hybrid CPU it can compare 8, 16, 24 and 32 concurrent
games with different sizes of the per-game Rayon thread pool.

The first start shows **Calibrating CPU** in the monitor. Each profile uses the
same 32 short Ice fixtures (1,536 to 4,096 frames each) in temporary folders.
Timing includes simulation and independent replay verification. Calibration
counts toward the session time and contributes no training examples or Elo.
The tuner checks final states, replay bytes and recorded policy trajectories.
It switches only if a candidate beats the original throughput by at least 5%
twice, with the confirmation measured in reverse order. With queued games it
uses recent match lengths to start likely long games earlier. The learner
still receives each batch in the original fixture order.

The console and `runtime\ice-intel.json` report the timing and selection.
Later starts reuse the result for the same CPU, affinity, worker ceiling and
software fingerprint. Delete that report while stopped to retest. Compare the
monitor's **Last batch** collection times and frames per second over several
full rounds to check sustained performance. You can switch back to
`Start-SelfPlay.cmd` at any checkpoint.

## Sync completed remote checkpoints to Hugging Face

Start a separate Command Prompt in the remote PC's `superai` folder. Leave the
trainer running. For the Git installation use

```bat
git pull --ff-only origin main && Sync-Checkpoints.cmd --run ice-remote-v0036
```

For the standalone v0041 ZIP, extract the [checkpoint sync add-on](https://huggingface.co/azuss2/ra2-ice-8m/resolve/main/remote/Checkpoint-Sync.zip)
beside `Train.cmd`. From the extracted `superai` folder, run
`Sync-Checkpoints.cmd --run ice-remote-v0041`. The older v0030 installation uses
`--run ice-remote`. The watcher can auto-select a single league when you omit
`--run`. Its first start uses uv to install the Hub client separately from PyTorch.

The destination is **public**. Use a [fine-grained Hugging Face token](https://huggingface.co/settings/tokens)
with write access to [azuss2/ra2-ice-8m](https://huggingface.co/azuss2/ra2-ice-8m).
The watcher uses `HF_TOKEN` or a saved Hugging Face login. Otherwise, enter the token
at the hidden prompt on the training PC. The prompt keeps it in memory for that
session. Use `--prompt` to override an existing login. Keep tokens out of commands,
chat, source files and the shared folder.

* The first upload is the latest committed PPO round. With only v0000 the watcher
  waits for round one. It checks locally every 20 seconds and catches up on later
  rounds in order, including after a restart. Keep the watcher window open.
* Each upload puts `ice-8m.pt` (weights, optimizer and RNG), `ice-8m.book` and
  `checkpoint.json` under `remote/<league>/<run-id>/vNNNN/` and updates the run's
  `latest.json` in the same commit. The watcher prints the verified URL. Each round
  adds about 94 MB. The root model and other runs are left alone.
* Keep `.hf-sync.json` in the league folder. It records the random run ID and
  last confirmed upload. Ctrl+C in the sync window stops only the watcher. Run
  the same command again to resume. Network retries do not block training.
* Use `--dry-run` to check the latest round locally without credentials or an upload,
  or `--once` to publish pending rounds and exit.

These files can initialize a new training run. Exact league resumption still needs
the original run directory, opponents, early observations and matching binaries.
Sync excludes raw journals, machine paths, game assets and replays.

## Train against native Brutal instead

After setup with `-Ice`, run this in Command Prompt from the `superai` directory.

```bat
Start-Ice.cmd
```

On the first run, the launcher reuses or downloads the [v0036 checkpoint and
opening book](https://huggingface.co/azuss2/ra2-ice-8m/tree/c4f34ecc34fb803b9e55205aa64640f78f3c85a6),
checks both SHA-256 hashes and tests the model on CUDA. It opens the
[training dashboard](http://127.0.0.1:8766/#training) in a separate process
and starts **Ice vs Brutal 8M**. Keep the trainer and monitor windows open.
The dashboard also works with a headless setup. Watching a replay requires the viewer.

The default budget is 14 simultaneous games, up to 128 rounds or eight hours.
For a shorter run use `Start-Ice.cmd --workers 4 --rounds 1 --minutes 90`.
Rerunning the launcher resumes the saved standalone league in
`runs\local-ice\league`. This includes runs previously started from scratch in that
folder. It never replaces an existing league with the published model.
If training is already running, use `Monitor.cmd` alone. For a custom trainer
output such as `--out runs\from-v0036`, start a separate dashboard with
`.venv\Scripts\python.exe monitor.py --open --local-out runs\from-v0036 --port 8767`.

## Train on standard Ice from scratch

Run these commands from the **superai** directory. Start with a single round.

```bat
.venv\Scripts\python.exe ice_start.py --device cuda --workers 4 --rounds 1 --minutes 90
```

The [standalone trainer](superai/ice_start.py) starts with fresh weights and scripted
openings. Each 14-game PPO round uses native Brutal opponents from all three factions,
both starting positions, shroud, full tech and superweapons. The frame limit is 60,000.
Game results appear in the console. Inspect `runs\local-ice\league\live.json` for progress
and `state.json` for completed rounds. A partial batch never updates the model.

Resume the same run for up to eight hours. Choose 1–32 workers to suit the available CPU
and RAM. The GPU handles learning while the CPU usually determines collection speed.

```bat
.venv\Scripts\python.exe ice_start.py --device cuda --resume --workers 8 --rounds 128 --minutes 480
```

For a graceful stop, create an empty `STOP` file in the league folder. Wait for the
trainer to exit and remove that file before resuming. Keep the same seed, actor,
game files and engine. Use a new `--out` path for a separate run.

## Continue from private training data

* **Start a new experiment from an 8M player.** Copy a trusted matching pair of
  `.pt` and `.book` files to a private directory on the training computer. Pass
  `--init "D:\Private\v0001.pt" --out runs\my-branch` on the first invocation.
  Use the actual filename. This copies the network, optimizer, RNG state and opening
  book. It starts a separate history against Brutal. Resume with the same `--out`
  and `--resume`, omitting `--init`.
* **Move an existing paired league.** This requires its frozen opponents, replay
  evidence and exact pinned binaries. On the original machine run
  `superai\Refresh-Transfer.cmd` after a committed round. Follow the
  [private Windows transfer instructions](superai/windows/README.txt) to install
  in a separate empty folder. The paired and experimental map leagues, Elo dashboard
  and archived replays use that history. The public clone contains no trained
  checkpoints, game archives or replay recordings.

## Tests

From the configured `superai` directory, run the following suite. It includes
two synthetic training rounds to exercise checkpointing and resume. Some other
research tests depend on local campaign artifacts.

```bat
.venv\Scripts\python.exe -B -m unittest test_ice8 test_ice_only test_map_memory test_ice_elo test_remote_pack
```

The two engine projects retain their own licenses. The monitor includes
[Bootstrap](superai/web/vendor/bootstrap-LICENSE) and
[Chart.js](superai/web/vendor/chartjs-LICENSE.md).
