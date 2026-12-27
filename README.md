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

## Train on standard Ice

Run these commands from the **superai** directory. Start with a single round.

```bat
.venv\Scripts\python.exe ice_start.py --device cuda --workers 4 --rounds 1 --minutes 90
```

The [standalone trainer](superai/ice_start.py) starts with fresh weights and scripted
openings. Each 14-game PPO round uses native Brutal opponents from all three factions,
both starting positions, shroud, full tech and superweapons. The frame limit is 50,000.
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
