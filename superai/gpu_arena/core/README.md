# CUDA sight projection in VERA

This opt-in experiment changes a private build of the Arena engine. Three existing lists feed CUDA during a full game.

* The frame clear republishes cells whose temporary sight just expired.
* A full plane refresh republishes every cell when tracking is incomplete.
* Restoring cleared cells checks which retained sight sources still cover them. CUDA counts overlapping alternate admissions with two binary searches and a 64-bit comparison.

The kernel returns all eight visibility flags and a write bit. Rust commits the results in their original order, including duplicate indices, ground updates and pending edge notifications. Individual reveal callbacks still run synchronously. The stock checkout, stock binary and player observations stay separate from the experiment.

## Build and check

Run these commands from `superai` in Windows PowerShell with MSVC, the CUDA toolkit and cached Rust dependencies available.

```powershell
.\gpu_arena\core\build.ps1
$release = ".\runtime\gpu-arena-core\target\release"
.\.venv\Scripts\python.exe -B .\gpu_arena\core\check.py "$release\vera_sight.dll"
```

The build takes a Git archive of Arena HEAD, applies the isolated hook, builds offline with three Cargo jobs and tests the CUDA ABI. Keep `vera_sight.dll` beside the private `ra-arena-vera.exe` even for CPU runs. The DLL targets the installed GPU. The synthetic test covers 33,423 comparisons, including source counts above 32-bit totals, signed gap counters, duplicated admissions and partial blocks.

## Replay comparison

Use the private executable with the same local game directory and recorded replay for each run. Confirm the stock verifier also accepts that replay. Set environment variables just for the test process.

| Setting | Behavior |
| --- | --- |
| `SUPERAI_GPU_SIGHT=0` or unset | Run the original CPU loops |
| `SUPERAI_GPU_SIGHT=check` | Compare every returned order bit and flag byte with VERA before writing any result from the batch |
| `SUPERAI_GPU_SIGHT=1` | Use CUDA results directly |
| `SUPERAI_GPU_SIGHT_MIN=N` | Keep batches below N entries on the CPU. Defaults to 1 |

The first launch of each phase and an aggregate line appear on stderr. Confirm nonzero cell counts in the aggregate. A failure or mismatch stops the run. The `cuda_roundtrip_ns` counter measures synchronous calls including first-use costs, transfers and kernel execution. `pack_ns` covers request packing and result allocation. Check mode also pays for CPU comparisons outside those counters.

For throughput, alternate CPU and CUDA runs on identical full replays after warm-up. Compare terminal results and total wall time. Small lists can cost more to transfer than to process locally. This prototype offloads part of sight processing. It does not move the rest of VERA or a batch of independent matches onto one GPU.
