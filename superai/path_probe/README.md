# Ice replay path measurements

From the `superai` directory, run this command when the Arena working tree is clean and no viewer build is running.

```powershell
.venv\Scripts\python.exe -B path_probe\measure.py --seed 20000034
.venv\Scripts\python.exe -B path_probe\measure.py --phases --seed 20000034
```

The script selects one previously verified standard Ice training game against native Brutal, checks its replay digest, and builds a temporary Cargo example against Arena's own patched VERA20K. The example source is removed after the build. The live match executable stays in place. Playback shares the training worker limit and runs without rendering, bot decisions, or new matches. The script publishes `runtime/path-profile.json` only after checking the frame hashes, final result, and source fingerprints.

## Reading the numbers

The second command also records the native frame profiler in `runtime/frame-detail-20000034.json` with four Rayon threads. It uses a private Cargo target at `runtime/path-probe-target` because the extra profiling feature builds a different copy of the engine libraries. Allow extra time and disk space for the first build.

`native.ms_per_frame` reports the top-level stages. Within the committed-state check, `native.state_ms_per_frame` contains overlapping wall times for parallel subtasks. Do not add those times. The fog branch also prepares navigation history. `native.unit_ms_per_frame` subdivides unit AI. The profiler covers the simulation itself and excludes encoding player views, bot responses and process startup.

- `wall_ms` measures replay advancement and sampling. Loading and final verification are excluded. This differs from the end-to-end cost of a new game, which includes rendering each player's observation, transport and decisions.
- `path_ms` sums VERA's latest path pass duration once per simulated frame. The engine finishes an empty pass on idle frames. `active_path_ms` includes only passes that searched at least one registration. Some actor preparation and target scans overlap this timer. Serial path searches elsewhere in the engine are outside it.
- The profiler checks the duration window against the engine's rolling mean. The window holds 64 samples, so a full window alone cannot indicate a new pass. Repeated terminal score ticks still undergo hash verification and are excluded from frame statistics.
- `mean_searches` and `p95_searches` measure searched registrations per frame. `mean_steps` and `p95_steps` measure total expanded cells per frame. The `active_` forms exclude frames with zero searches. Percentiles use nearest rank.

Treat the observed fraction as an inclusive timing diagnostic for one replay under current machine load. Estimating a GPU benefit also requires device transfer, synchronization and determinism measurements on representative workloads.
