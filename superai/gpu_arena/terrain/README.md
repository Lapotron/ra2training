# Arena pathfinding connectivity on CUDA

This optional DLL projects one or more **undirected VERA base-zone graphs** through the 13 movement-zone rows. The output is every raw zone ID in the original order. Its stock counterpart is the loop over MovementZone::all_ground in ra-arena/third_party/vera20k/src/sim/pathfinding/zone_build.rs inside rebuild_base_zone_topology. Each row calls src/map/zone_build.rs::rebuild_zone_ids_for_passability.

The CPU still builds the retained cells, base clusters and adjacency, including active bridge edges. Pass the adjacency **after** the bridge registration. The terrain graph rebuild happens intermittently. This API does not run A*, move units, decide dynamic occupancy or change the stock game executable.

## Build and check locally

From the superai directory in PowerShell, with the stock Arena release dependencies already built, use the following commands. The CUDA build targets the local GPU. All binaries and logs go under runtime/gpu-arena-terrain.

~~~powershell
.\gpu_arena\terrain\build.ps1
Push-Location .\runtime\gpu-arena-terrain
try {
    .\test.exe | Tee-Object -FilePath result.csv
    if ($LASTEXITCODE) { throw "Parity failed" }
} finally { Pop-Location }
~~~

The Rust program links the local arena_terrain.lib import library and uses arena_terrain.dll. The -Probe switch only builds and runs the stock Rust map reader. -DllOnly builds the DLL and its import library. -TestOnly relinks the Rust test against an existing DLL. There are no matches or external dependencies to download.

The fixture loader checks the prebuilt VERA core library digest, then uses VERA AssetManager and installed maps, the map theater, terrain rules, overlay registry, eager resolved terrain, stock movement_class_for_cell, rebuild_node_indices and node_movement_classes. These are real terrain-derived base graphs before runtime bridge registration and mutations. They are not captured in-progress match snapshots. Each synthetic test supplies graph edges directly to exercise the same projection, including bridge-like cross-links.

## Contract and fallback

The C ABI is in terrain.h and the Rust 2024 wrapper is terrain.rs. Link with the supplied import library and keep its matching DLL next to the executable. Use only a trusted local build. A program that must start without a GPU or DLL should load the verified DLL by full path at runtime and retain its CPU path on load failure.

1. Use the same device and thread for creation, execution and destruction. Allocate a Context once with capacities for jobs, nodes and undirected edges. Reuse a Batch with clear() and push_native() for each VERA adjacency. Classes and adjacency include sentinel slot zero. All remaining classes are the reduced ZoneType, not TMP land. Each node ID is local to its graph.
2. Use stock raw_zone_invalid for each graph. It is 65535 on ordinary maps and 4294967295 on extended maps. Each graph supports at most 8192 nodes including the sentinel. A batch supports at most 65535 graphs.
3. Provide a mutable u32 buffer of at least Batch::required() entries. Context::run validates the input, copies it, runs the projection and synchronizes before publishing results. Batch::row indexes a native row for a particular graph. Fall back to the stock CPU implementation on any error. A shape change rebuilds the CUDA Graph.
4. az_v1_launch is reserved for callers already holding validated buffers on the GPU and maintaining correct stream order. It has no host transfer or synchronization. The host API checks local endpoints, capacities, offsets, sentinel values and class ranges. Only undirected graphs are supported. VERA BaseEdgeBuckets::into_adjacency creates those explicitly.

Each CUDA block handles a graph and a movement row. Nonpassable nodes are excluded. Atomic parent changes always point toward smaller IDs. Thus the final representative is the smallest reachable passable ID. The CPU visits unlabelled seeds in increasing ID order, so a prefix count of representatives gives exactly the CPU labels starting at 2, with blocked nodes assigned 1 and node zero set to its stock sentinel. No approximations or floating-point operations enter this calculation.

## Local measurements

**Keep single-host rebuilds on the CPU.** Larger synchronized batches are worth testing if the engine already has those graphs available together. The current Arena hosts build graphs in different processes and rebuild at different times. The existing game also dispatches the 13 CPU rows to a worker pool. This test measures the exact CPU BFS serially, so these timings cannot establish full-match acceleration.

Each entry below is the median of three run medians, in microseconds per batch under shared load. After four warmups per shape, 51 iterations rotate the four methods. Prepacked includes validation, pinned staging, transfers in both directions and synchronization. With packing also scans the native adjacency, converting symmetric neighbors to one edge per undirected pair. Resident measures 32 consecutive launches on the same device data with one synchronization and excludes readback. Each run compares all resulting labels with stock Rust.

| Workload | Graphs | Rust BFS | CUDA prepacked | CUDA with packing | CUDA resident |
|---|---:|---:|---:|---:|---:|
| Ice | 1 | 13.1 | 82.2 | 88.8 | 13.8 |
| Ice | 8 | 68.2 | 86.2 | 99.3 | 13.8 |
| Ice | 32 | 246.9 | 180.5 | 166.8 | 14.5 |
| Ice | 42 | 301.6 | 181.8 | 170.9 | 14.0 |
| Mixed | 8 | 55.3 | 78.7 | 81.0 | 10.9 |
| Mixed | 32 | 186.3 | 104.2 | 106.4 | 10.7 |
| Mixed | 42 | 228.4 | 109.3 | 107.4 | 10.2 |

The first prepacked call after a changed graph shape takes longer. It included capture and took 301.8 μs on 42 Ice graphs. The one-graph case reused the last parity test shape. Separate sample timings can invert the two host measurements under contention. In particular, packing always performs extra work. No timings include game startup, original graph extraction, synchronization across hosts, host-to-host copying, context creation or integration into downstream zone maps.

The mixed batches cycle Ice, Piece of Dune, Hail Mary and Tour of Egypt. Their non-dummy node/edge counts were 70/102, 35/39, 36/42 and 36/57. Ice has 8 ground and 62 impassable nodes in this static fixture. The harness also generated graphs of 1–8192 nodes including dummy nodes, self-edges, duplicate edges and all eight movement classes, tested both sentinel conventions, rejected malformed host input, and changed classes without changing graph dimensions. Three runs each checked 807,105 raw IDs on both the transferred and resident paths before timing. All comparisons passed.

The saved measurements are in runtime/gpu-arena-terrain/result.csv, second.csv, third.csv and median.csv. The tested DLL SHA-256 is 6b5de1503811bffc6752623e2818922ee0f8c55fb2265f03924b36e9ef823f21. Rebuilding locally may change the binary digest.
