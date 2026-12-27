"""Benchmark batched ore distance fields from verified, player-visible training observations."""

import ctypes as c
import json
from statistics import median
from time import perf_counter_ns

import numpy as np

import arena
from duel import digest, write
from sim_bench import original

LIB = arena.RUNTIME / "ore_paths.dll"
UNREACHABLE = 1 << 26


def encode(x):
    """Encode weighted traversals, not engine terrain or native passability."""
    planes = x[:, 544:4640].reshape(-1, 4, 32, 32)
    enemy, ore, survey = planes[:, 1], planes[:, 2], planes[:, 3]
    # Same scale as the neural policy. Contact influence extends a coarse cell
    # past each sighting. Absent terrain samples incur an uncertainty penalty.
    pad = np.pad(enemy, ((0, 0), (1, 1), (1, 1)))
    nearby = np.maximum.reduce(
        [pad[:, i : i + 32, j : j + 32] for i in range(3) for j in range(3)]
    )
    cost = 10 + 8 * (survey == 0) + np.rint(24 * enemy + 12 * nearby)
    return np.ascontiguousarray(
        cost.astype(np.uint8) | ((ore > 0).astype(np.uint8) << 7)
    )


class Buffers(c.Structure):
    _fields_ = [("src", c.c_void_p), ("dst", c.c_void_p), ("capacity", c.c_int)]


def checked(status):
    if status:
        raise RuntimeError(status.decode())


class Paths:
    def __init__(self, capacity):
        if not 1 <= capacity <= 32768:
            raise ValueError("capacity")
        self.lib = c.CDLL(str(LIB))
        self.mem = Buffers()
        ptr = c.POINTER(Buffers)
        src = np.ctypeslib.ndpointer(np.uint8, ndim=3, flags="C_CONTIGUOUS")
        dst = np.ctypeslib.ndpointer(np.int32, ndim=3, flags="C_CONTIGUOUS,WRITEABLE")
        for f, args in (
            ("create_buffers", [ptr, c.c_int]),
            ("free_buffers", [ptr]),
            ("gpu_paths", [ptr, src, dst, c.c_int]),
            ("cpu_paths", [src, dst, c.c_int, c.c_int]),
        ):
            fn = getattr(self.lib, f)
            fn.argtypes = args
            fn.restype = None if f == "cpu_paths" else c.c_char_p

        try:
            checked(self.lib.create_buffers(self.mem, capacity))
        except Exception:
            self.lib.free_buffers(self.mem)
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        checked(self.lib.free_buffers(self.mem))

    def call(self, src, dst, gpu, workers=1):
        if (
            src.shape != dst.shape
            or src.shape[1:] != (32, 32)
            or not 1 <= len(src) <= self.mem.capacity
            or not 1 <= workers <= 8
            or np.shares_memory(src, dst)
        ):
            raise ValueError("invalid map buffers or worker count")
        if gpu:
            checked(self.lib.gpu_paths(self.mem, src, dst, len(src)))
        else:
            self.lib.cpu_paths(src, dst, len(src), workers)


def sample():
    import learn_v2

    pieces = []
    sources = []
    for seed in (20000290, 20000323, 20000165, 20000161, 20000320, 20000324):
        path, r = original(seed)
        if r["map"] != "ice" or r["round"] > 10 or not r["nativeBrutalVerified"]:
            raise ValueError("Expected Ice training fixture")
        x = learn_v2.read(path / "steps.dat", r["score"])["x"]
        pieces.append(encode(x))
        sources.append(dict(seed=seed, trajectory=r["trajectory"], observations=len(x)))
    maps = np.concatenate(pieces)
    return np.random.default_rng(71).permutation(maps), sources


def benchmark(data, sources, reps=21):
    rows = []
    with Paths(len(data)) as solver:
        expected = np.empty(data.shape, np.int32)
        actual = np.empty_like(expected)
        solver.call(data, expected, False, 4)
        solver.call(data, actual, True)
        np.testing.assert_array_equal(actual, expected)
        for n in (1, 8, 64, 512):
            if n > len(data):
                continue
            x, out = data[:n], actual[:n]
            times = {"cpu_one": [], "cpu_pool": [], "cuda_with_copies": []}
            for rep in range(reps + 4):
                for name in list(times)[:: 1 if rep % 2 else -1]:
                    use_gpu = name == "cuda_with_copies"
                    workers = min(8, n) if name == "cpu_pool" else 1
                    start = perf_counter_ns()
                    solver.call(x, out, use_gpu, workers)
                    took = (perf_counter_ns() - start) / 1000
                    if rep >= 4:
                        times[name].append(took)
                    np.testing.assert_array_equal(out, expected[:n])
            us = {k: round(median(v), 2) for k, v in times.items()}
            rows.append(
                dict(
                    batch=n,
                    us=us,
                    speedup_vs_pool=round(us["cpu_pool"] / us["cuda_with_copies"], 3),
                )
            )
    return dict(
        scope="32x32 ore fields only. Includes CPU/GPU input and output copies. Excludes setup, encoding, game and disk access.",
        sources=sources,
        matched_cells=data.size,
        dll=digest(LIB),
        reps=reps,
        rows=rows,
    )


if __name__ == "__main__":
    r = benchmark(*sample())
    write(arena.RUNTIME / "ore-paths.json", r)
    print(json.dumps(r, indent=2))
