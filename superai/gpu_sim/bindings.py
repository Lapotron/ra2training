"""Tensor interface for the local skirmish simulator. No live Arena bindings."""

import ctypes as c
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCES = (
    "core.cuh",
    "arena.cuh",
    "rules.cuh",
    "combat.cuh",
    "economy.cuh",
    "device.cu",
    "build.ps1",
    "oracle.json",
)
SLOTS, PATCHES, WORDS = 16, 12, 341
TYPES = (
    "EMPTY",
    "HARV",
    "HTNK",
    "E2",
    "MTNK",
    "LTNK",
    "APOC",
    "NAREFN",
    "NAWEAP",
    "NACNST",
)
HEADS = (5, 3, 3, 3)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return {name: digest(HERE / name) for name in SOURCES}


def directory():
    key = hashlib.sha256(json.dumps(sources(), sort_keys=True).encode()).hexdigest()
    return ROOT / "runtime" / "gpu-sim" / key[:16]


def seal():
    root = directory()
    if Path.cwd() != root:
        raise ValueError("Source changed during build")
    (root / "build.json").write_text(
        json.dumps(dict(files=sources(), dll=digest(root / "battles.dll")), indent=2)
    )


class Simulator:
    """Simulate independent arenas without transferring intermediates to the host."""

    def __init__(self, device="cuda", workers=8, local=True):
        import torch

        self.device = torch.device(device)
        if self.device.type not in ("cuda", "cpu") or not 1 <= workers <= 8:
            raise ValueError("Invalid simulator backend")
        if self.device.type == "cuda":
            self.device = torch.empty(0, device=self.device).device
        self.mode = (2 if local else 1) if self.device.type == "cuda" else 0
        self.workers = workers
        root = directory()
        self.build = json.loads((root / "build.json").read_bytes())
        if self.build != {"files": sources(), "dll": digest(root / "battles.dll")}:
            raise ValueError("Changed simulation build")
        self.dll = c.CDLL(str(root / "battles.dll"))
        p, i = c.c_void_p, c.c_int
        self.dll.runStep.argtypes = [p, p, p, i, i, i, i, p]
        self.dll.rulesProbe.argtypes = [p, p, i, i, p]
        self.dll.runStep.restype = self.dll.rulesProbe.restype = c.c_char_p

    def launch(self, fn, *args):
        import torch

        if self.mode:
            with torch.cuda.device(self.device):
                error = fn(*args, torch.cuda.current_stream(self.device).cuda_stream)
        else:
            error = fn(*args, None)
        if error:
            raise RuntimeError(error.decode())

    def prepare(self, source):
        """Validate fresh host starts once. step() then works on trusted buffers."""
        import torch

        if (
            source.device.type != "cpu"
            or source.dtype != torch.int32
            or source.ndim != 2
            or source.shape[1] != WORDS
            or not 1 <= len(source) <= 65536
        ):
            raise ValueError("Expected a host batch of int32 worlds")
        w = source.numpy()
        side = w[:, 4:292].reshape(-1, 144)
        unit = side[:, 16:].reshape(-1, 8)
        patches = w[:, 292:340].reshape(-1, 4)

        def check(x, lower, upper):
            if x.min() < lower or x.max() > upper:
                raise ValueError("Invalid initial world field")

        check(w[:, :2], 0, 0)
        check(w[:, 3], 16, 60000)
        check(w[:, 340], 0, 3)
        check(side[:, 0], 0, 100000)
        check(side[:, 1:8], 0, 0)
        check(side[:, 8:12], 0, 61440)
        check(side[:, 12:16], 0, 0)
        check(unit[:, 0], 0, 9)
        check(unit[:, 1], 0, 1000)
        check(unit[:, 2:4], 0, 61440)
        check(unit[:, 4], 0, 256)
        check(unit[:, 5], 0, 40)
        check(unit[:, 6], -1, 11)
        check(unit[:, 7], -15, 256)
        check(patches[:, :2], 0, 61440)
        check(patches[:, 2], 0, 10000)
        check(patches[:, 3], 0, 1)
        return source.to(
            device=self.device, copy=True, memory_format=torch.contiguous_format
        )

    def step(self, state, commands, ticks=8, out=None):
        import torch

        n = len(state)
        if not 1 <= n <= 65536 or type(ticks) is not int or not 0 <= ticks <= 32:
            raise ValueError("Invalid number of worlds or steps")
        if out is None:
            out = torch.empty((n, 2, 48), dtype=torch.int32, device=self.device)
        spans = []
        for a, shape in [(state, (n, WORDS)), (commands, (n, 2, 4)), (out, (n, 2, 48))]:
            if (
                a.shape != shape
                or a.device != self.device
                or a.dtype != torch.int32
                or not a.is_contiguous()
                or a.is_neg()
            ):
                raise ValueError(
                    f"Expected a contiguous int32 {shape} tensor on {self.device}"
                )
            begin = a.data_ptr()
            end = begin + a.numel() * 4
            if any(b < end and begin < e for b, e in spans):
                raise ValueError("Buffers overlap")
            spans.append((begin, end))
            if self.mode:
                a.record_stream(torch.cuda.current_stream(self.device))
        self.launch(
            self.dll.runStep,
            state.data_ptr(),
            commands.data_ptr(),
            out.data_ptr(),
            n,
            ticks,
            self.mode,
            self.workers,
        )
        return out

    def check_rules(self):
        import torch

        ref = json.loads((HERE / "oracle.json").read_bytes())
        probes, targets = [], []
        hits = ranges = 0
        for type_id, key in enumerate(TYPES[1:], 1):
            u = ref["units"][key]
            checks = u["in_range"]
            for k, other in enumerate(TYPES[1:], 1):
                x, y, _, r = checks[(k - 1) % len(checks)] if checks else [0, 0, 0, 1]
                probes.append([type_id, k, x, y])
                targets.append(
                    [
                        u[s]
                        for s in (
                            "hp",
                            "cost",
                            "duration",
                            "speed",
                            "range",
                            "damage",
                            "rof",
                            "rate",
                            "build",
                        )
                    ]
                    + [
                        u["hits"][other],
                        r,
                        ref["materials"]["ore"],
                        ref["materials"]["gems"],
                    ]
                )
                hits += 1
            ranges += len(checks)
        x = torch.tensor(probes, dtype=torch.int32, device=self.device)
        y = torch.empty((len(probes), 13), dtype=torch.int32, device=self.device)
        self.launch(
            self.dll.rulesProbe,
            x.data_ptr(),
            y.data_ptr(),
            len(x),
            int(bool(self.mode)),
        )
        for case, actual, want in zip(probes, y.tolist(), targets, strict=True):
            if actual != want:
                raise ValueError(f"Rule mismatch {case}, got {actual}, expected {want}")
        return dict(units=len(TYPES) - 1, hits=hits, ranges=ranges)


if __name__ == "__main__":
    if sys.argv[1:] == ["--build-dir"]:
        print(directory())
    elif sys.argv[1:] == ["--seal"]:
        seal()
    else:
        for dev in ("cpu", "cuda"):
            print(dev, Simulator(dev).check_rules())
