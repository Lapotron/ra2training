"""Shared FP32 inference for the 1536-wide local Windows Ice actor.

One channel per game. The actor owns all masking, sampling, and game-specific
execution. No game reads another game's view, recurrent state, or decisions.
"""
import _winapi as win
import ctypes
from collections import Counter
from contextlib import ExitStack, contextmanager
import hashlib
import mmap
from pathlib import Path
import struct
import threading
import time
import uuid

import numpy as np
import torch

from learner import FEATURES, Policy
from wide_policy import HEADERS


WIDTH, SCORES = 1536, 13
INPUT = FEATURES + WIDTH
OUTPUT = WIDTH + SCORES
HEADER = struct.Struct("<IIII")
MAGIC, VERSION = 0x38415243, 1
SIZE = 64 + 4 * (INPUT + SCORES)
assert SIZE == 24820
kernel = ctypes.WinDLL("kernel32", use_last_error=True)
kernel.CreateEventW.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p)
kernel.CreateEventW.restype = ctypes.c_void_p
kernel.SetEvent.argtypes = (ctypes.c_void_p,)
kernel.SetEvent.restype = ctypes.c_int


def _event(stack, name=None):
    ctypes.set_last_error(0)
    handle = kernel.CreateEventW(None, False, False, name)
    error = ctypes.get_last_error()
    if not handle:
        raise ctypes.WinError(error)
    stack.callback(win.CloseHandle, handle)
    if name and error == 183:
        raise RuntimeError("An inference event already exists")
    return handle


def _signal(handle):
    if not kernel.SetEvent(handle):
        raise ctypes.WinError(ctypes.get_last_error())


class _Channel:
    def __init__(self, stack):
        self.name = "Local\\RA2AI-" + uuid.uuid4().hex
        self.request = _event(stack, self.name+"-request")
        self.reply = _event(stack, self.name+"-reply")
        self.region = stack.enter_context(mmap.mmap(-1, SIZE, tagname=self.name+"-data"))
        HEADER.pack_into(self.region, 0, MAGIC, 0, 0, VERSION)
        self.data = np.ndarray(INPUT + SCORES, np.float32, buffer=self.region, offset=64)
        self.seq = 0

    def read(self, row):
        if HEADER.unpack_from(self.region) != (MAGIC, self.seq + 1, 1, VERSION):
            raise RuntimeError("Out-of-sequence CUDA actor request")
        self.seq += 1
        row[:] = self.data[:INPUT]

    def write(self, row):
        self.data[FEATURES:] = row
        struct.pack_into("<I", self.region, 8, 2)
        _signal(self.reply)

    def reject(self):
        struct.pack_into("<I", self.region, 8, 3)
        _signal(self.reply)


def check_weights(model, path):
    """Pin the resident policy to exactly the file used for CPU evaluation."""
    if (not isinstance(model, Policy) or model.gru.hidden_size != WIDTH
            or model.out.out_features != SCORES or model.gru.num_layers != 1
            or model.gru.bidirectional or model.gru.input_size != 160):
        raise ValueError("Expected the Ice 8M actor")
    h = hashlib.sha256(HEADERS[WIDTH])
    for p in Policy.actor_parameters(model):
        if not p.is_cuda or p.dtype != torch.float32:
            raise ValueError("Expected FP32 CUDA weights")
        a = p.detach().cpu().numpy()
        if not np.isfinite(a).all():
            raise ValueError("Invalid policy parameters")
        h.update(np.ascontiguousarray(a))
    with Path(path).open("rb") as f:
        if h.digest() != hashlib.file_digest(f, "sha256").digest():
            raise ValueError("GPU and exported actor weights disagree")
    return h.hexdigest()


class _Graph:
    """Capture a whole decision, including copies to and from pinned buffers."""
    def __init__(self, model, n, stream):
        self.stream = stream
        self.done = torch.cuda.Event(blocking=True)
        src = torch.zeros((n, INPUT), dtype=torch.float32, pin_memory=True)
        dst = torch.empty((n, OUTPUT), dtype=torch.float32, pin_memory=True)
        self.src, self.dst = src, dst
        self.input, self.output = src.numpy(), dst.numpy()

        def run():
            gpu = src.to(stream.device, non_blocking=True)
            x = gpu[:, :FEATURES].reshape(n, 1, FEATURES)
            h = gpu[:, FEATURES:].contiguous().view(1, n, WIDTH)
            logits, value, hidden = model(x, h)
            result = torch.cat((hidden[0], logits.reshape(n, 12), value.reshape(n, 1)), 1)
            dst.copy_(result, non_blocking=True)

        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                run()
            self.replay()

    def replay(self):
        self.graph.replay()
        self.done.record(self.stream)
        self.done.synchronize()  # Sleep while the device runs the graph.


class Inference:
    """One frozen policy, one synchronous collection. No timer or batch barrier."""
    def __init__(self, model, path, count):
        if not 1 <= count <= 62:
            raise ValueError("Expected 1 to 62 distinct channels")
        self.model = model
        self.path = Path(path).resolve(strict=True)
        self.count = count
        self.channels = []
        self.graphs = {}
        self.batches = Counter()
        self.claimed = 0
        self.error = None
        self._active = False
        self.compute_s = self.cpu_s = 0.
        self._lock = threading.Lock()

    def attach(self, player):
        args = player["args"]
        if (args.count("--model") != 1 or "--cuda-channel" in args or "--opening-student" in args
                or Path(args[args.index("--model")+1]).resolve(strict=True) != self.path):
            raise ValueError("Inference requires the bound player and model")
        with self._lock:
            if not self._active or self.error or self.claimed >= len(self.channels):
                raise RuntimeError("No CUDA game channel available")
            chan = self.channels[self.claimed]
            self.claimed += 1
        args.extend(("--cuda-channel", chan.name))
        return chan

    def _capture(self):
        device = next(self.model.parameters()).device
        stream = self.stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        prev = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.inference_mode(), torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                for n in (1, 4, 16):
                    self.graphs[n] = _Graph(self.model, n, stream)
                    if n >= self.count:
                        break
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev

    def _serve(self):
        start = time.thread_time()
        ready = []
        try:
            # This thread sleeps on Windows events between requests. Give only
            # the short dispatch path one extra priority level under CPU load.
            kernel.GetCurrentThread.restype = ctypes.c_void_p
            kernel.SetThreadPriority.argtypes = (ctypes.c_void_p, ctypes.c_int)
            self.priority_boost = bool(kernel.SetThreadPriority(kernel.GetCurrentThread(), 1))
            events = [self.stop, *(c.request for c in self.channels)]
            capacity = max(self.graphs)
            with torch.inference_mode(), torch.cuda.stream(self.stream):
                while True:
                    index = win.WaitForMultipleObjects(events, False, win.INFINITE)
                    if index == 0:
                        return
                    ready.append(self.channels[index-1])
                    # Drain already posted work. Never stall a waiting game for a larger batch.
                    while len(ready) < capacity:
                        index = win.WaitForMultipleObjects(events, False, 0)
                        if index == win.WAIT_TIMEOUT:
                            break
                        if index == 0:
                            return
                        ready.append(self.channels[index-1])
                    before = time.perf_counter()
                    n = len(ready)
                    g = next(graph for size, graph in self.graphs.items() if size >= n)
                    for i, channel in enumerate(ready):
                        channel.read(g.input[i])
                    if n < len(g.input):
                        g.input[n:].fill(0)
                    g.replay()
                    if not np.isfinite(g.output[:n]).all():
                        raise RuntimeError("Non-finite actor response")
                    for i, channel in enumerate(ready):
                        channel.write(g.output[i])
                    self.compute_s += time.perf_counter() - before
                    self.batches[n] += 1
                    ready.clear()
        except BaseException as ex:
            self.error = ex
            for channel in ready:
                channel.reject()
        finally:
            self.cpu_s = time.thread_time() - start

    @contextmanager
    def serve(self):
        if self.channels:
            raise RuntimeError("Inference channels are single-use")
        before = time.perf_counter()
        with ExitStack() as stack:
            self.sha = check_weights(self.model, self.path)
            self.stop = _event(stack)
            self.channels = [_Channel(stack) for _ in range(self.count)]
            stack.callback(self.graphs.clear)
            stack.callback(self.model.train, self.model.training)
            self.model.eval()
            self._capture()
            self.setup_s = time.perf_counter() - before
            worker = threading.Thread(target=self._serve, name="ice-cuda")
            worker.start()
            try:
                self._active = True
                yield self
            finally:
                with self._lock:
                    self._active = False
                _signal(self.stop)
                worker.join()
                # Never leave a NumPy view pointing to an unmapped channel.
                for channel in self.channels:
                    channel.data = None
                if self.error is not None:
                    raise RuntimeError("CUDA inference failed") from self.error

    def stats(self):
        return dict(sha256=self.sha, setup_s=self.setup_s, calls=sum(n*v for n,v in self.batches.items()),
                    batch_sizes=dict(self.batches), service_s=self.compute_s, server_cpu_s=self.cpu_s,
                    games=self.claimed, priority_boost=self.priority_boost,
                    counts=[c.seq for c in self.channels[:self.claimed]])
