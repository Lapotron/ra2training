"""Optional CUDA kernels for FP32 reduced-skirmish collection and optimization.

All neural-network layers, legal support, RNG, reductions and Adam stay in
PyTorch. The learner DLL is independent of the simulation kernel.
"""

import ctypes as c
import sys

import torch

from . import learn, learner_build


def policy_layout(model, device):
    # Pad with column zero so neither reward nor outcome can reach a logit.
    index = torch.tensor(learn.INDEX, dtype=torch.long)
    if not torch.equal(index.flatten().to(device), model.index):
        raise ValueError("Unknown policy head layout")
    columns = torch.where(index < 14, index + 32, 0).to(torch.int32)
    features = torch.ones(32, dtype=torch.int32)
    if model.aligned:
        from .aligned import action_mask, policy_inputs

        columns = action_mask(columns)
        features = policy_inputs(features)
    return torch.cat([features, columns.flatten()]).to(device)


def forward(model, x, bad):
    # Exactly the deployed cuBLAS layers, masked_fill and autograd.
    y = model.output(model.body(x))
    raw = y[:, :20].reshape(-1, 4, 5)
    return raw.masked_fill(bad, -1e8), y[:, 20]


class Kernels:
    def __init__(self, sim, model):
        if sim.device.type != "cuda":
            raise ValueError("--fused needs the CUDA simulator")
        if sys.platform != "win32":
            raise ValueError("The fused skirmish learner needs its Windows CUDA build")
        self.dev = sim.device
        self.model = model
        self.layout = policy_layout(model, self.dev)
        path, self.build = learner_build.checked()
        self.source = learn.sources(True)
        self.watched = [learn.HERE / name for name in self.source] + [
            path,
            path.with_name("build.json"),
        ]
        lib = self.lib = c.CDLL(str(path))
        ptr, integer = c.c_void_p, c.c_int
        for name, args, count in (
            ("packRoll", 7, 2),
            ("advantages", 6, 2),
            ("packBatch", 15, 1),
            ("objective", 8, 3),
        ):
            method = getattr(lib, name)
            method.argtypes = [ptr] * args + [integer] * count + [ptr]
            method.restype = c.c_char_p
        self.bound = self.signature()
        self.check_sources()

    def signature(self):
        # Graph replay uses the already loaded binary. Watch its file identity
        # and the sealed input files here; rehash at phase/checkpoint boundaries.
        stamps = tuple(
            (s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino)
            for s in (p.stat() for p in self.watched)
        )
        return (
            stamps,
            self.build["dll"],
            tuple(self.source.items()),
            self.model.aligned,
            self.model.index.data_ptr(),
            self.model.index._version,
            self.layout.data_ptr(),
            self.layout._version,
            tuple(self.layout.shape),
            self.layout.device,
            self.layout.dtype,
            self.lib._name,
            self.lib._handle,
        )

    def check_sources(self):
        path, record = learner_build.checked()
        if (
            self.source != learn.sources(True)
            or record != self.build
            or str(path) != self.lib._name
            or self.bound != self.signature()
        ):
            raise ValueError("Fused learner build or policy layout changed")

    def _check(self, model, device):
        if (
            model is not self.model
            or device != self.dev
            or self.bound != self.signature()
            or torch.is_autocast_enabled()
            or torch.get_default_dtype() != torch.float32
            or any(
                p.dtype != torch.float32 or p.device != self.dev
                for p in model.parameters()
            )
        ):
            raise ValueError("Unexpected model, device or precision for CUDA learner")

    @staticmethod
    def _invoke(fn, tensors, *args, strided=-1):
        device = tensors[0].device
        if device.type != "cuda":
            raise ValueError("CUDA tensors required")
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream(device)
            spans = []
            addresses = []
            for i, v in enumerate(tensors):
                if (
                    (i != strided and not v.is_contiguous())
                    or v.is_neg()
                    or v.device != device
                ):
                    raise ValueError("Unexpected layout")
                start = v.data_ptr()
                words = v.numel() if i != strided else 1 + (v.numel() - 1) * v.stride(0)
                end = start + words * v.element_size()
                if any(start < high and end > low for low, high in spans):
                    raise ValueError("Overlapping CUDA buffers")
                spans.append((start, end))
                addresses.append(start)
                v.record_stream(stream)
            status = fn(*addresses, *args, stream.cuda_stream)
        if status:
            raise RuntimeError(status.decode())

    @torch.no_grad()
    def collect(self, sim, worlds, model, imitation):
        self._check(model, worlds.device)
        n = len(worlds)
        dev = worlds.device
        T = learn.LENGTH
        if not (1 <= n <= 8192 and 1 <= T <= 128 and dev.type == "cuda"):
            raise ValueError("Unsupported graph size")
        obs = sim.step(worlds, torch.zeros(n, 2, 4, dtype=torch.int32, device=dev), 0)
        style = torch.randint(3, (n,), device=dev, dtype=torch.int32)
        x = torch.empty(n, 32, device=dev, dtype=torch.float32)
        bad = torch.empty(n, 4, 5, device=dev, dtype=torch.bool)
        rows = torch.empty(T, n, 48, device=dev, dtype=torch.int32)
        sides = torch.empty(2, n, 4, device=dev, dtype=torch.int32)
        actions, old, values = [], [], []
        for t in range(T):
            self._invoke(
                self.lib.packRoll,
                [obs, style, rows[t], x, bad, sides, self.layout],
                n,
                imitation,
            )
            logits, value = forward(model, x, bad)
            if imitation:
                command = sides[1].clone()
                act = command.long()
            else:
                act = (logits - torch.empty_like(logits).exponential_().log_()).argmax(
                    -1
                )
                command = act.int()
            # log_softmax -> gather -> sum matches the original behavior.
            # Entropy has no consumer until the gradient update.
            lp = (
                logits.log_softmax(-1).gather(-1, act.unsqueeze(-1)).squeeze(-1).sum(-1)
            )
            old.append(lp)
            values.append(value)
            actions.append(command)
            obs = sim.step(worlds, torch.stack((command, sides[0]), 1), out=obs)
        v = torch.stack(values)
        if v.dtype != torch.float32:
            raise ValueError("FP32 behavior required")
        gae = torch.empty_like(v)
        returns = torch.empty_like(v)
        valid = torch.empty_like(v, dtype=torch.bool)
        self._invoke(self.lib.advantages, [rows, obs, v, gae, returns, valid], n, T)
        # Keep original reductions and normalization strictly unchanged.
        count = valid.sum().clamp_min(1)
        mean = gae.sum() / count
        scale = (((gae - mean).square() * valid).sum() / count + 1e-6).sqrt()
        data = (
            rows,
            torch.stack(actions),
            torch.stack(old),
            (gae - mean) / scale,
            returns,
            valid,
        )
        return [d.flatten(0, 1) for d in data], worlds[:, 1].clone()

    def update(self, model, optimizer, data, bc, epochs):
        dev = data[0].device
        self._check(model, dev)
        n = len(data[0])
        f = torch.float32
        fields = [
            (torch.int32, (n, 48)),
            (torch.int32, (n, 4)),
            (f, (n,)),
            (f, (n,)),
            (f, (n,)),
            (torch.bool, (n,)),
        ]
        if (
            n > 8192 * 128
            or n < 1
            or not 1 <= epochs <= 4
            or data[1].data_ptr() % 16
            or [(x.dtype, tuple(x.shape)) for x in data] != fields
        ):
            raise ValueError("Unexpected rollout schema")
        accum = torch.zeros(4, device=dev)
        # Reuse the same storage since each backward completes before the
        # next gather in this stream. randperm and split order are unchanged.
        m = min(n, 16384)
        buffers = [
            torch.empty((m, *shape), dtype=dtype, device=dev)
            for dtype, shape in (
                (f, (32,)),
                (torch.bool, (4, 5)),
                (torch.int64, (4,)),
                (f, ()),
                (f, ()),
                (f, ()),
                (torch.bool, ()),
            )
        ]
        for _ in range(epochs):
            ids = torch.randperm(n, device=dev)
            for idx in ids.split(16384):
                out = [v[: len(idx)] for v in buffers]
                self._invoke(
                    self.lib.packBatch, [idx, *data, *out, self.layout], len(idx)
                )
                x, bad, a, old, adv, target, valid = out
                logits, value = forward(model, x, bad)
                logp, entropy = learn.stats(logits, a)
                with torch.no_grad():
                    grad, stats, count = self.gradients(
                        logp, value, entropy, old, adv, target, valid, bc
                    )
                optimizer.zero_grad(set_to_none=True)
                torch.autograd.backward((logp, value, entropy), grad)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.6)
                optimizer.step()
                accum += torch.stack([*(v.sum() for v in stats), count])

        return accum

    def gradients(self, logp, value, entropy, old, adv, target, valid, bc):
        if (
            value.ndim != 1
            or value.stride(0) not in (1, 21)
            or any(
                t.shape != logp.shape or t.dtype != torch.float32
                for t in (logp, value, entropy, adv, target, old)
            )
            or valid.dtype != torch.bool
            or valid.shape != logp.shape
        ):
            raise ValueError("Expected FP32 PPO vectors")
        source = logp if bc else (logp - old).exp()
        count = valid.sum()
        dst = torch.empty(6, len(logp), dtype=torch.float32, device=logp.device)
        # Value is a lane within a larger output matrix. The native helper
        # accepts its original stride to avoid an additional GPU copy.
        self._invoke(
            self.lib.objective,
            [source, adv, target, value, entropy, valid, count, dst],
            len(logp),
            value.stride(0),
            bc,
            strided=3,
        )
        chunks = dst.unbind()
        return chunks[:3], chunks[3:], count
