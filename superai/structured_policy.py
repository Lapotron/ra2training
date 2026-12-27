"""A PyTorch research policy for verified observations in the V1 layout.

Run python -B structured_policy.py for the fixed three-seed Ice comparison.
The sample checkpoint contains weights for analysis. No C++ actor is emitted.
"""

from pathlib import Path
import time
import uuid

import torch
from torch import nn
from torch.nn import functional as F

import capacity_pilot as pilot
from capacity_rate import Probe
from duel import RUNS, digest, write
import league_pilot
import learner


FORMAT = "RA2-structured-v1"
SLOTS, HEADS, DIM = 4, 4, 32
FUSION, HIDDEN, LAYERS = 384, 832, 2


class UnitPool(nn.Module):
    """Query the visible set with four slots derived from scalar context."""

    def __init__(self):
        super().__init__()
        self.queries = nn.Linear(128, SLOTS * HEADS * DIM)
        self.units = nn.Sequential(nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, 2 * HEADS * DIM))

    def forward(self, rows, context):
        n, count, _ = rows.shape
        if count == 0:
            return context.new_zeros((n, SLOTS * HEADS * DIM))
        valid = rows.ne(0).any(-1)
        present = valid.any(-1, keepdim=True)
        # SDPA needs at least one allowed key on every backend. An empty set
        # may attend only to zeros and contributes exactly zero to the fusion.
        allowed = (valid | ~present)[:, None, None, :]
        q = self.queries(context).reshape(n, SLOTS, HEADS, DIM).transpose(1, 2)
        k, v = self.units(rows).reshape(n, count, 2, HEADS, DIM).unbind(2)
        attended = F.scaled_dot_product_attention(
            q, k.transpose(1, 2), v.transpose(1, 2), attn_mask=allowed,
        )
        return attended.flatten(1).masked_fill(~present, 0)


class StructuredPolicy(nn.Module):
    """A trainable V1 path plus a recurrent correction to its logits and value."""

    def __init__(self, parent, seed):
        super().__init__()
        if not isinstance(parent, learner.Policy) or parent.gru.hidden_size != 256:
            raise ValueError("Expected a 256-unit V1 policy")
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.default_generator.manual_seed(seed)
            self.base = learner.Policy()
            self.context = nn.Sequential(nn.Linear(32, 128), nn.LayerNorm(128), nn.SiLU())
            self.pool = UnitPool()
            self.map = nn.Sequential(
                nn.Conv2d(4, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.SiLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
                nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
                nn.AvgPool2d(2), nn.Flatten(),
            )
            self.fuse = nn.Sequential(nn.Linear(128 + SLOTS*HEADS*DIM + 256, FUSION),
                                      nn.LayerNorm(FUSION), nn.SiLU())
            self.gru = nn.GRU(FUSION, HIDDEN, LAYERS, batch_first=True)
            self.delta = nn.Linear(HIDDEN, 13)
            nn.init.zeros_(self.delta.weight)
            nn.init.zeros_(self.delta.bias)
        self.to(parent.gru.weight_ih_l0)
        self.base.load_state_dict(parent.state_dict())
        self.train(parent.training)

    def actor_parameters(self):
        raise ValueError("Structured policies require a separate actor format")

    def _encode(self, x):
        context = self.context(x[:, :32])
        pooled = self.pool(x[:, 32:544].reshape(-1, 64, 8), context)
        spatial = self.map(x[:, 544:].reshape(-1, 4, 32, 32))
        return self.fuse(torch.cat((context, pooled, spatial), -1))

    def encode(self, flat):
        # Bound temporary CNN and attention storage on long evaluation cohorts.
        return torch.cat([self._encode(x) for x in flat.split(512)], dim=0)

    def _add(self, logits, values, sequence):
        correction = self.delta(sequence)
        return logits + correction[..., :12].reshape_as(logits), values + correction[..., 12]

    def forward(self, x, hidden=None):
        batch, time, _ = x.shape
        old = extra = None
        if hidden is not None:
            if hidden.shape != (1, batch, 256 + LAYERS*HIDDEN):
                raise ValueError("Invalid combined recurrent state")
            old = hidden[:, :, :256].contiguous()
            extra = hidden[:, :, 256:].reshape(batch, LAYERS, HIDDEN).transpose(0, 1).contiguous()
        logits, values, old = self.base(x, old)
        encoded = self.encode(x.flatten(0, 1)).reshape(batch, time, FUSION)
        seq, extra = self.gru(encoded, extra)
        # Learner._batch detaches one tensor between truncation windows.
        state = torch.cat((old, extra.transpose(0, 1).reshape(1, batch, -1)), -1)
        return *self._add(logits, values, seq), state

    def packed(self, x, lengths):
        logits, values = self.base.packed(x, lengths)
        features = self.encode(x)
        dense = nn.utils.rnn.pad_sequence(features.split(lengths), batch_first=True)
        pieces, hidden = [], None
        for segment in dense.split(learner.UNROLL, dim=1):
            sequence, hidden = self.gru(segment, hidden)
            pieces.append(sequence)
            hidden = hidden.detach()
        sequences = torch.cat(pieces, dim=1)
        actual = torch.cat([sequences[i, :n] for i, n in enumerate(lengths)])
        return self._add(logits, values, actual)


def load(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["format"] != FORMAT:
        raise ValueError("Unknown structured policy checkpoint")
    model = StructuredPolicy(learner.Policy(), saved["seed"])
    model.load_state_dict(saved["model"])
    return model.to(device).eval()


def run():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    free, total = torch.cuda.mem_get_info()
    budget = min(4 << 30, free - (1 << 30))
    if budget < 2 << 30:
        raise RuntimeError("Need 2 GiB for the pilot plus 1 GiB free for training")
    torch.cuda.set_per_process_memory_fraction(budget / total)
    source = league_pilot.model(87)
    train = [*pilot.read_cohort(pilot.LEAGUE, source), *pilot.read_cohort(pilot.ECONOMY, source)]
    test = list(pilot.read_cohort(pilot.HOLDOUT, source))
    if len(train) != 16 or len(test) != 8 or len({r["seed"] for r, _ in train+test}) != 24:
        raise ValueError("Expected 16 training and eight disjoint validation games")
    root = RUNS / "structured" / uuid.uuid4().hex[:10]
    root.mkdir(parents=True)
    print(root, flush=True)
    parent = learner.Learner("cuda").load(source.with_suffix(".pt"))
    parent.model.eval()
    parent.export(root / "parent.bin")
    if digest(root / "parent.bin") != digest(source):
        raise ValueError("Checkpoint differs from recorded behavior")
    train_eps = [e for _, e in train]
    train_probe = Probe(parent.model, train_eps)
    test_probe = Probe(parent.model, [e for _, e in test])
    plan = dict(format=FORMAT, source=digest(__file__), parent=digest(source), seeds=pilot.SEEDS,
                rate=3e-4, epochs=3, train=[r for r, _ in train], heldout=[r for r, _ in test],
                train_baseline=train_probe.baseline, heldout_baseline=test_probe.baseline,
                sample_seed=pilot.SEEDS[0], memory_cap_bytes=budget, gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), promoted=False)
    write(root / "plan.json", plan)
    report = dict(plan=digest(root / "plan.json"), trials=[], promoted=False)
    for seed in pilot.SEEDS:
        net = learner.Learner("cuda", seed=seed)
        net.model = StructuredPolicy(parent.model, seed)
        net.optimizer = torch.optim.Adam(net.model.parameters(), lr=plan["rate"], fused=net.accelerated)
        before = train_probe.measure(net.model)
        if before["changed_decisions"] or abs(before["kl"]) > 1e-9:
            raise ValueError("Initial policy differs from parent")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        stats = net.ppo(train_eps, epochs=plan["epochs"], verify=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        net.model.eval()
        record = dict(seed=seed, parameters=sum(p.numel() for p in net.model.parameters()),
                      initial=before, ppo=stats, seconds=elapsed,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      train=train_probe.measure(net.model), heldout=test_probe.measure(net.model))
        if seed == plan["sample_seed"]:
            path = root / "sample.pt"
            torch.save(dict(format=FORMAT, seed=seed, plan=report["plan"],
                            model=net.model.state_dict()), path)
            record["checkpoint"] = digest(path)
        report["trials"].append(record)
        write(root / "metrics.json", report)
        print(seed, round(elapsed, 3), record["heldout"], flush=True)
        del net
    return root


if __name__ == "__main__":
    print(run())
