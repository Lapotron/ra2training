"""Control for PPO step size in the frozen v87 width experiment.

From superai run python -B capacity_rate.py. Rates are selected by the exact
forward KL on training observations. The eight validation games are read only
after all three selections have been saved. No actor is promoted.
"""

from pathlib import Path
import time
import uuid

import numpy as np
import torch

import capacity_pilot as pilot
from duel import RUNS, digest, write
import league_pilot
import learner
import wide_policy


RATES = (3e-4, 2e-4, 1.5e-4, 1e-4)
EPOCHS = 3


class Probe:
    """Score the entire distribution of each masked categorical head."""

    @torch.inference_mode()
    def __init__(self, parent, episodes):
        device = next(parent.parameters()).device
        self.lengths = [len(e["x"]) for e in episodes]
        self.x, self.mask, self.actions, self.logp, self.values = [
            torch.from_numpy(np.concatenate([e[k] for e in episodes])).to(device)
            for k in ("x", "mask", "a", "logp", "value")
        ]
        self.returns = torch.from_numpy(np.concatenate([
            learner.gae(e["reward"], e["value"])[1] for e in episodes
        ])).to(device)
        self.prior = None
        self.baseline = self.measure(parent)

    @torch.inference_mode()
    def measure(self, model):
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            logits, value = model.packed(self.x, self.lengths)
        chosen, entropy = learner.action_stats(logits, self.mask, self.actions)
        logp = logits.double().masked_fill(~self.mask, -torch.inf).log_softmax(-1)
        if self.prior is None:
            torch.testing.assert_close(chosen, self.logp, atol=.002, rtol=.0005)
            torch.testing.assert_close(value, self.values, atol=.002, rtol=.0005)
            self.prior = logp
        # The joint probability is a product across heads. Summing their KLs
        # counts each legal action, including ones absent from the sampled log.
        delta = (self.prior - logp).masked_fill(~self.mask, 0)
        by_head = (self.prior.exp() * delta).sum(-1).mean(0)
        changed = (self.prior.argmax(-1) != logp.argmax(-1)).any(-1)
        return dict(steps=len(self.x), kl=float(by_head.sum()), kl_by_head=by_head.tolist(),
                    nll=float(-chosen.mean()), entropy=float(entropy.mean()),
                    value_mse=float((self.returns - value).square().mean()),
                    changed_decisions=int(changed.sum()))


def update(parent, train, probe, seed, width, rate):
    net = learner.Learner(device=parent.device, seed=seed)
    net.model = wide_policy.widened(parent.model, width, seed)
    net.optimizer = torch.optim.Adam(net.model.parameters(), lr=rate, fused=net.accelerated)
    torch.cuda.synchronize()
    start = time.perf_counter()
    stats = net.ppo(train, epochs=EPOCHS, verify=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    net.model.eval()
    metrics = probe.measure(net.model)
    if not np.isfinite([*stats.values(), metrics["kl"], metrics["nll"], metrics["value_mse"]]).all():
        raise ValueError("Nonfinite training result")
    return dict(width=width, seed=seed, rate=rate, seconds=elapsed,
                ppo=stats, train=metrics), net.model


def run():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    source = league_pilot.model(87)
    train_rows = [*pilot.read_cohort(pilot.LEAGUE, source), *pilot.read_cohort(pilot.ECONOMY, source)]
    if len(train_rows) != 16 or len({r["seed"] for r, _ in train_rows}) != 16:
        raise ValueError("Expected 16 distinct training games")
    root = RUNS / "capacity-rate" / uuid.uuid4().hex[:10]
    root.mkdir(parents=True)
    print(root, flush=True)
    parent = learner.Learner("cuda").load(source.with_suffix(".pt"))
    parent.model.eval()
    parent.export(root / "parent.bin")
    if digest(root / "parent.bin") != digest(source):
        raise ValueError("Frozen behavior binary differs from checkpoint")
    train = [e for _, e in train_rows]
    probe = Probe(parent.model, train)
    files = [Path(__file__), Path(pilot.__file__), Path(wide_policy.__file__),
             Path(learner.__file__), source, source.with_suffix(".pt")]
    pins = {str(p.resolve()): digest(p) for p in files}
    plan = dict(parent=digest(source), train=[r for r, _ in train_rows], baseline=probe.baseline,
                seeds=pilot.SEEDS, rates=RATES, epochs=EPOCHS, control_rate=RATES[0],
                selection="nearest post-update KL(parent || candidate) on training decisions",
                tie_break="first listed rate", torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(), files=pins, promoted=False)
    write(root / "plan.json", plan)
    selected, models = [], []
    for seed in pilot.SEEDS:
        control, small = update(parent, train, probe, seed, 256, RATES[0])
        target = control["train"]["kl"]
        options = [update(parent, train, probe, seed, 1536, rate) for rate in RATES]
        choice, large = min(options, key=lambda pair: abs(pair[0]["train"]["kl"] - target))
        selected.append(dict(seed=seed, control=control, candidates=[r for r, _ in options],
                             rate=choice["rate"], kl_gap=abs(choice["train"]["kl"] - target)))
        models.append((small, large))
        print(seed, "target", target, "selected", choice["rate"], choice["train"]["kl"], flush=True)
        del options
    write(root / "selection.json", dict(plan=digest(root / "plan.json"), rows=selected))
    selection = digest(root / "selection.json")
    del probe

    test_rows = list(pilot.read_cohort(pilot.HOLDOUT, source))
    if len(test_rows) != 8 or len({r["seed"] for r, _ in train_rows + test_rows}) != 24:
        raise ValueError("Expected eight disjoint validation games")
    test = Probe(parent.model, [e for _, e in test_rows])
    results = []
    for row, (small, large) in zip(selected, models, strict=True):
        pair = dict(seed=row["seed"], rate=row["rate"], control=test.measure(small),
                    selected=test.measure(large))
        results.append(pair)
        print(pair, flush=True)
    if (digest(root / "selection.json") != selection or
            any(digest(path) != sha for path, sha in pins.items())):
        raise ValueError("Experiment inputs changed")
    write(root / "metrics.json", dict(selection=selection, heldout=[r for r, _ in test_rows],
                                     baseline=test.baseline, rows=results, promoted=False))
    return root


if __name__ == "__main__":
    print(run())
