"""Bound policy drift on earlier verified histories without replaying stale PPO targets."""
import math

import numpy as np
import torch
from torch.nn.functional import log_softmax

HEADS = ("economy", "composition", "objective", "posture")
# Experimental budgets in natural-log units. The original Rapid player remains
# fixed for the entire branch, so many small steps cannot reset the budget.
BUDGET = .02
HEADROOM = .005
SCALES = (1., .5, .25, .125, .0625, .03125, .015625, .0078125)


def limits(initial):
    if len(initial) != 4 or any(not math.isfinite(x) or x < 0 for x in initial):
        raise ValueError("Invalid reference divergence")
    return [max(BUDGET, x+HEADROOM) for x in initial]


def within(values, budget):
    return len(values) == len(budget) == 4 and all(
        math.isfinite(x) and 0 <= x <= cap for x,cap in zip(values,budget))


def legal_logp(logits, mask):
    if (logits.shape != mask.shape or mask.dtype != torch.bool or
            not mask.any(-1).all() or not torch.isfinite(logits).all()):
        raise ValueError("Invalid legal action distribution")
    return log_softmax(logits.float().masked_fill(~mask,-1e9),dim=-1)


def drift(reference, candidate, active):
    if (reference.shape != candidate.shape or reference.shape[:-1] != active.shape
            or active.dtype != torch.bool or not active.any(0).all()):
        raise ValueError("Missing decisions for a protected head")
    kl=(reference.exp()*(reference-candidate)).sum(-1)
    if not torch.isfinite(kl).all():
        raise ValueError("Non-finite policy divergence")
    return ((kl*active).sum(0)/active.sum(0)).clamp_min(0).tolist()


class Guard:
    """Compare every proposal with a fixed network at the same observation prefixes."""
    @torch.no_grad()
    def __init__(self, histories, reference, initial):
        self.lengths = [len(ep["x"]) for ep in histories]
        if not self.lengths or min(self.lengths) <= 0:
            raise ValueError("Need complete reference histories")
        def stack(key):
            return torch.as_tensor(np.concatenate([ep[key] for ep in histories]),device=reference.device)
        self.x,self.mask,self.active = map(stack,("x","mask","head_active"))
        if (set().union(*(ep.keys() for ep in histories)) != {"x","mask","head_active"}
                or not torch.isfinite(self.x).all()
                or (self.active & (self.mask.sum(-1)<2)).any()):
            raise ValueError("Only observation, support and influence are admissible")
        self.reference = self.logp(reference)
        self.initial = self.check(initial)
        self.caps = limits(self.initial)

    @torch.no_grad()
    def logp(self, net):
        # packed() resets the GRU at each game. It is unidirectional.
        logits,_=net.model.packed(self.x, self.lengths)
        return legal_logp(logits,self.mask)

    def check(self, net):
        return drift(self.reference,self.logp(net),self.active)


def guarded_fit(net, fit, episodes, guard, restore):
    """Retry the SAME on-policy batch from identical weights, Adam and RNG."""
    rates=[group["lr"] for group in net.optimizer.param_groups]
    before=guard.check(net)
    if not within(before,guard.caps):
        raise ValueError("The loaded player already exceeds its drift budget")
    attempts=[]
    for scale in SCALES:
        for group, rate in zip(net.optimizer.param_groups,rates,strict=True):
            group["lr"]=rate*scale
        try:
            stats=fit(net,episodes)
            values=guard.check(net)
        except BaseException:
            restore()
            raise
        attempts.append(dict(scale=scale,kl=values))
        if within(values,guard.caps):
            for group, rate in zip(net.optimizer.param_groups,rates,strict=True):
                group["lr"]=rate
            stats["retention"]=dict(heads=list(HEADS),before=before,limits=guard.caps,attempts=attempts,
                                    accepted_scale=scale,head_counts=guard.active.sum(0).tolist())
            return stats
        restore()
        print("Restored checkpoint after rejecting scale",scale,"with KL",values,flush=True)
    raise RuntimeError("All proposed updates exceeded the drift budget. Previous checkpoint retained.")
