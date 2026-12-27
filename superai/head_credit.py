"""Experimental per-head credit for verified, on-policy V1 rollouts.

Pass fit(net, episodes) the original duel.read_steps dictionaries plus boolean
head_active[step, head] from the controller. The head order is economy,
composition, target, posture. The caller must bind that sidecar to the exact
frame and action sequence. All observations, value targets and recurrent
history remain in training, including turns on which the script acted alone.
"""

from contextlib import nullcontext

import numpy as np
import torch

import learner


@torch.no_grad()
def _project(net, episodes):
    games, heads = [], []
    for ep in episodes:
        game = learner._prepare(ep, ppo=True)
        x, mask, actions, targets = game
        if not np.array_equal(ep["a"], actions) or not np.array_equal(ep["mask"], mask):
            raise ValueError("Nonintegral action or nonbinary legal mask")
        gate = np.asarray(ep.get("head_active"))
        if gate.dtype != np.bool_ or gate.shape != (len(x), 4):
            raise ValueError("head_active must be boolean with shape [steps, 4]")
        # Preserve an existing whole-step gate, e.g. the scripted build prefix.
        heads.append(gate & (targets[:, 4:5] != 0))
        games.append(game)

    lengths = [len(g[0]) for g in games]
    packed = net.accelerated and torch.cuda.mem_get_info(net.device)[0] > 800 * 2**20 + sum(lengths) * 20000
    if packed:
        columns = [torch.from_numpy(np.concatenate(col)).to(net.device).split(lengths)
                   for col in zip(*games, strict=True)]
        games = list(zip(*columns, strict=True))

    # Verify the entire original joint distribution's recorded logp and the
    # critic before narrowing support. An ignored head cannot hide stale data.
    net._verify(games, episodes, packed)
    result = []
    width = learner.BATCH_GAMES if packed else 1
    for start in range(0, len(games), width):
        batch = games[start:start+width]
        partial = []
        for i in range(start, start + len(batch)):
            ep = episodes[i]
            active = heads[i]
            any_active = active.any(axis=1)
            mixed = any_active & ~active.all(axis=1)
            # Singleton support makes the selected action's logp and entropy
            # exactly zero, independently of that head's logits or future updates.
            mask = np.array(ep["mask"], dtype=bool, copy=True)
            mask[~active] = False
            np.put_along_axis(mask, np.asarray(ep["a"], dtype=np.int64)[..., None], True, axis=-1)
            old = np.array(ep["logp"], dtype=np.float32, copy=True)
            old[~any_active] = 0
            result.append(dict(ep, mask=mask, logp=old, policy_active=any_active))
            partial.append(mixed)
        if not any(m.any() for m in partial):
            continue
        # Only the joint logp is recorded. Recompute the behavior probability
        # of the influential subset once, before the first optimizer step.
        if packed:
            logits, _ = net.model.packed(torch.cat([g[0] for g in batch]), lengths[start:start+width])
            actions = torch.cat([g[2] for g in batch])
        else:
            x = torch.as_tensor(batch[0][0], device=net.device)
            logits = net.model(x.unsqueeze(0))[0][0]
            actions = torch.as_tensor(batch[0][2], device=net.device)
        mask = torch.as_tensor(np.concatenate([r["mask"] for r in result[start:]]), device=net.device)
        logp = learner.action_stats(logits, mask, actions)[0].cpu().numpy()
        offset = 0
        for r, mixed in zip(result[start:], partial, strict=True):
            r["logp"][mixed] = logp[offset:offset+len(mixed)][mixed]
            offset += len(mixed)
    return result, np.concatenate(heads)


def fit(net, episodes, epochs=3, *, disabled=()):
    """Update an existing learner in place. Return PPO statistics and head-usage counts."""
    episodes = list(episodes)
    if not episodes or type(epochs) is not int or epochs < 1:
        raise ValueError("At least one episode and one positive integer epoch count are required")
    cudnn = torch.backends.cudnn
    precision = cudnn.flags(enabled=cudnn.enabled, benchmark=cudnn.benchmark,
                            deterministic=cudnn.deterministic, allow_tf32=False
                            ) if net.device.type == "cuda" else nullcontext()
    with precision:
        projected, heads = _project(net, episodes)
    # Switching from four heads to a controller with a disconnected head
    # leaves Adam momentum from the old objective. Clear only those rows and
    # only after the complete behavior and value check has passed.
    if any(type(i) is not int or i not in range(4) or heads[:, i].any() for i in disabled):
        raise ValueError("A disabled head cannot be active")
    with torch.no_grad():
        for i in disabled:
            for param in net.model.out.parameters():
                for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    moment = net.optimizer.state.get(param, {}).get(key)
                    if moment is not None:
                        moment[3*i : 3*i+3].zero_()
    # The ordinary learner normalizes advantages on active turns, keeps all
    # critic targets and clips the joint ratio for precisely the retained heads.
    stats = net.ppo(projected, epochs=epochs, verify=False)
    actor_steps = int(heads.any(axis=1).sum())
    stats.update(actor_steps=actor_steps, scripted_steps=len(heads)-actor_steps,
                 active_heads=int(heads.sum()), scripted_heads=int(heads.size-heads.sum()),
                 head_counts=heads.sum(axis=0).tolist())
    return stats
