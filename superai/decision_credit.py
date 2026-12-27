"""Credit the Iraq actor only when the mechanized script can use its choices.

The gate applies to the beginning of a rollout only. A destroyed factory, later
contact loss and recovery must all remain policy decisions. All observations
and all controls, including masked ones, are retained for behavior verification.
"""

import numpy as np


def scripted_prefix(row, episode):
    steps = len(episode["x"])
    if (row["kind"] != "brutal" or row["context"] < 3
            or not row["opening"].startswith("R") or steps < 2):
        return 0
    x, mask = episode["x"], episode["mask"]
    # The early Iraq queue is fixed until a war factory exists. Keep objective
    # and posture training as soon as there is a choice or a visible enemy.
    factory = x[:, 14] > 0
    contact = (x[:, 17:25] > 0).any(axis=1)
    tactical = (mask[:, 2:, :].sum(axis=-1) > 1).any(axis=1)
    first = np.flatnonzero(factory | contact | tactical)
    # Intent persists for up to eight controller callbacks. Retain the interval
    # that could include the first build completion or contact between samples.
    return max(0, int(first[0] if len(first) else steps) - 1)


def apply(row, episode):
    active = np.ones(len(episode["x"]), dtype=np.bool_)
    active[:scripted_prefix(row, episode)] = False
    episode["policy_active"] = active


def probe():
    """Reproduce isolated GPU updates on archived rollouts without saving weights."""
    import torch
    import v1_credit_audit as audit
    from learner import Learner

    torch.set_num_threads(2)
    for version in (14, 19, 25):
        rows, episodes, _ = audit.batch(version)
        results = []
        for gated in (False, True):
            net = Learner().load(audit.ROOT / f"v{version-1:04}.pt")
            if gated:
                for row, ep in zip(rows, episodes, strict=True):
                    apply(row, ep)
            metrics = net.ppo(episodes, verify=True)
            if not np.isfinite(list(metrics.values())).all():
                raise ValueError("Nonfinite PPO result")
            results.append(metrics)
        a, b = results
        if not b.get("scripted_steps") or b["steps"] != a["steps"]:
            raise ValueError("Unexpected gate coverage")
        print(f"{version} {net.device} skipped {b['scripted_steps']}/{b['steps']} "
              f"KL {a['approx_kl']:.6f} -> {b['approx_kl']*b['steps']/b['actor_steps']:.6f}")


if __name__ == "__main__":
    probe()
