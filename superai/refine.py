"""Rehearse successful openings on a separate branch without replaying stale PPO data."""

import argparse
import json
from pathlib import Path

import torch

from duel import digest, read_steps, write
from learner import Learner


def opening_samples(run):
    version = json.loads((run / "v0000.json").read_text())
    if version["metrics"]["stage"] != "bc":
        raise ValueError("expected the original teacher demonstration batch")
    items = []
    for row in version["games"]:
        if not row["kind"].startswith("demo"):
            raise ValueError("non-teacher record")
        # Equal prefix lengths keep a single long game from dominating the loss.
        # Do not assign terminal outcomes to a partial sequence.
        ep = read_steps(run / "games" / Path(row["out"]).name / "steps.dat", row["score"])
        clip = {key: ep[key][:18] for key in ("x", "mask", "a")}
        items.extend([clip] * (4 if row["score"] == 1 else 1))
    return items


def refine(run, source, output, epochs):
    torch.set_num_threads(2)
    if output.exists() or output.with_suffix(".pt").exists():
        raise FileExistsError(output)
    if output.suffix != ".bin":
        raise ValueError("specify a new .bin file")
    net = Learner().load(source)
    # A fresh optimizer avoids carrying value-function momentum into imitation.
    net.optimizer = torch.optim.Adam(net.model.parameters(), lr=1.0e-4, fused=net.accelerated)
    stats = net.bc(opening_samples(run), epochs=epochs)
    net.save(output.with_suffix(".pt"))
    net.export(output)
    details = dict(
        source=digest(source),
        teacher_log=digest(run / "v0000.json"),
        model=digest(output),
        optimizer="Adam",
        lr=1.0e-4,
        metrics=stats,
    )
    write(output.with_suffix(".json"), details)
    print(json.dumps(details, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--epochs", type=int, default=10)
    args = p.parse_args()
    refine(args.run, args.source, args.output, args.epochs)
