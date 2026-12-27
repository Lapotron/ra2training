"""Export only the posture and target logits into a private C++ trial actor."""

import argparse
import json
from pathlib import Path

import torch

from .bindings import ROOT, digest
from .learn import Player, compatible


def export(run, output):
    run = run.resolve(strict=True)
    if run.parent != ROOT / "runs/gpu-sim" or not run.name.startswith("pilot-"):
        raise ValueError("Use a completed simulator pilot")
    report = json.loads((run / "evaluation.json").read_bytes())
    if (
        digest(run / "config.json") != report["config"]
        or digest(run / "current.pt") != report["checkpoint"]
        or not compatible(json.loads((run / "config.json").read_bytes())["source"])
    ):
        raise ValueError("Changed training artifacts")
    net = Player(
        json.loads((run / "config.json").read_bytes()).get("aligned", False)
    ).eval()
    net.load_state_dict(
        torch.load(run / "current.pt", map_location="cpu", weights_only=True)["model"]
    )

    def literal(name, t):
        if not torch.isfinite(t).all():
            raise ValueError("Invalid weights")
        values = [f"{x:.9e}f" for x in t.detach().flatten().tolist()]
        return (
            "inline constexpr float "
            + name
            + "[]={\n"
            + "\n".join(
                ",".join(values[i : i + 8]) + "," for i in range(0, len(values), 8)
            )
            + "\n};"
        )

    # Fold the deployed input mask into the first linear layer, even when
    # nonzero raw features become available in a later observer build.
    if net.aligned:
        from .aligned import policy_inputs

        with torch.no_grad():
            net.body[0].weight.mul_(policy_inputs(torch.ones(1, 32)))
    body = ["#pragma once", "namespace skirmish {"]
    for i, layer in enumerate((net.body[0], net.body[2], net.output)):
        for key, param in (("W", layer.weight), ("B", layer.bias)):
            if i == 2:
                param = param[[5, 6, 7, 10, 11, 12]]
            body.append(literal(key + str(i), param))
    probe = torch.rand(12, 32, generator=torch.Generator().manual_seed(52132)) * 1.5
    expected = net.output(net.body(probe))[:, [5, 6, 7, 10, 11, 12]]
    body.extend(
        [
            "#ifdef CHECK_SKIRMISH",
            literal("probe", probe),
            literal("expected", expected),
            "#endif",
            "}",
        ]
    )
    (output / "warp_weights.hpp").write_text("\n".join(body) + "\n", encoding="ascii")
    (output / "transfer.json").write_text(
        json.dumps(
            dict(
                pilot=run.name,
                checkpoint=report["checkpoint"],
                weights=digest(output / "warp_weights.hpp"),
                actor_heads=["posture", "objective"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.run, args.output)
