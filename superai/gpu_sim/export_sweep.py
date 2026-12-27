"""Export a frozen paired search for an opt-in Arena transfer experiment."""
import argparse
import json
from pathlib import Path

from .bindings import ROOT, digest
from .strategy_sweep import ARMS, CONTEXTS, receipt


def render(policy, key):
    indices = policy["by_context"]
    if len(indices) != CONTEXTS or any(type(i) != int or not 0 <= i < len(ARMS)
                                       for i in indices):
        raise ValueError("Unexpected tactic selector")
    rows = ["    {" + ", ".join(str(x) for x in ARMS[i]) + "}" for i in indices]
    return ("#pragma once\n// selection.json SHA256 " + key + "\n"
            "namespace sweep {\nstruct Plan { int tanks, goal, lean; };\n"
            "inline constexpr Plan choices[8]={\n" + ",\n".join(rows) + "\n};\n"
            "constexpr Plan select(int armor,int miners,bool lab) {\n"
            "    return choices[int(armor>=4)+2*int(miners>=4)+4*int(lab)];\n}\n}\n")


def export(run, output):
    run = run.resolve(strict=True)
    if run.parent != ROOT / "runs/gpu-sim" or not run.name.startswith("strategy-"):
        raise ValueError("Expected a completed strategy search")
    key = digest(run / "selection.json")
    selection = json.loads((run / "selection.json").read_bytes())
    config = selection["config"]
    report = json.loads((run / "results.json").read_bytes())
    if (key != report["selection"] or config["source"] != receipt()
            or config["arms"] != [list(r) for r in ARMS]
            or selection["train"]["split"] != "train"):
        raise ValueError("Changed strategy search or training code")
    with (output / "sweep_plan.hpp").open("x", encoding="ascii") as dest:
        dest.write(render(selection["policy"], key))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.run, args.output)
