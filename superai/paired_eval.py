"""Periodic paired native Brutal checks. The caller already holds campaign.lock."""
import math
import time

import torch

import duel
import field_trial
import habit_check
import paired8


def _check_time(deadline):
    if (paired8.OUT/"STOP").exists():
        raise InterruptedError("Paired evaluation stopped")
    if time.monotonic() >= deadline:
        raise TimeoutError("Paired evaluation budget exhausted")


def _fresh(fixtures):
    """Exclude starts already used in a previous field trial, including partial runs."""
    requested = {f["seed"] for f in fixtures}
    for path in (duel.RUNS/"field-trials").glob("*/plan.json"):
        plan = paired8.read(path)
        scenarios = plan.get("fixtures", plan.get("games", ()))
        if any(row["seed"] in requested for row in scenarios):
            raise ValueError("Development seed already scheduled in another field trial")


def evaluate(version, seed, deadline, *, workers=24):
    """Compare a committed paired checkpoint to its frozen parent on 12 Ice fixtures.

    The deadline is an absolute monotonic time. Only a fully audited 24-game
    comparison receives an evaluation record. No optimizer or promotion runs.
    """
    if (type(version) is not int or version < 1 or type(workers) is not int or not 1 <= workers <= 24
            or type(deadline) not in (int, float)
            or not math.isfinite(deadline)):
        raise ValueError("Expected a positive checkpoint number and finite deadline")
    _check_time(deadline)
    fixtures = field_trial.paired_fixtures(seed)
    _fresh(fixtures)
    model = paired8.OUT/f"v{version:04d}.bin"
    threads = torch.get_num_threads()
    try:
        _check_time(deadline)
        root = field_trial.run(paired8.ACTOR, ["base", "paired"], seed, 12, workers, 0,
                               challenger=model, deadline=deadline)
    finally:
        if threads != torch.get_num_threads():
            torch.set_num_threads(threads)
    _check_time(deadline)
    plan = paired8.read(root/"plan.json")
    proof = paired8.read(root/"outcomes.json")
    if (plan["fixtures"] != fixtures or plan["models"]["paired"] != str(model)
            or plan["weights"] != paired8.PARENT_SHA or proof["verified_games"] != 24):
        raise ValueError("Evaluation returned different fixtures, model or game count")
    habits = habit_check.audit(root, "paired")
    result = habits["outcome"]
    change = [result["higher"], result["same"], result["lower"]]
    if (habits["pairs"] != 12 or sum(change) != 12
            or proof["results"]["base"]["wdl"] != habits["base_wdl"]
            or proof["results"]["paired"]["wdl"] != habits["candidate_wdl"]):
        raise ValueError("Paired comparison disagrees with verified outcomes")
    record = dict(version=version, seed=seed, root=str(root),
                  model=plan["model_hashes"]["paired"], parent=paired8.PARENT_SHA,
                  actor=paired8.ACTOR_SHA, style="standard", frame_limit=plan["frame_limit"],
                  plan_sha256=proof["plan_sha256"], verified_games=24,
                  base_wdl=habits["base_wdl"], candidate_wdl=habits["candidate_wdl"],
                  better_same_worse=change, alerts=habits["alerts"], automatic_promotion=False)
    _check_time(deadline)
    directory = paired8.OUT/"evaluations"
    directory.mkdir(exist_ok=True)
    path = directory/f"v{version:04d}-{root.name}.json"
    if path.exists():
        raise FileExistsError("Refusing to replace a paired evaluation")
    duel.write(path, dict(record, habits=habits))
    return dict(record, path=str(path), sha256=duel.digest(path))
