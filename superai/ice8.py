"""Default Ice training, isolated from the legacy campaign and its evaluations."""
import argparse
import json
import msvcrt
from pathlib import Path

import numpy as np
import torch

import arena
import campaign
import head_credit
from duel import digest, RUNS
import league_pilot
import match_slots
import train
import v1_cuda
from wide_policy import HEADERS, widened, export_width

OUT = RUNS / "ice-8m"
HIDDEN = 1536
PARAMETERS = 7_847_173
PARENT = 93
RATE = 2e-4
ACTOR = arena.RUNTIME / "campaign-io/e51f01a9d7/frontier-io.exe"
FLAGS = ("--squads", "--contact-guard", "--miner-guard", "--economy-policy")


class IceLearner(v1_cuda.Learner):
    checkpoint_format = HEADERS[HIDDEN]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._expand(self.model)

    def _expand(self, model):
        self.model = widened(model, HIDDEN, self.seed)
        if sum(p.numel() for p in self.model.parameters()) != PARAMETERS:
            raise ValueError("Wrong network dimensions")
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=RATE, fused=self.accelerated)

    def warm_start(self, checkpoint):
        parent = v1_cuda.Learner(self.device, self.seed).load(checkpoint)
        # Expand the weights only. Adam state and exploration are independent.
        self._expand(parent.model)

    def export(self, path):
        export_width(self.model, path)


class FixedIce:
    learner = IceLearner
    credit = "iraq-budget-heads-v1"

    @staticmethod
    def fit(net, episodes):
        # With this exact Iraq budget controller, spend() replaces production()
        # and never reads composition. Keep all four sampled actions for replay
        # and the behavior check, then remove the unused head from PPO.
        if "--economy-policy" not in FLAGS:
            raise ValueError("Review credit before changing the spending controller")
        tagged = []
        for ep in episodes:
            gate = np.asarray(ep["mask"]).sum(axis=-1) > 1
            gate[:, 1] = False
            tagged.append(dict(ep, head_active=gate))
        return head_credit.fit(net, tagged, disabled=(1,))

    def __init__(self, actor, source):
        self.book = source.with_suffix(".book").read_bytes()
        self.parent = digest(source.with_suffix(".pt"))
        self.reader = dict(actor=str(actor), sha=digest(actor), hidden=HIDDEN)
        manifest = json.loads(actor.with_name("field.json").read_text(encoding="utf-8-sig"))
        pins = {Path(r["Path"]):r["Hash"].lower() for r in manifest["hashes"]}
        if (manifest["flags"] != [f"/DEXPERIMENTAL_GRU={HIDDEN}"] or
                pins.get(actor) != self.reader["sha"] or not self.book.startswith(b"RA2OPEN2 ")):
            raise ValueError("Expected a pinned wide actor and a six-context opening book")

    def settings(self):
        return dict(hidden=HIDDEN, parameters=PARAMETERS, lr=RATE, frozen_book=True,
                    flags=list(FLAGS), parent=self.parent, source_version=PARENT)

    def copy_book(self, path):
        path.write_bytes(self.book)

    def prepare(self, player, path, seed):
        self.copy_book(path)
        # Use an independent sampling stream. Scenario numbers never enter the model.
        args = player["args"]
        args[args.index("--seed")+1] = str(seed ^ 0x39A40DB3)
        args.extend(FLAGS)
        player["verify_outcomes"] = True


def run(actor, rounds, minutes, workers, resume):
    if not 1 <= workers <= match_slots.WORKERS or not 1 <= rounds <= 24 or not 0 < minutes <= 120:
        raise ValueError("Invalid local run budget")
    source = league_pilot.model(PARENT)
    fixed = FixedIce(actor, source)
    with (arena.RUNTIME / "campaign.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if campaign.trainer() is not None:
            raise RuntimeError("Wait for the previous campaign checkpoint")
        existing = (OUT/"state.json").is_file()
        if existing and not resume:
            raise ValueError("Use --resume to continue the saved model")
        if resume:
            (OUT/"STOP").unlink(missing_ok=True)
        mode = "resume" if existing else f"initialize from v{PARENT}"
        print(f"Ice 8M | {PARAMETERS:,} parameters | {mode} | fixed openings | {rounds} rounds",flush=True)
        train.train(argparse.Namespace(
            out=OUT, resume=existing, fixed=fixed, init=None if existing else source.with_suffix(".pt"),
            actor=actor, book=source.with_suffix(".book"), side=6, seed=5_810_000, batch=14, ice_blocks=3,
            workers=workers, minutes=minutes, rounds=rounds, streaming=False, device="cuda", demos=12,
            curriculum=True, evolve=True, ice_focus=True, ice_only=True, exploit=None, specialist=None))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--actor",type=Path,default=ACTOR)
    p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--minutes",type=float,default=120)
    p.add_argument("--workers",type=int,default=match_slots.WORKERS)
    a = p.parse_args()
    run(a.actor.resolve(strict=True),a.rounds,a.minutes,a.workers,a.resume)
