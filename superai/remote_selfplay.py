"""Independent paired self-play from one published Ice 8M checkpoint."""
import argparse
from functools import partial
import msvcrt
from pathlib import Path
import shutil

import torch

import arena
import battle8
import battle_host
import country_league
import duel
import ice8
import ice_start
import match_slots
import paired8
import retention
import selfplay8
import stall_cost
import train


OUT = duel.RUNS / "ice-remote-v0036"
SEED = 24_600_000
BATCH = 32


def fixture(version, index):
    if version < 0 or index // BATCH != version:
        raise ValueError("Bad remote fixture index")
    i = index % BATCH
    mirror = version == 0 or i < 16
    if mirror:
        # One unique seed, two current policies and two shrouded observations.
        a, b = divmod(i % 16, 4)
        slot, swap = i, bool((a + b + version + i // 16) % 2)
        prior, side = version, 6
        style = paired8.STYLES[b] if i < 16 else "standard"
        other = paired8.STYLES[(a + version) % 4]
    else:
        # Each historical policy plays a full pair with the same country.
        pair, reverse = divmod(i - 16, 2)
        slot, swap = 16 + pair, bool(reverse)
        side = country_league.COUNTRIES[(pair + version - 1) % 8]
        prior = (version - 1 - pair % min(4, version) if pair < 4
                 else (pair - 4) * (version - 1) // 4)
        style = other = "standard"
    return dict(kind="selfplay", map="ice", seed=SEED + 100000 + BATCH * version + slot,
                swap=swap, enemy="Snapshot", enemy_side=side, enemy_run=OUT.name,
                enemy_version=prior, style=style, enemy_style=other)


def stock_match(folder, p, q, room, seed, swap, **kwargs):
    """Keep the original Arena host and require a fresh verifier replay on every game."""
    if room != "ice" or p["side"] != 6 or p["bot"] != "Learner" or q["bot"] != "Snapshot":
        raise ValueError("Invalid Ice pairing")
    with match_slots.slot() as slot:
        result = arena.run(folder, p, q, room, seed, swap, verify=True, **kwargs)
    if not result["fault"]:
        if not result["verified"]:
            raise ValueError("Unverified self-play result")
        manifest = battle8.read(folder / "match/manifest.json")["bots"]
        duel.write(folder / battle_host.RECEIPT, dict(
            schema="stock-ice-v1", slot=slot, verified_at_return=result["verified"],
            fault=result["fault"], state=result["stateHash"], seed=seed,
            actors={name: manifest[name]["sha256"] for name in ("Learner", "Snapshot")},
            replay=duel.digest(arena._replay(folder)), verification=duel.digest(folder / "verify.log")))
    return result


class RemoteLeague(battle8.BattleIce):
    initial_policy = "e48aa5d9cd23a867022b2c6e0152db10f43267de2ceb76b7860cd831502d4baa"
    learner = ice_start.StarterLearner
    round_reserve = staticmethod(paired8.PairedIce.round_reserve)
    teach = staticmethod(paired8.PairedIce.teach)

    def __init__(self, actor, source):
        super().__init__(actor, source)
        self.source = source
        self.book_sha = duel.digest(source.with_suffix(".book"))
        self.guard = None
        self.models = {}

    def settings(self):
        settings = ice8.FixedIce.settings(self)
        del settings["source_version"]
        return dict(settings, selfplay=True, experiment="remote-ice-v1", battle_actor=self.reader["actor"],
                    flags=list(selfplay8.FLAGS), verify_every_game=True, frame_limit=arena.FRAME_LIMIT,
                    countries=list(country_league.COUNTRIES), schedule="first-mirrors-then-pairs-v1",
                    initial_policy=self.initial_policy, trainer_sha=duel.digest(__file__))

    def prepare(self, player, path, seed):
        super().prepare(player, path, seed)
        player["args"].extend(selfplay8.rapid8.FLAGS)
        player["match_runner"] = stock_match

    def expected(self, state, game):
        version = game["enemy_version"]
        if not 0 <= version <= state["version"] or game["enemy_run"] != OUT.name:
            raise ValueError("Unknown remote snapshot")
        return state["history"][version - 1]["sha256"] if version else self.initial_policy

    def selfplay_opponent(self, p, folder, state, version, index):
        game = fixture(version, index)
        prior = game["enemy_version"]
        dual = prior == version
        model = train.policy_path(OUT, prior)
        expected = self.expected(state, game)
        if version != state["version"] or dual != (state["sha256"] == expected):
            raise ValueError("Invalid on-policy pairing")
        if self.models.get(prior) != expected:
            if duel.digest(model) != expected or duel.digest(model.with_suffix(".book")) != self.book_sha:
                raise ValueError("Changed historical snapshot")
            self.models[prior] = expected
        self.checkpoint = train.policy_path(OUT, version).with_suffix(".pt")
        self.checkpoint_sha = state["checkpoint_sha256"]
        args = p["args"]
        args[args.index("--seed") + 1] = str(game["seed"] ^ selfplay8.LEARNER)
        args.extend(paired8.style_flags(game["style"]))
        q = duel.player(model, game["enemy_side"], name="Snapshot", seed=game["seed"] ^ selfplay8.OTHER,
                        rollout=folder / "mirror.dat" if dual else None)
        q["exe"] = p["exe"]
        q["args"].extend([*selfplay8.FLAGS, "--book", str(folder / "sample.book"),
                          "--short-game", str(folder / "mirror-sales.txt"),
                          *paired8.style_flags(game["enemy_style"])])
        if dual:
            q["args"].extend(["--influence", str(folder / "mirror-influence.csv"),
                              "--squad-log", str(folder / "mirror-squad.csv")])
        pins = dict(policy=state["sha256"], enemy_policy=expected, book=self.book_sha, actor=self.reader["sha"])
        players = [{k: seat[k] for k in ("bot", "exe", "side", "args")} for seat in (p, q)]
        p["record_episode"] = partial(paired8.attach, game=game, players=players, pins=pins, dual=dual)
        return q, game["seed"], game["swap"]

    def validate_selfplay(self, state, version, first, rows):
        if len(rows) != BATCH or first != BATCH * version or state["version"] != version:
            raise ValueError("Incomplete remote round")
        seen = set()
        for index, row in enumerate(rows, first):
            g = fixture(version, index)
            dual = g["enemy_version"] == version
            if (any(row[k] != v for k, v in g.items()) or row["verified"] is not True
                    or row["policy"] != state["sha256"] or row["enemy_policy"] != self.expected(state, g)
                    or dual != (row["policy"] == row["enemy_policy"])
                    or dual != ("mirror" in row) or row["seat"] != ("p2" if g["swap"] else "p1")
                    or row["score"] not in (0, .5, 1)):
                raise ValueError("Unverified or off-policy match")
            seen.add(row["telemetry"]["steps"])
            if dual:
                other = row["mirror"]
                if (other["score"] != 1 - row["score"] or other["seat"] != ("p1" if g["swap"] else "p2")
                        or other["decisions"] != (row["frames_played"] + 127) // 128):
                    raise ValueError("Invalid mirror seat")
                seen.add(other["steps"])
        if len(seen) != (64 if version == 0 else 48):
            raise ValueError("Duplicate or missing trajectories")

    def load_guard(self, net, episodes):
        # Reconstruct the same observation prefixes after a restart. No earlier
        # return or recorded action is ever used as an on-policy training target.
        if self.checkpoint.stem == "v0000":
            samples = episodes[:8]
        else:
            samples = []
            for row in battle8.read(OUT / "v0001.json")["games"][:8]:
                steps = Path(row["out"]) / "steps.dat"
                if (steps.parent.parent != OUT / "games" or not row["verified"]
                        or row["policy"] != self.initial_policy or duel.digest(steps) != row["telemetry"]["steps"]):
                    raise ValueError("Changed retention history")
                samples.append(duel.read_steps(steps, row["score"]))
        histories = [dict(x=e["x"], mask=e["mask"], head_active=e["mask"].sum(-1) > 1) for e in samples]
        reference = self.learner(net.device, SEED).load(self.source)
        self.guard = retention.Guard(histories, reference, reference)

    def fit(self, net, episodes):
        if duel.digest(self.checkpoint) != self.checkpoint_sha:
            raise ValueError("Previous checkpoint changed")
        if self.guard is None:
            self.load_guard(net, episodes)
        games = [{k: v for k, v in ep.items() if k != "mirror"} for ep in episodes]
        games.extend(ep["mirror"] for ep in episodes if "mirror" in ep)
        if len(games) != (64 if self.checkpoint.stem == "v0000" else 48):
            raise ValueError("Unexpected seat count")
        games = [stall_cost.apply(ep, ep["stalls"]) for ep in games]
        stats = retention.guarded_fit(net, battle8.BattleIce.fit, games, self.guard,
                                      lambda: net.load(self.checkpoint))
        stats.update(trajectories=len(games), episodes=len(episodes),
                     stalled_cells=sum(ep["stalls"]["stalled_cells"] for ep in games),
                     penalized_windows=sum(len(ep["stalls"]["windows"]) for ep in games),
                     stall_cost=sum(ep["stalls"]["cost"] for ep in games),
                     extra_decisions=sum(len(ep["x"]) for ep in games[len(episodes):]))
        return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=128)
    parser.add_argument("--minutes", type=float, default=480)
    parser.add_argument("--workers", type=int, default=BATCH)
    parser.add_argument("--actor", type=Path)
    args = parser.parse_args()
    paired8.budget(args.rounds, args.minutes, args.workers)
    torch.set_num_threads(2)
    actor = args.actor or Path((arena.RUNTIME / "ice-actor.txt").read_text(encoding="utf-8-sig").strip())
    source = duel.RUNS / "hf-v0036/ice-8m.pt"
    with (arena.RUNTIME / "campaign.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            parser.error(f"Cannot lock the trainer. Check for another running campaign. {exc}")
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable. Check the NVIDIA driver and PyTorch installation.")
        if shutil.disk_usage(arena.RUNTIME).free < 21 * 2**30:
            parser.error("Keep at least 21 GiB free for training.")
        if (OUT / "STOP").exists():
            parser.error("Remove runs/ice-remote-v0036/STOP to resume self-play")
        fixed = RemoteLeague(actor.resolve(strict=True), source)
        if (fixed.parent != "99da084ad4a84bec7df69a1503bdc88921092ceca65a3dba5a33e7a3ac30df90"
                or fixed.book_sha != "fa79e67b68167e925c538012558325c31fc3af7bdba295d0932fb62ceec2009c"):
            raise ValueError("Expected published v0036 and its opening book")
        resume = (OUT / "state.json").exists()
        train.train(argparse.Namespace(
            out=OUT, resume=resume, fixed=fixed, init=None if resume else source, actor=actor,
            book=source.with_suffix(".book"), side=6, seed=SEED, batch=BATCH, ice_blocks=1,
            workers=args.workers, minutes=args.minutes, rounds=args.rounds, streaming=False,
            device="cuda", demos=0, curriculum=True, evolve=True, ice_focus=True, ice_only=True,
            exploit=None, specialist=None))


if __name__ == "__main__":
    main()
