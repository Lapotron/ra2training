"""Open a verified replay in the matching viewer, or play a new exhibition locally."""

import argparse
from datetime import datetime
import json

import arena
import catalog
import challenge
import terrain_pool
import replay_viewer
from duel import brief, digest, player, SIDES

RUNS = arena.ROOT / "runs"


def recorded(out, key=None):
    for row in catalog.records(out):
        if key and row["id"] != key:
            continue
        if not key and (row["score"] != 1 or row["enemy"] == "baseline"):
            continue
        path = (out / row["folder"]).resolve()
        if not path.is_relative_to(out.resolve()):
            raise ValueError("Invalid replay path")
        rel = "match/replays/round-1.json"
        if digest(path / rel) != row["evidence"][rel]:
            raise ValueError("Saved replay differs from the verified file")
        return path
    raise FileNotFoundError("No matching verified game. Check the benchmark records.")


def current_player(pilot):
    manifest = RUNS / "ice-v2" / "champion.json"
    if not pilot and manifest.exists():
        from ice_runner import frozen, load

        ref = load(manifest)
        print("Playing deployed champion", ref["name"])
        return frozen(ref)
    campaign = RUNS / "campaign"
    if not pilot and (campaign / "state.json").exists():
        state = json.loads((campaign / "state.json").read_text())
        path = campaign / f"v{state['version']:04d}.bin"
        exe = arena.RUNTIME / "frontier.exe"
        if (
            digest(exe) != state["settings"]["player"]
            or digest(path) != state["sha256"]
            or digest(path.with_suffix(".book")) != state["book_sha256"]
        ):
            raise ValueError("Checkpoint changed")
        print("Playing", path.stem, "from the campaign")
        return challenge.policy(exe, path, path.with_suffix(".book"))
    if not pilot and (RUNS / "general/v0001.bin").exists():
        return challenge.policy(
            arena.RUNTIME / "expedition.exe", RUNS / "general/v0001.bin", RUNS / "books/first.book"
        )
    return player(RUNS / "openings/v0002.bin")


def latest_ice():
    """Use the most recently verified Ice game, regardless of who won."""
    folder = RUNS / "campaign" / "development"
    for dev in sorted(folder.glob("v*"), key=lambda p: int(p.name[1:]), reverse=True):
        rows = [r for r in catalog.records(dev) if r["map"] == "ice"]
        if rows:
            row = max(rows, key=lambda r: (dev / (r["id"] + ".json")).stat().st_mtime_ns)
            print("Ice", dev.name, row["enemy"], row["id"], "score", row["score"])
            return recorded(dev, row["id"])
    raise FileNotFoundError("No verified Ice evaluation yet")


def ice_win():
    """Keep this training highlight separate from the evaluation records."""
    from benchmark import _evidence

    game = RUNS / "campaign" / "games" / "0005-09-0c6661"
    proof = json.loads((game / "verified-win.json").read_text())
    result = arena._results(game)
    if (
        not proof["verified"]
        or proof["evidence"] != _evidence(game)
        or not result["nativeBrutalVerified"]
        or result["winner"] != "p1"
        or result["stateHash"] != "f7fae7960e57a7ba"
    ):
        raise ValueError("Ice win does not match the verified recording")
    print("Training replay | Ice north | Iraq vs Brutal America | seed 610065")
    return game


def main():
    terrain_pool.register()
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group()
    group.add_argument("--replay", help="Qualification record ID, e.g. 900000020-0")
    group.add_argument("--new", action="store_true", help="Play a fresh game, then watch it")
    group.add_argument("--ice", action="store_true", help="Watch the latest verified Ice evaluation")
    group.add_argument("--ice-win", action="store_true", help="Watch the first verified Ice training win")
    p.add_argument("--pilot", action="store_true", help="Use the original pilot")
    p.add_argument("--map", choices=arena.MAPS, default="dune")
    p.add_argument("--enemy", type=int, choices=SIDES, default=9)
    p.add_argument("--seed", type=int, default=98765)
    p.add_argument("--swap", action="store_true")
    p.add_argument("--no-window", action="store_true")
    args = p.parse_args()
    if args.ice_win:
        out = ice_win()
    elif args.ice:
        out = latest_ice()
    elif args.new:
        candidate = current_player(args.pilot)
        out = RUNS / datetime.now().strftime("show-%Y%m%d-%H%M%S-%f")
        print("Playing a headless match. The replay will open after verification.", flush=True)
        from ice_runner import slot

        with slot():
            row = arena.run(
                out, candidate, player("native-brutal", args.enemy),
                args.map, args.seed, swap=args.swap, verify=True,
            )
        print(json.dumps(brief(row), indent=2))
        if row["fault"] or not row["verified"] or not row.get("nativeBrutalVerified"):
            raise SystemExit(1)
    else:
        if args.replay:
            out = recorded(catalog.folder(RUNS, args.replay), args.replay)
        elif not args.pilot and (RUNS / "transfer" / "summary.json").exists():
            out = recorded(RUNS / "transfer")
        else:
            out = recorded(RUNS / "qualification")
    print(out)
    if not args.no_window:
        raise SystemExit(replay_viewer.watch(out).wait())


if __name__ == "__main__":
    main()
