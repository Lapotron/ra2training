"""Build the wide actor with the learned infantry maneuver outside pinned leagues."""
import json
from pathlib import Path
import subprocess

import arena
import duel


MARK = arena.RUNTIME / "tactics-player.json"
SOURCES = ("main.cpp", "strategy.hpp", "squad.hpp", "roll_tactics.hpp", "roll_values.hpp")


def validate(actor):
    root = arena.RUNTIME / "campaign-io"
    if actor.resolve(strict=True) != actor or actor.parent.parent != root or actor.name != "frontier-io.exe":
        raise ValueError("Expected the locally built 8M actor")
    manifest = json.loads(actor.with_name("field.json").read_text(encoding="utf-8-sig"))
    pins = {Path(row["Path"]): row["Hash"].lower() for row in manifest["hashes"]}
    if (manifest["flags"] != ["/DEXPERIMENTAL_GRU=1536"] or
            any(pins.get(p) != duel.digest(p) for p in
                (actor, *(arena.ROOT / "agent" / name for name in SOURCES)))):
        raise ValueError("The tactical player is missing or out of date")
    return actor


def actor():
    if MARK.is_file():
        data = json.loads(MARK.read_bytes())
        path = Path(data["actor"])
        if path.is_file() and duel.digest(path) == data["sha256"]:
            try:
                return validate(path)
            except ValueError:
                pass
    print("Building the tactical Iraq player and checking squad orders...", flush=True)
    command = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "RemoteSigned", "-Command",
               "$ErrorActionPreference='Stop'; & .\\windows\\training-tools.ps1; "
               "& .\\build-campaign-io.ps1 -GruWidth 1536"]
    result = subprocess.run(command, cwd=arena.ROOT, stdout=subprocess.PIPE, text=True)
    if result.returncode:
        raise RuntimeError(result.stdout[-1600:])
    path = validate(Path(result.stdout.strip().splitlines()[-1]))
    duel.write(MARK, dict(actor=str(path), sha256=duel.digest(path)))
    return path


if __name__ == "__main__":
    print(actor())
