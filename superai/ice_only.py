"""Standard Ice campaign fixtures, indexed independently of the legacy map mix."""

from pathlib import Path
import hashlib

import arena


COUNTRIES = ((0, 4), (6, 8, 7), (9,))  # America/Britain, Iraq/Russia/Cuba, Yuri
ROOM = ("XMP32S8.MAP", (0, 6), (100, 100))


def assignment(offset):
    """Every six games cover three factions at both starts, independent of batch size."""
    if type(offset) is not int or offset < 0:
        raise ValueError("Invalid standard Ice fixture index")
    pair, seat = divmod(offset, 2)
    cycle, faction = divmod(pair, len(COUNTRIES))
    countries = COUNTRIES[faction]
    return "ice", countries[cycle % len(countries)], bool(seat)


def plan(state):
    """Pin the transition without changing the checkpoint or the old schedule."""
    if arena.MAPS["ice"] != ROOM:
        raise ValueError("Standard Ice map or starting positions changed")
    history = [r for r in state["history"] if r["stage"] == "ppo"]
    number = state.get("ice_only", {}).get("version", state["version"] + 1)
    if type(number) is not int or not 1 <= number <= state["version"] + 1:
        raise ValueError("Invalid Ice-only transition")
    start = sum(r["episodes"] for r in history if r["version"] < number)
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    mode = dict(version=number, start=start, seed=state["settings"]["seed"] + 100000 + start, sha256=sha)
    if state.get("ice_only", mode) != mode or any(
        (r.get("ice_only_sha256") != (sha if r["version"] >= number else None))
        or (r["version"] >= number and r.get("ice_games") != r["episodes"]) for r in history
    ):
        raise ValueError("Standard Ice schedule or transition changed")
    return mode


def fixture(mode, index):
    offset = index - mode["start"]
    seed = mode["seed"] + offset
    if not 1 <= seed < 700_000_000:  # development and qualification occupy higher ranges
        raise ValueError("Standard Ice training seed out of range")
    return (*assignment(offset), seed)


def validate(mode, first, rows):
    """Reject a mixed or reordered batch before learning or updating the book."""
    for index, row in enumerate(rows, first):
        observed = (row["map"], row["enemy_side"], row["swap"], row["seed"])
        if (observed != fixture(mode, index) or row["enemy"] != "native-brutal"
                or row["kind"] != "brutal"):
            raise ValueError("Unexpected standard Ice training game")
