"""Opponent/map assignments belong to the referee, never the policy."""

from dataclasses import dataclass
import arena


@dataclass(frozen=True)
class Scenario:
    label: str
    file: str
    starts: tuple[int, int]
    center: tuple[int, int]


# The rally is derived from the public map dimensions. The actor does not get
# an enemy spawn coordinate. Keep all rooms in standard YR Battle.
TRAIN_MAPS = ("dune", "hail-mary", "ice", "blood-feud", "alamo", "ridge", "ice-north")
TEST_MAPS = ("dune", "hail-mary", "ice")
TRANSFER_MAPS = ("egypt", "patrol", "urban", "ice-cross")
EXTRA = (
    Scenario("blood-feud", "BLDFEUD.MAP", (0, 1), (56, 56)),
    Scenario("alamo", "XMP29U2.MAP", (0, 1), (60, 60)),
    Scenario("ridge", "XDEADMAN.MAP", (0, 1), (67, 67)),
    Scenario("ice-north", "XMP32S8.MAP", (1, 2), (100, 100)),
    Scenario("patrol", "DUNEPATR.MAP", (0, 1), (56, 56)),
    Scenario("urban", "XMP06T2.MAP", (0, 1), (52, 52)),
    Scenario("ice-cross", "XMP32S8.MAP", (4, 7), (100, 100)),
)
TRAIN_SIDES = (0, 6, 9, 1, 8, 9, 4, 7, 9)
TRANSFER_SIDES = (2, 5, 9)


def register():
    for room in EXTRA:
        arena.MAPS[room.label] = (room.file, room.starts, room.center)
    if set(TRAIN_MAPS).intersection(TRANSFER_MAPS):
        raise ValueError("Transfer maps cannot be used for training")
    train_pairs = {(arena.MAPS[m][0], frozenset(arena.MAPS[m][1])) for m in TRAIN_MAPS}
    if any((arena.MAPS[m][0], frozenset(arena.MAPS[m][1])) in train_pairs for m in TRANSFER_MAPS):
        raise ValueError("Held-out starting pair leaked into training")


def assignment(index):
    # Each block of 42 games covers both starts and three factions on seven
    # training rooms. Specific countries rotate between blocks.
    cycle, offset = divmod(index, 42)
    name = TRAIN_MAPS[offset % len(TRAIN_MAPS)]
    f = (index + cycle) % 3
    side = TRAIN_SIDES[f + 3 * ((index // 3 + cycle) % 3)]
    return name, side, bool(offset % 2)
