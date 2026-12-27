"""Ice-heavy sampling for Iraq, keeping the country and start holdouts intact."""

import terrain_pool as terrain

OTHER = tuple(m for m in terrain.TRAIN_MAPS if m not in ("ice", "ice-north"))


def assignment(index):
    # 24 standard and 6 northern Ice games per 42, plus 12 rotating other games.
    # Every block of six visits to any one room contains all three factions at both starts.
    batch, slot = divmod(index, 14)
    if slot < 8:
        room, visit = "ice", 8 * batch + slot
    elif slot < 10:
        room, visit = "ice-north", 2 * batch + slot - 8
    else:
        visit, i = divmod(4 * batch + slot - 10, len(OTHER))
        room = OTHER[i]
    block, seat_faction = divmod(visit, 6)
    faction = (seat_faction + block) % 3
    side = terrain.TRAIN_SIDES[faction + 3 * (block % 3)]
    return room, side, seat_faction >= 3
