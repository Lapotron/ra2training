"""Link direct owner orders in an already validated VERA v7 replay.

Only command frames are returned. A matching chain is evidence of an attempt,
not a confirmation of the unit classes, passenger manifest, or change of owner.
"""
from collections import Counter, defaultdict
from struct import unpack_from


def _direct_batches(data, owner):
    """Direct orders grouped by command time and target, excluding plans."""
    for tick in data["ticks"]:
        batches = defaultdict(set)
        for cmd in tick["commands"]:
            if cmd["owner"] != owner:
                continue
            sync = cmd["payload"].get("SynchronizedRecord")
            if sync is None:
                continue
            record = bytes(sync["record"])
            if len(record) != 111 or record[2] != owner:
                raise ValueError("Unexpected owner command envelope")
            if record[0] not in (4, 9) or record[11] != 52 or (record[0] == 4 and record[29]):
                continue
            actor = unpack_from("<i", record, 7)[0]
            mission = record[12] if record[0] == 4 else None
            key = (cmd.get("execute_tick"), mission, unpack_from("<iBiB", record, 14))
            batches[key].add(actor)
        for (_, mission, target), party in batches.items():
            yield tick["tick"], mission, target, frozenset(party)


def regroup_sequences(data, owner):
    """Find exact parties of four or more ordered to attack, move and enter.

    Each member must receive the same direct orders. An intervening split
    invalidates the link. A later attack counts as a return only if all of
    that party are in it. Destination kind 52 proves an object reference
    only. These retrospective links must never be used as observations.
    """
    sequences, last, waiting = [], {}, defaultdict(list)
    visits = Counter()
    for frame, mission, target, party in _direct_batches(data, owner):
        _, kind, destination, dest_kind = target
        previous = last.get(next(iter(party)))
        united = (previous is not None and previous[0] == party
                  and all(last.get(actor) is previous for actor in party))
        current = None
        if mission == 1 and kind == 52 and dest_kind == 0 and len(party) >= 4:
            # Index outstanding groups by one member. A partial return must
            # not hide a subsequent attack by the full group.
            for actor in party:
                for members, item in waiting.pop(actor, ()):
                    if item["enter"] < frame and members <= party:
                        item.update(next_attack=frame, returning=len(members), next_size=len(party))
                    else:
                        waiting[actor].append((members, item))
            current = (party, frame, None)
        elif mission == 2 and dest_kind == 11 and united and previous[1] < frame:
            current = (party, previous[1], frame)
        elif mission == 7 and kind == 0 and dest_kind == 52:
            if united and previous[2] is not None and previous[2] < frame and destination not in party:
                item = dict(size=len(party), attack=previous[1], move=previous[2],
                            enter=frame, prior_enters=visits[destination],
                            next_attack=None, returning=0, next_size=None)
                sequences.append(item)
                waiting[next(iter(party))].append((party, item))
            visits[destination] += 1
        for actor in party:
            last[actor] = current
    return sequences


def transport_sequence(data, owner):
    """Find the first enter, move, attack, deploy, same-target capture sequence.

    VERA sim/command.rs uses a 7-byte envelope and five-byte object tokens.
    Capture also represents ordinary garrison clicks, so require both links.
    """
    entered = {}
    routes = {}
    for tick in data["ticks"]:
        frame = tick["tick"]
        for cmd in tick["commands"]:
            if cmd["owner"] != owner:
                continue
            sync = cmd["payload"].get("SynchronizedRecord")
            if sync is None:
                continue
            record = bytes(sync["record"])
            if len(record) != 111 or record[2] != owner:
                raise ValueError("Unexpected owner command envelope")
            # Direct MegaMission and Deploy only. Planned orders may never run.
            opcode = record[0]
            if opcode not in (4, 9) or record[11] != 52 or (opcode == 4 and record[29]):
                continue
            actor = unpack_from("<i", record, 7)[0]
            mission = record[12] if opcode == 4 else None
            target, target_kind, destination, dest_kind = unpack_from("<iBiB", record, 14)
            prior = entered.pop(actor, None)
            if mission == 7 and target_kind == 0 and dest_kind == 52 and actor != destination:
                # A new boarding attempt starts a fresh route for this carrier.
                if destination not in routes or routes[destination]["enter"] != frame:
                    routes[destination] = dict(enter=frame, moves=[])
                entered[actor] = destination, frame
            elif mission == 8 and prior and target_kind == 0 and dest_kind == 52:
                carrier, start = prior
                route = routes.get(carrier)
                if (route and route["enter"] == start and route.get("object") == destination
                        and "deploy" in route and route["deploy"] < frame):
                    return dict(enter=start, moves=route["moves"], attack=route["attack"],
                                deploy=route["deploy"], capture=frame)

            route = routes.get(actor)
            if not route or frame <= route["enter"]:
                continue
            if "deploy" in route:
                # Require the passenger order before the carrier starts another job.
                del routes[actor]
            elif mission == 2 and dest_kind == 11:
                route["moves"].append(frame)
            elif (mission == 1 and target_kind == 52 and dest_kind == 0 and
                  route["moves"] and route["moves"][0] < frame):
                route.update(attack=frame, object=target)
            elif opcode == 9 and "attack" in route and route["attack"] < frame:
                route["deploy"] = frame
            else:
                del routes[actor]
    return None
