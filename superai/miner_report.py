"""Bounded, offline miner telemetry. Never used as a reward or bot input.

The CSV has a row per observed War Miner, not per callback without miners.
Truck serials follow positional matches and can split when cargo and position
change together. They are local tracks, not counts of distinct vehicles.
Deliveries are the logger's observed Unload transitions. A harvest order
does not establish the composition or actual proceeds of a later load.
"""

from bisect import bisect_right
import csv
import json
import math
import mmap
from pathlib import Path
import struct


HEADER = ("tick,frame,truck,x,y,cargo,mission,moving,dest_x,dest_y,unchanged,action,"
          "goal_x,goal_y,ore,gems,offers,refineries,delivered").split(",")
WINDOWS = (8192, 12032)
IDLE_AFTER = 8
ROW_BYTES = 4658 * 4


def _cash(path):
    """Read only the frame and balance fields of the v1 policy trajectory."""
    frames, credits = [], []
    if not path.exists():
        return frames, credits
    with path.open("rb") as f:
        if f.read(8) != b"RA2TRA01":
            raise ValueError("Unexpected steps.dat header")
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if (len(data) - 8) % ROW_BYTES:
                raise ValueError("Incomplete steps.dat record")
            for start in range(8, len(data), ROW_BYTES):
                t, amount = struct.unpack_from("<ff", data, start)
                if not math.isfinite(t) or not math.isfinite(amount):
                    raise ValueError("Invalid frame or credits")
                frame = round(t * 30000)
                if frame < 0 or (frames and frame <= frames[-1]):
                    raise ValueError("Unordered steps.dat frames")
                frames.append(frame)
                credits.append(round(amount * 5000))
    return frames, credits


def _fraction(n, total):
    return n / total if total else None


def summarize(folder):
    """Summarize miners.csv, with optional steps.dat balances.

    Windows include observations through the named frame. Idle means the
    *current* sample has eight consecutive unchanged position/cargo intervals
    outside Enter and Unload. No earlier samples are retroactively labelled.
    A reported moving flag alone cannot establish movement. Missing cargo or
    a gap in either the truck track or callback sequence breaks continuity.
    Idle fractions use known-cargo samples. Idle miner-frames sum observed
    frame deltas for qualifying intervals across miners, not wall time.
    """
    folder = Path(folder)
    frames, credits = _cash(folder / "steps.dat")
    samples = ticks = peak = last = 0
    deliveries = bales = 0
    visible = empty = cargo_sum = 0
    peak_cargo = None
    idle = idle_frames = longest = 0
    dock_wait = unloading = moving = changed_cells = 0
    actions = [0] * 5
    ore = gems = 0
    previous, current = {}, {}
    tick = frame = None
    milestones = {"first_unload": None, "third_unload": None}
    windows = {}

    def balance(at):
        # The trajectory is sampled less often than the CSV. Do not leak
        # the next balance into a delivery that occurred between samples.
        count = bisect_right(frames, at) if at is not None else len(frames)
        return dict(credits_frame=frames[count - 1] if count else None,
                    credits=credits[count - 1] if count else None)

    def snapshot(at):
        count = bisect_right(frames, at) if at is not None else len(frames)
        low = sum(c < 100 for c in credits[:count])
        return dict(
            samples=samples, ticks=ticks, peak_miners=peak, last_miners=last,
            last_miner_frame=frame, cargo_samples=visible, empty_cargo_samples=empty,
            empty_cargo_fraction=_fraction(empty, visible), peak_cargo=peak_cargo,
            mean_cargo=_fraction(cargo_sum, visible), deliveries=deliveries, bales=bales,
            idle_samples=idle, idle_fraction=_fraction(idle, visible), idle_miner_frames=idle_frames,
            longest_idle_frames=longest, dock_wait_samples=dock_wait, unloading_samples=unloading,
            moving_samples=moving, changed_cell_samples=changed_cells,
            harvest_orders=actions[1], ore_orders=ore, gem_orders=gems,
            unclassified_harvest_orders=actions[1]-ore-gems,
            stage_orders=actions[2], return_orders=actions[3], evade_orders=actions[4],
            movement_orders=sum(actions[2:]), cash_samples=count, near_empty_samples=low,
            near_empty_fraction=_fraction(low, count), **balance(at),
        )

    with (folder / "miners.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != HEADER:
            raise ValueError("Unexpected miners.csv header")
        for row in reader:
            if len(row) != len(HEADER):
                raise ValueError(f"Incomplete miner record on line {reader.line_num}")
            t, f, serial, x, y, cargo = map(int, row[:6])
            mission, in_motion = row[6], int(row[7])
            unchanged, action = int(row[10]), int(row[11])
            gem, delivered = int(row[15]), int(row[18])
            if (min(t, f, unchanged, delivered) < 0 or serial <= 0 or cargo < -1 or
                    action not in range(5) or gem not in (-1, 0, 1) or in_motion not in (0, 1)):
                raise ValueError(f"Invalid miner record on line {reader.line_num}")
            if t != tick:
                if tick is not None and (t < tick or f <= frame):
                    raise ValueError("Unordered miner observations")
                for cutoff in WINDOWS:
                    if f > cutoff and cutoff not in windows:
                        windows[cutoff] = snapshot(cutoff)
                previous = current if tick is not None and t == tick+1 else {}
                current = {}
                tick, frame, last = t, f, 0
                ticks += 1
            if f != frame or serial in current:
                raise ValueError("Inconsistent frame or duplicate miner within a callback")
            last += 1
            samples += 1
            peak = max(peak, last)
            moving += in_motion
            dock_wait += mission == "Enter" and not in_motion and cargo > 0
            unloading += mission == "Unload"
            if cargo >= 0:
                visible += 1
                empty += cargo == 0
                cargo_sum += cargo
                peak_cargo = cargo if peak_cargo is None else max(peak_cargo, cargo)
            old = previous.get(serial)
            eligible = cargo >= 0 and mission not in ("Enter", "Unload") and not delivered
            streak = run_frames = 0
            if old is not None:
                ox, oy, old_cargo, old_frame, allowed, streak_before, duration = old
                moved = x != ox or y != oy
                changed_cells += moved
                if eligible and allowed and not moved and cargo == old_cargo:
                    streak = min(unchanged, streak_before+1)
                    if streak >= IDLE_AFTER:
                        delta = f-old_frame
                        idle += 1
                        idle_frames += delta
                        run_frames = duration + delta
                        longest = max(longest, run_frames)
            current[serial] = (x, y, cargo, f, eligible, streak, run_frames)
            actions[action] += 1
            if action == 1:
                ore += gem == 0
                gems += gem == 1
            if delivered:
                deliveries += 1
                bales += delivered
                if deliveries in (1, 3):
                    name = "first_unload" if deliveries == 1 else "third_unload"
                    milestones[name] = dict(frame=f, tick=t, bales=delivered, **balance(f))

    for cutoff in WINDOWS:
        if cutoff not in windows:
            windows[cutoff] = snapshot(cutoff)
    return dict(snapshot(None), **milestones, early_idle_fraction=windows[12032]["idle_fraction"],
                by_8192=windows[8192], by_12032=windows[12032])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(summarize(parser.parse_args().folder), indent=2, allow_nan=False))
