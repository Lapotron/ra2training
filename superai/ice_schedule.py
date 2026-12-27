"""Overlap spare simulation slots with the fixed incumbent side of the paired test."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
import time

from ice_runner import OUT, WORKERS, match
import league_v2 as league


def priority(pair):
    # The second external client is the dominant cost even on short maps.
    # Retain the declared game order when costs tie. No test scores are inputs.
    i, game = pair
    short = game["map"] in ("dune", "hail-mary")
    return (
        game["enemy"] not in ("ares", "frozen", "baseline"),
        short,
        not game["map"].startswith("ice"),
        i,
    )


def benchmark_task(game, state, role):
    original = role == "incumbent"
    ref = state["incumbent" if original else "latest"]
    version = int(ref["name"][1:]) if original else state["progress"]["round"]
    return dict(game, role=role, round=version, policy=ref)


class SpareSlots:
    """Queue one incumbent game per available slot, with a two-game cap.

    Jobs already running can finish across batch boundaries. The cross-process
    slot guard includes verification, exhibitions and both pools. Only the
    number of completed fixtures is reported to the trainer, never outcomes.
    """

    def __init__(self, state):
        self.cancel = Event()
        self.pool = ThreadPoolExecutor(2)
        self.running = []
        self.completed = 0
        self.pending = []
        self.until = state["progress"]["started"] + 4200
        for g in league.comparison():
            task = benchmark_task(g, state, "incumbent")
            key = f"incumbent-{task['round']}-{g['seed']}-{int(g['swap'])}.json"
            if (OUT / "receipts" / key).exists():
                self.completed += 1
            else:
                self.pending.append(task)

    def fill(self, remaining):
        for future in self.running.copy():
            if future.done():
                future.result()
                self.running.remove(future)
                self.completed += 1
        if remaining <= 0 or time.time() + 150 >= self.until or (OUT / "STOP").exists():
            return self.completed
        capacity = min(2, WORKERS - remaining)
        while self.pending and len(self.running) < capacity:
            task = self.pending.pop(0)
            self.running.append(self.pool.submit(match, task, self.cancel))
        return self.completed

    def close(self):
        if self.cancel.is_set():
            return
        self.cancel.set()
        self.pool.shutdown(wait=True)
        for future in self.running:
            try:
                future.result()
            except InterruptedError:
                pass
