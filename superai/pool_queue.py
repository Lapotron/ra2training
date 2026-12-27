"""In-memory leases for one synchronous batch of Arena games."""
from collections import Counter, OrderedDict, deque
from copy import deepcopy
from dataclasses import dataclass
import math
import re
import secrets
import threading
import time


_WORKER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


def check_worker(worker: str) -> None:
    if not isinstance(worker, str) or not _WORKER.fullmatch(worker):
        raise ValueError("Expected a worker ID of 1 to 64 ASCII letters, digits, dots, underscores "
                         "or hyphens starting with a letter or digit")


@dataclass(slots=True)
class _Lease:
    worker: str
    spec: dict
    until: float
    started: float


class LeaseQueue:
    """Keep each job in exactly one of pending, leased, verifying or done.

    Worker names are public labels. The coordinator authenticates callers.
    Once begin() succeeds the coordinator must call finish(), even on errors.
    Verification can outlast the lease and is never interrupted by reclamation.
    """

    def __init__(self, rows: list[dict], lease_seconds=120, *, clock=time.monotonic):
        if (type(lease_seconds) not in (int, float) or not math.isfinite(lease_seconds)
                or lease_seconds <= 0):
            raise ValueError("Expected a positive finite lease duration")
        self._pending = deque()
        jobs = set()
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("job"), str) or not row["job"].strip():
                raise ValueError("Expected a nonempty string job ID")
            if row["job"] in jobs:
                raise ValueError("Duplicate job ID")
            jobs.add(row["job"])
            self._pending.append(deepcopy(row))
        self._total = len(jobs)
        self._seconds = lease_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._leased: OrderedDict[str, _Lease] = OrderedDict()
        self._verifying: dict[str, _Lease] = {}
        self._local: dict[str, _Lease] = {}
        self._done = Counter()

    def _reclaim(self):
        # A fixed duration and monotonic clock keep deadlines in insertion
        # order. Renewals move to the end, leaving no stale timer records.
        now = self._clock()
        while self._leased and next(iter(self._leased.values())).until <= now:
            _, lease = self._leased.popitem(last=False)
            self._pending.append(lease.spec)
        return now

    @staticmethod
    def _owned(pool, worker, ticket):
        lease = pool.get(ticket) if isinstance(ticket, str) else None
        return lease if lease is not None and lease.worker == worker else None

    def claim(self, worker: str, *, local=False) -> dict | None:
        """Only direct, in-process writers get nonexpiring reservations."""
        check_worker(worker)
        with self._lock:
            now = self._reclaim()
            if not self._pending:
                return None
            ticket = secrets.token_urlsafe(32)
            spec = self._pending.popleft()
            pool = self._local if local else self._leased
            pool[ticket] = _Lease(worker, spec, now + self._seconds, now)
            return {"ticket": ticket, "spec": deepcopy(spec)}

    def renew(self, worker: str, ticket: str) -> bool:
        check_worker(worker)
        with self._lock:
            now = self._reclaim()
            lease = self._owned(self._leased, worker, ticket)
            if lease is None:
                return False
            lease.until = now + self._seconds
            self._leased.move_to_end(ticket)
            return True

    def release(self, worker: str, ticket: str) -> bool:
        check_worker(worker)
        with self._lock:
            self._reclaim()
            lease = self._owned(self._leased, worker, ticket)
            if lease is None:
                return False
            del self._leased[ticket]
            self._pending.append(lease.spec)
            return True

    def begin(self, worker: str, ticket: str) -> dict | None:
        check_worker(worker)
        with self._lock:
            self._reclaim()
            pool = self._local if isinstance(ticket,str) and ticket in self._local else self._leased
            lease = self._owned(pool, worker, ticket)
            if lease is None:
                return None
            self._verifying[ticket] = pool.pop(ticket)
            return deepcopy(lease.spec)

    def started(self, ticket):
        with self._lock:
            return self._verifying[ticket].started

    def finish(self, worker: str, ticket: str, accepted: bool) -> bool:
        check_worker(worker)
        if not isinstance(accepted, bool):
            raise ValueError("Expected a boolean verification result")
        with self._lock:
            lease = self._owned(self._verifying, worker, ticket)
            if lease is None:
                return False
            del self._verifying[ticket]
            if accepted:
                self._done[worker] += 1
            else:
                self._pending.append(lease.spec)
            return True

    def status(self) -> dict:
        with self._lock:
            self._reclaim()
            # Only retain names for successful jobs or current reservations.
            # Polling from many worker IDs cannot grow the queue.
            workers = {key: dict(leased=0, verifying=0, done=n) for key, n in self._done.items()}
            for state, pool in (("leased", self._leased), ("leased", self._local),
                                ("verifying", self._verifying)):
                for lease in pool.values():
                    workers.setdefault(lease.worker, dict(leased=0, verifying=0, done=0))[state] += 1
            return dict(total=self._total, pending=len(self._pending), leased=len(self._leased)+len(self._local),
                        verifying=len(self._verifying), done=self._done.total(), workers=workers)
