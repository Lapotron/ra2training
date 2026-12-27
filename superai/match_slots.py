"""Windows cross-process limit shared by the pilot, fallback and exhibitions."""

import contextlib
import msvcrt
import time

import arena

WORKERS = 32


@contextlib.contextmanager
def _probe_pair():
    """Try two free bytes without sleeping, including non-contiguous holes."""
    # Acquire from the far end. The training pool scans from byte zero.
    with (arena.RUNTIME / "match-slots.lock").open("a+b") as f:
        held = []
        try:
            for index in reversed(range(WORKERS)):
                f.seek(index)
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError:
                    continue
                held.append(index)
                if len(held) == 2:
                    break
            yield tuple(held) if len(held) == 2 else None
        finally:
            for index in held:
                f.seek(index)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


@contextlib.contextmanager
def spare_pair(cancel):
    """Give waiting training jobs first refusal. Never wait with a partial pair."""
    # Training retries every 200 ms. Require two successful probes with a
    # grace period between them, releasing *all* bytes during that period.
    available = False
    while not cancel.is_set():
        with _probe_pair() as pair:
            if available and pair is not None:
                if cancel.is_set():
                    break
                yield pair
                return
            available = pair is not None
        time.sleep(0.6 if available else 1.0)
    raise InterruptedError("Benchmark paused")


@contextlib.contextmanager
def slot(cancel=None, *, retry_s=0.2):
    """Share the same worker slots between exhibition, collection and verification."""
    with (arena.RUNTIME / "match-slots.lock").open("a+b") as f:
        while True:
            if cancel and cancel.is_set():
                raise InterruptedError()
            for i in range(WORKERS):
                f.seek(i)
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError:
                    continue
                try:
                    yield i
                finally:
                    f.seek(i)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                return
            time.sleep(retry_s)


def run(*args, **kwargs):
    import sim_host

    setting = sim_host.settings()
    with slot(kwargs.get("cancel")) as i:
        return sim_host.runner_for(setting, i, training=False).run(*args, **kwargs)
