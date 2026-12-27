"""One authoritative 8M PPO learner, with optional private Ice simulation contributors."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import os
import shutil
from threading import Event, Lock
import time
import uuid

import arena
import duel
import pool_games
from pool_queue import LeaseQueue, check_worker
import pool_wire
import train

ROOT = arena.RUNTIME/"ice-coordinator"
PORT = 8777
LOCAL = "coordinator"


class Batch:
    """An assignment belongs to just this round. Expiry never generates a new seed."""
    def __init__(self, jobs, version, verifier, checks, deadline, check_behavior=None):
        self.by_id = {uuid.uuid4().hex:job for job in jobs}
        files = {}
        rows = [pool_games.describe(job,version,key,files) for key,job in self.by_id.items()]
        self.assets = {sha:path for path,sha in files.items() if path.suffix in (".bin",".book")}
        self.queue = LeaseQueue(rows)
        self.checks,self.verifier,self.deadline = checks,verifier,deadline
        self.cancel = Event()
        self.check_behavior = check_behavior
        self.lock = Lock()
        self.results = {}
        self.bad = set()

    def complete(self,worker,ticket,key,result):
        with self.lock:
            if result is not None:
                self.results[key] = result
            if not self.queue.finish(worker,ticket,result is not None):
                raise RuntimeError("Lost verification reservation")

    def receive(self,worker,ticket,data):
        with self.lock:
            if self.cancel.is_set() or not data:
                return False
            spec = self.queue.begin(worker,ticket)
            if spec is None:
                return False
            # The TLS thread acknowledges receipt, not acceptance. Independent
            # verification is off the network threads so renewals stay responsive.
            self.checks.submit(self.verify,worker,ticket,spec,data)
            return True

    def verify(self,worker,ticket,spec,data):
        key = spec["job"]
        result = None
        try:
            if not self.cancel.is_set():
                result = pool_games.accept(self.by_id[key],spec,worker,data,self.verifier,self.cancel,
                                           started=self.queue.started(ticket),check_behavior=self.check_behavior)
        except Exception as exc:
            if self.cancel.is_set() or time.monotonic() >= self.deadline - 1:
                return
            # A bad submission goes back to the queue, and the faulty contributor
            # cannot repeatedly take more assignments from this round.
            with self.lock:
                self.bad.add(worker)
            print(f"Pool rejected {worker} game {key[:8]} ({type(exc).__name__}). Requeued.",flush=True)
        finally:
            self.complete(worker,ticket,key,result)

    def local(self, spec, ticket):
        result = train.play_one(self.by_id[spec["job"]])
        if result is None:
            self.cancel.set()
            return
        if self.queue.begin(LOCAL,ticket) is None:
            raise RuntimeError("Local match lost its reservation")
        self.complete(LOCAL,ticket,spec["job"],result)

    def run(self, out, version, workers):
        if not 1 <= workers < self.queue.status()["total"]:
            raise ValueError("Leave at least one match for contributors")
        def publish(active):
            duel.write(out/"pool.json",dict(schema=1,updated=time.time(),pid=os.getpid(),
                       round=version+1,active=active,**self.queue.status()))
        pending = {}
        with ThreadPoolExecutor(workers) as local:
            try:
                last = 0.
                while not self.cancel.is_set():
                    now = time.monotonic()
                    if now>=self.deadline-1:
                        break
                    for ticket,future in list(pending.items()):
                        if future.done():
                            future.result()
                            del pending[ticket]
                    if now>=last:
                        publish(True)
                        last = now + 2
                    if self.queue.status()["done"]==len(self.by_id):
                        with self.lock:
                            return [self.results[key] for key in self.by_id]
                    while len(pending)<workers:
                        claim = self.queue.claim(LOCAL,local=True)
                        if not claim:
                            break
                        pending[claim["ticket"]] = local.submit(self.local,**claim)
                    self.cancel.wait(.25)
                return []
            finally:
                with self.lock:
                    self.cancel.set()
                publish(False)


class Coordinator:
    def __init__(self, actor, verify_workers):
        self.actor = actor
        self.actor_sha = duel.digest(actor)
        self.verify_workers = verify_workers
        self.inference_lock = Lock()
        self.net = None
        self.lock = Lock()
        self.current = None
        self.latest = None
        self.assets = {}
        self.closing = False
        self.visited = False

    def publish(self,out,state):
        version = state["version"]
        path = train.policy_path(out,version)
        model,book = state["sha256"], state["book_sha256"]
        if (duel.digest(path)!=model or duel.digest(path.with_suffix(".book"))!=book
                or state["settings"]["player"]!=self.actor_sha):
            raise ValueError("Cannot publish an uncommitted or mismatched network")
        with self.lock:
            self.latest = dict(schema=1,version=version,policy=model,book=book,actor=self.actor_sha)
            # Keep the last publication addressable for downloads already in progress.
            previous = self.assets
            self.assets = {model:path,book:path.with_suffix(".book")}
            if previous:
                self.assets.update({key:asset for key,asset in previous.items()
                                    if asset.stem==f"v{version-1:04d}"})

    def check_behavior(self, ep):
        """Check this game on the frozen GPU model before admitting it to the 32."""
        import torch
        rows = [ep, ep["mirror"]] if "mirror" in ep else [ep]
        if self.net is None:
            raise RuntimeError("No frozen network")
        cudnn = torch.backends.cudnn
        with self.inference_lock, cudnn.flags(enabled=cudnn.enabled, benchmark=cudnn.benchmark,
                                                deterministic=cudnn.deterministic, allow_tf32=False):
            cols = [tuple(torch.as_tensor(e[k],device=self.net.device) for k in ("x","mask","a"))
                    for e in rows]
            self.net._verify(cols,rows,True)

    def collect(self,args,version,jobs,deadline):
        if len(jobs)!=32 or self.latest is None or self.latest["version"]!=version:
            raise ValueError("Expected a complete current 32-game Ice round")
        with ThreadPoolExecutor(self.verify_workers) as checks:
            batch = Batch(jobs,version,args.replay_verifier,checks,deadline,self.check_behavior)
            with self.lock:
                self.current = batch
            try:
                return batch.run(args.out,version,args.workers)
            finally:
                with self.lock:
                    self.current = None

    def handle(self, route, meta, data):
        if route!="result" and data:
            raise ValueError("Unexpected attachment")
        with self.lock:
            batch,latest,closing = self.current,self.latest,self.closing
        if route=="network":
            digest = meta.get("sha256")
            if not pool_games.sha(digest):
                raise ValueError("Invalid asset ID")
            with self.lock:
                path = self.assets.get(digest)
            if not path and batch:
                path = batch.assets.get(digest)
            if not path:
                return {"found":False},b""
            blob = path.read_bytes()
            if hashlib.sha256(blob).hexdigest()!=digest:
                raise ValueError("Changed network")
            return {"found":True},blob
        if route=="status":
            return dict(schema=1,latest=latest,closing=closing,
                        queue=batch.queue.status() if batch else None),b""
        worker = meta["worker"]
        check_worker(worker)
        if worker.lower()==LOCAL:
            raise ValueError("Reserved worker")
        if route=="lease":
            self.visited = True
            if meta.get("schema")!=1 or meta.get("actor")!=self.actor_sha:
                return {"error":"actor_mismatch"},b""
            claim = None
            if batch:
                with batch.lock:
                    if worker in batch.bad:
                        return {"error":"rejected"},b""
                    if not batch.cancel.is_set() and time.monotonic()<batch.deadline-2:
                        claim = batch.queue.claim(worker)
            return dict(assignment=claim,latest=latest,closing=closing),b""
        if not batch:
            return {"ok":False},b""
        ticket = meta["ticket"]
        if route=="result":
            ok = batch.receive(worker,ticket,data)
        elif route=="renew":
            ok = not batch.cancel.is_set() and batch.queue.renew(worker,ticket)
        elif route=="release":
            ok = batch.queue.release(worker,ticket)
        else:
            raise ValueError("Unknown pool operation")
        return {"ok":ok},b""


@contextmanager
def host(actor, bind, port=PORT, *, root=ROOT, verify_workers=4, grace=15):
    """The operator transfers this invite directory privately, outside the protocol."""
    root.mkdir(exist_ok=True,parents=True)
    coordinator = Coordinator(actor,verify_workers)
    with pool_wire.serve(root,bind,port,coordinator.handle) as actual_port:
        invite = root/"invite"
        invite.mkdir(exist_ok=True)
        exe = invite/"frontier-io.exe"
        if not exe.is_file() or duel.digest(exe)!=coordinator.actor_sha:
            shutil.copyfile(actor,exe)
        duel.write(invite/"join.json",dict(schema=1,host=bind,port=actual_port,
                   code=pool_wire.create_identity(root),actor=coordinator.actor_sha))
        print(f"Private Ice coordinator {bind}:{actual_port} | transfer only {invite} to trusted PCs.",flush=True)
        try:
            yield coordinator
        finally:
            with coordinator.lock:
                coordinator.closing = True
            # Contributors poll during PPO. Leave a short window for the last
            # committed actor before shutting down. A missed sync retries next run.
            if coordinator.visited and coordinator.latest and grace:
                print("Finishing network sync...",flush=True)
                time.sleep(grace)
