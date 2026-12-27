"""Run private Ice self-play jobs. Never accept executables or shell commands over the wire."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import random
import shutil
import tempfile
import threading
import time
import uuid

import arena
import duel
import pool_games
from pool_queue import check_worker
import pool_wire

ROOT = arena.RUNTIME/"ice-contributor"


def read_invite(folder):
    details = json.loads((folder/"join.json").read_bytes())
    if (set(details)!={"host","port","code","actor","schema"} or details["schema"]!=1
            or not pool_games.sha(details["actor"])):
        raise ValueError("Invalid private invitation")
    return details


def check_network(kind,data):
    if kind=="bin":
        if len(data)!=31388700 or data[:8]!=b"RA2G1536":
            raise ValueError("Expected an 8M inference network")
    elif kind!="book" or len(data)>512 or not data.startswith(b"RA2OPEN2 "):
        raise ValueError("Expected a small six-context opening book")


class Client:
    def __init__(self, invite, name, root=ROOT):
        check_worker(name)
        if name.lower()=="coordinator":
            raise ValueError("Choose a unique contributor name")
        self.name = name
        self.connection = read_invite(invite)
        self.actor_id = self.connection["actor"]
        self.source = invite/"frontier-io.exe"
        self.root = root
        self.actor = root/"actors"/self.actor_id/"frontier-io.exe"
        self.cache = root/"networks"
        self.cache.mkdir(exist_ok=True,parents=True)
        self.file_lock = threading.Lock()
        self.current = None
        self.stop = threading.Event()
        self.submitted = 0

    def call(self,route,data=b"",**meta):
        c = self.connection
        return pool_wire.request(c["host"],c["port"],c["code"],route,dict(worker=self.name,**meta),data)

    def install(self):
        # Only the explicitly supplied local invite may supply the executable.
        if not self.source.is_file() or duel.digest(self.source)!=self.actor_id:
            raise ValueError("Copy the complete trusted invitation from the coordinator")
        self.actor.parent.mkdir(parents=True,exist_ok=True)
        if not self.actor.exists() or duel.digest(self.actor)!=self.actor_id:
            shutil.copyfile(self.source,self.actor)
        if duel.digest(self.actor)!=self.actor_id:
            raise ValueError("Actor copy mismatch")

    def get(self,key,kind):
        if not pool_games.sha(key) or kind not in ("bin","book"):
            raise ValueError("Invalid model ID")
        path = self.cache/(key+"."+kind)
        with self.file_lock:
            if path.exists() and duel.digest(path)==key:
                return path
            info,data = self.call("network",sha256=key)
            if not info.get("found") or hashlib.sha256(data).hexdigest()!=key:
                raise ValueError("Network is no longer assigned or is corrupt")
            check_network(kind,data)
            temp = path.with_suffix("."+uuid.uuid4().hex+".tmp")
            try:
                temp.write_bytes(data)
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
            print(f"Cached {kind} {key[:12]} ({len(data):,} bytes)",flush=True)
            return path

    def sync(self,latest):
        if not latest or latest==self.current:
            return
        if (set(latest)!={"schema","version","policy","book","actor"} or latest["schema"]!=1
                or type(latest["version"]) is not int or latest["version"]<0
                or latest["actor"]!=self.actor_id):
            raise ValueError("Wrong league or invitation")
        self.get(latest["policy"],"bin")
        self.get(latest["book"],"book")
        self._publish(latest)

    def _publish(self,latest):
        if latest["actor"]!=self.actor_id:
            raise ValueError("Different actor")
        with self.file_lock:
            if self.current and self.current["version"]>=latest["version"]:
                return
            duel.write(self.root/"latest.json",latest)
            self.current = latest
            print(f"Synced pool v{latest['version']:04d} {latest['policy'][:12]}",flush=True)

    def work(self,claim,until):
        ticket,spec = claim["ticket"],claim["spec"]
        pool_games.validate(spec)
        finished,cancel = threading.Event(),threading.Event()
        def heartbeat():
            while not finished.wait(20):
                if cancel.is_set():
                    return
                try:
                    if not self.call("renew",ticket=ticket)[0]["ok"]:
                        cancel.set()
                        return
                except pool_wire.WireError:
                    continue  # lease expiry is decided by the coordinator
        def budget():
            while not finished.wait(.25):
                if self.stop.is_set() or time.monotonic()>=until:
                    cancel.set()
                    return
        threads = [threading.Thread(target=f,daemon=True) for f in (heartbeat,budget)]
        for thread in threads:
            thread.start()
        received = False
        try:
            keys = {spec["policy"]:"bin",spec["opponent"]:"bin",spec["book"]:"book"}
            assets = {key:self.get(key,kind) for key,kind in keys.items()}
            self._publish({key:spec[key] for key in ("schema","version","policy","book","actor")})
            if cancel.is_set():
                return
            if shutil.disk_usage(self.root).free<2*2**30:
                raise OSError("Keep two GiB free for game evidence")
            with tempfile.TemporaryDirectory(dir=self.root) as tmp:
                blob = pool_games.run_worker(spec,self.actor,Path(tmp),assets,cancel)
            for retry in range(3):
                if cancel.is_set():
                    return
                try:
                    received = self.call("result",blob,ticket=ticket)[0]["ok"]
                    if received:
                        with self.file_lock:
                            self.submitted += 1
                        print(f"Submitted {spec['job'][:8]} for independent verification ({len(blob):,} bytes)",
                              flush=True)
                    return
                except pool_wire.WireError:
                    if retry==2:
                        raise
                    time.sleep(2**retry)
        finally:
            finished.set()
            for thread in threads:
                thread.join(timeout=1)
            if not received:
                try:
                    self.call("release",ticket=ticket)
                except pool_wire.WireError:
                    pass

    def loop(self,until):
        failures = 0
        while time.monotonic()<until and not self.stop.is_set():
            try:
                state,_ = self.call("lease",schema=1,actor=self.actor_id)
                if "error" in state:
                    raise ValueError("Coordinator rejected this PC. Check the invite and coordinator log.")
                claim = state["assignment"]
                if claim:
                    self.work(claim,until)
                else:
                    self.sync(state["latest"])
                    if state["closing"]:
                        self.stop.set()
                        return
                    self.stop.wait(random.uniform(1.5,2.5))
                failures = 0
            except InterruptedError:
                if time.monotonic()>=until or self.stop.is_set():
                    return
                continue
            except pool_wire.WireError:
                failures += 1
                if failures>=6:
                    raise
                self.stop.wait(2**failures+random.random())

    def run(self,workers,minutes,sync_only=False):
        info,_ = self.call("status")
        if info.get("schema")!=1:
            raise ValueError("Incompatible coordinator")
        self.sync(info["latest"])
        if sync_only:
            if not info["latest"]:
                raise ValueError("The coordinator has no committed policy ready")
            return
        self.install()
        until = time.monotonic()+minutes*60
        print(f"{self.name} connected with {workers} simulation slots",flush=True)
        def worker():
            try:
                self.loop(until)
            except BaseException:
                self.stop.set()
                raise
        with ThreadPoolExecutor(workers) as pool:
            futures = [pool.submit(worker) for _ in range(workers)]
            try:
                for future in futures:
                    future.result()
            finally:
                self.stop.set()
        print("Games submitted",self.submitted,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--invite",type=Path,required=True,help="Local directory copied from your trusted coordinator")
    p.add_argument("--workers",type=int,choices=range(1,33),default=8)
    p.add_argument("--name",default=os.environ.get("COMPUTERNAME","contributor"))
    p.add_argument("--minutes",type=float,default=480)
    p.add_argument("--sync-only",action="store_true")
    args = p.parse_args()
    if not 0 < args.minutes <= 480:
        p.error("Use a positive duration up to 480 minutes")
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/"contributor.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            p.error("A contributor is already running here")
        try:
            Client(args.invite.resolve(strict=True),args.name).run(args.workers,args.minutes,args.sync_only)
        except (OSError,ValueError,pool_wire.WireError) as exc:
            p.error(str(exc))


if __name__=="__main__":
    main()
