# Run a private Ice training pool

One Windows PC owns the checkpoint and trains the Iraq 8M network on CUDA.
Other trusted PCs run the game simulations. They can join, leave and reconnect
during collection. This follows the distributed contribution model of
[KataGo](https://github.com/lightvector/KataGo/blob/master/cpp/README.md) and
[its training server](https://github.com/katago/katago-server). This implementation
is specific to RA Arena. It uses synchronous self-play rounds so every learner
trajectory in a PPO update comes from one frozen network.

## 1. Prepare both machines

* Pick the PC with the training history you want to keep as the coordinator.
  The coordinator needs CUDA and Git for Windows with OpenSSL available.
  Contributors need enough CPU and RAM for simulations. A contributor does
  not run a GPU optimizer.
* Use [the Windows setup instructions](../README.md#install-on-a-windows-training-machine)
  on each PC, including the pinned Arena submodule, game data, Python environment
  and Ice tools. Game archives, trainer source and checkpoints with optimizer
  state stay on their respective machines. The wire protocol sends inference
  networks, the opening book, game assignments and result evidence.
* Join and authorize both PCs on the same private ZeroTier network. The
  [ZeroTier network guide](https://docs.zerotier.com/networks/) explains managed
  addresses. Use `ipconfig` on the coordinator to find its ZeroTier adapter's
  IPv4 address. The pool accepts explicit addresses in 10/8, 172.16/12,
  192.168/16 and loopback for testing.
* Finish the existing round and let the trainer exit before updating that PC.
  A paused trainer still holds its lock. Update both checkouts with
  `git pull --ff-only origin main` from `superai`.

## 2. Start the coordinator

In CMD from `superai`, replace the example IP with the coordinator's ZeroTier IP.

```bat
Train-Tactics.cmd --pool-host 10.1.2.3 --workers 8 --pool-verifiers 4 --minutes 480
```

This starts or resumes `runs\ice-remote-tactics`. On the first launch it seeds
that league from the coordinator's latest verified local v0047 league or the
pinned public v0047 release. A pool never merges histories from different PCs.
Local collection and training also work without the pool flags.
After at least one round, `Fight-Ice.cmd --latest` on the coordinator starts a
human match with the last complete tactical network. It uses the immutable
network and book from the committed round, even while the next round runs.

* `--workers` is the number of local match slots. Choose 1 through 31. Eight
  leaves room for incoming simulations and verification. The coordinator keeps
  playing locally if no contributor is available.
* `--pool-verifiers` controls concurrent independent replays of contributed games
  on the coordinator, from 1 to 16. Four is a starting point. If verification
  queues grow while the coordinator has idle cores, increase this number.
  Local and remote checks share the machine's existing Arena slot limit.
* `--pool-port` defaults to TCP 8777. Allow this port only for the intended
  contributor addresses on the private adapter. No router port forwarding,
  public endpoint, remote shell or Hugging Face token is required. The normal
  monitor remains on localhost. Use the coordinator's browser to view it.

## 3. Transfer the invitation privately

Once the coordinator prints its address, copy the **entire** directory
`superai\runtime\ice-coordinator\invite` to a private directory on each
contributor, such as `C:\ra2training\invite`.

The directory contains `join.json`, including a shared credential and a
certificate fingerprint, and `frontier-io.exe`, the exact tactical player built
on the coordinator. **Only run an invitation you received from your own trusted
coordinator.** The contributor checks that the executable matches the invitation.
Different local compilers can produce different binaries. The separately copied
executable keeps Arena's actor digest identical across PCs. A job never specifies
a remote command, program or output path. Do not share the invitation publicly.
Do not transfer the coordinator's `wire-identity` directory or its private key.

## 4. Contribute

From the contributor's `superai` directory, use CMD.

```bat
Contribute.cmd --invite C:\ra2training\invite --name tower2 --workers 12 --minutes 480
```

Pick a unique name for each PC. Letters, digits, underscores, hyphens and dots
are supported, starting with a letter or digit. The default is the computer
name. The contributor runs up to the requested number of simultaneous matches.
Each round has 32 matches in total, regardless of how many machines join.
The last few games can leave some slots idle. This is expected.

To check connectivity and fetch the current network without taking jobs, run
the following when the coordinator has initialized a model. Stop a running
contributor on that PC first.

```bat
Contribute.cmd --invite C:\ra2training\invite --sync-only
```

The worker caches files by digest under `runtime\ice-contributor\networks`.
The pointer at `runtime\ice-contributor\latest.json` changes only after both
the network and book are present and verified. Play this snapshot at any time
after a sync. The offline client uses the local build of the tactical player.

```bat
Fight-Ice.cmd --pool
Fight-Ice.cmd --pool --side 0 --reverse
```

The default is Iraq versus Iraq on standard Ice. A later sync does not change
a running match. `Fight-Ice.cmd` without the pool option still selects the
published checkpoint. A synced network is the newest training snapshot and
has no automatic claim to be the strongest.

## Monitoring and recovery

The dashboard shows pending, leased, verifying and accepted games for the
active round, grouped by PC. Local slots include their own verification time.
Contributed games move to verifying when uploaded. Only finished and accepted
jobs count toward the round. A worker's upload confirmation alone proves receipt.
Detailed game telemetry for a remote match appears after validation.

Workers contact the coordinator over TLS 1.3, verify the certificate fingerprint
before presenting the shared credential, and renew a two-minute lease every
20 seconds. If the connection fails, the exact assignment can be issued again.
Old tickets cannot replace a newer result. When a submission fails verification,
its worker is excluded from that round and the assignment goes back to the
queue. Recheck that PC's code, actor and game installation before restarting it.
The coordinator keeps original worker paths in `worker-duel.json` for audit and
rebuilds `duel.json` using local paths for the existing training and replay checks.

The coordinator checks the seed, map, seats, country, controller, stock settings,
opening book and data format, replays the game independently, recomputes its
score and checks the recorded policy predictions before training. Replays can
prove the recorded game. They cannot prove the origin of every private observation
on a malicious PC. Use this service only with trusted machines.

A completed round saves the full network and optimizer on the coordinator before
publishing the next inference snapshot. On shutdown the server leaves a short
window for final downloads. A contributor offline during that window can sync
again the next time the coordinator runs. The normal pause and STOP controls
apply at checkpoint boundaries. After a crash, restart the coordinator with
the same command. An incomplete round is recollected from the last committed
checkpoint. Restart contributors as needed. To rotate a leaked invitation, stop
the coordinator, move the whole `runtime\ice-coordinator` directory to a secure
private location, relaunch and distribute fresh invitations.

If a connection fails, check that both machines are authorized, the host is
running and the IP in the current invitation still belongs to it. Use a different
pool port if Windows reserves 8777. After changing address, port, actor or
credentials, copy the new invitation. Neither the monitor port nor a public
GitHub checkout grants access to the training pool.

## What has been tested

A separate pilot started with the published v0047 policy and its 1,044 Adam
updates. Two processes on one Windows PC communicated over loopback with
eight simulation slots each and three coordinator verification threads.
The coordinator completed 14 games and accepted 18 from the contributor.
All 32 games passed verification, including two draws at 60,000 frames.
The learner trained on 64 trajectories and saved update 1,068. The contributor
synced the new policy and book, and an offline VERA20K challenge with that
policy ran through frame 1,024. This checks the workflow on one machine.
Two-PC ZeroTier throughput and performance gains remain unmeasured.
