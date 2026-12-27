ICE   /   IRAQ TRAINING   /   PRIVATE WINDOWS TRANSFER

Keep this folder private. It includes your local Yuri's Revenge game data.
Use it on a trusted Windows x64 PC with your licensed game files, a compatible
NVIDIA GPU and driver, and sufficient free SSD space. The Python 3.12, CUDA
PyTorch and .NET 8 runtimes are included. No downloads or compiler required.

1. Copy this entire Windows-Transfer folder, including manifest.json and every
   ZIP. Verify the copy is complete. Run 01-Install.cmd on the destination.
   The default location is %USERPROFILE%\Ice-AI. For another SSD use a fresh
   short path such as 01-Install.cmd D:\Ice-AI. Keep at least 40 GiB free for
   extraction and training. A long session can use considerably more space.
   The installer checks SHA-256 before extraction, restores the learner and
   verifies short games with the stock engine. It never overwrites an existing
   folder or starts a long run. If the GPU check fails, fix the driver and
   run Check-Remote.cmd in the installed folder.
2. Open Monitor.cmd there. The dashboard is at http://127.0.0.1:8766/ on
   that PC. Leave the window open. The first Elo audit reads the game history.
3. Open Train-Remote.cmd on the machine you want to keep training on.
   It continues the saved weights, optimizer, schedule and history in a new
   session capped at eight hours or 128 rounds. Automatic worker selection
   uses available RAM and CPU threads, up to 32 concurrent matches.
   Example for a shorter session in Command Prompt
       Train-Remote.cmd --minutes 120 --workers 16
   Windows runs the Arena simulation on CPU and PyTorch learns on CUDA.
   Use Pause.cmd to stop at a batch boundary. Wait until the trainer exits.
   After an unexpected reboot use Recover-Remote.cmd for the remaining time.
   For a normal restart use Train-Remote.cmd.

Optional map-aware player

Watch-Map.cmd plays a full verified Ice practice match, saves the player's
terrain survey and opens the replay. Add --swap for the other start. The
controller uses local exploration on a new map. A matching earlier survey
can guide scouting. Current resources still have to be checked in play.

Train-Map.cmd starts or continues an independent experimental league under
superai\runs\ice-map. Its first run copies the latest paired model and
optimizer. Each round plays 16 games with the saved terrain survey and 16
without. The starting survey stays fixed within the league. The default is
one 32-game round, up to 90 minutes. Use --rounds 128 --minutes 480 for the
longer option. Run only one trainer at a time. Use Pause.cmd and wait for
it to exit before switching. Recover-Remote.cmd is for the paired run only.
The experimental results do not promote or replace the paired league.
Watch-Map.cmd uses the paired weights by default. Run Watch-Map.cmd --trained-map
to play with a completed experimental checkpoint.

The journal includes completed paired Ice rounds only. It excludes in-flight
games and processes. The rating of the newest model appears when that model
finishes collecting its first verified matches. Only the latest optimizer and
its required parents are included. Historical opponents use actor exports.
The training engine, viewer and controller binaries are prebuilt. This is a
training installation, not a backup of every experiment or source checkout.

Before switching machines, the original PC can run superai\Refresh-Transfer.cmd
to export the newest committed round. It reuses the large verified ZIPs.
Pause the original at a checkpoint first if you want a single training line.
Copy new history ZIPs and replace Ice.zip and manifest.json together, then
install to a fresh directory. Never combine updates from two independent runs.
Keep the original workspace until the new PC has trained and saved a round.

Operating from another PC

On a trusted Windows host, open the installed Ice-AI folder in the ChatGPT
desktop app. Use Settings > Connections > Control this PC to enable pairing.
In the app on your main computer use Settings > Connections > Control other
devices if available. Choose the training computer and open its Ice-AI
project. Keep the host awake and online. No public dashboard port is needed.
https://learn.chatgpt.com/docs/remote-connections

For a rented machine where you prefer to keep your ChatGPT login off the
host, an alternative is Windows OpenSSH over a private network. Use a separate
standard account and verify the host fingerprint. Keep passwords, private
keys and sign-in codes out of chat. Keep the game data and training logs
private. Check the provider's data retention policy before transferring.
https://learn.microsoft.com/en-us/windows-server/administration/openssh/openssh_install_firstuse
https://learn.microsoft.com/en-us/windows-server/administration/openssh/openssh_keymanagement

Example entry for %USERPROFILE%\.ssh\config on the original PC. Replace
the host, user and key path with your own values. Only the public key goes
to the remote Windows account. Keep the private key on the original PC.

  Host ice-gpu
      HostName your-private-host
      User your-training-user
      IdentityFile ~/.ssh/your-training-key
      IdentitiesOnly yes

After verifying the host key with the provider's console on first login,
test noninteractive access from the original PC using
  ssh -o BatchMode=yes ice-gpu hostname
  ssh -o BatchMode=yes ice-gpu nvidia-smi
When both work, you can give the current chat just the alias and intended
destination. For a private dashboard tunnel while the local monitor is
still using port 8766, leave this separate local terminal open
  ssh -N -L 127.0.0.1:18766:127.0.0.1:8766 ice-gpu
Then open http://127.0.0.1:18766/ while the remote Monitor.cmd is running.

Suggested first message for a new remote chat

  Read README.txt. Check the hostname, available CPU threads, RAM, free disk
  and NVIDIA GPU. Compare superai/runtime/windows-transfer.json with the
  installed superai/runs/ice-pairs/state.json and remote-ready.json under
  superai/runtime. Report the installed checkpoint and the latest rated
  player separately. Check whether a trainer is running before starting
  any tests. Verify CUDA and the stock Arena checks with Check-Remote.cmd
  if needed. Report readiness before launching a long run.

Research context

The learner plays Iraq on standard Ice with full tech, superweapons and
player-visible information. Arena simulates games on CPU. The learner uses
CUDA. Compare both starts against the same opponents and seeds. The player
slot changes in the paired league, so measure fixed-slot results separately.
The newest checkpoint gets its first rating after playing a completed round.
The experimental map controller uses explored terrain and prior scouting to
help locate gems and navigate. Test both familiar and unseen terrain. It has
yet to show a win-rate gain against native Brutal. Keep its results separate
from the paired player until verified comparisons justify promotion.
