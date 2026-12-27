"""Private, opt-in headless Iraq resignation controller. Stock replay verification."""
import hashlib
import importlib.util
from pathlib import Path

import arena
import build_view_host as base
from duel import digest

SOURCE = Path(__file__).with_name("last_stand.rs")
LIB = Path("engines/vera/host/src/lib.rs")


def generated():
    source = base.git("show", f"{base.REV}:{LIB.as_posix()}") + "\n"
    source = base.change(source, "mod public_rules;", "mod public_rules;\nmod last_stand;")
    source = base.change(source, "    let mut commands = Vec::with_capacity(10);", """
    let mut ending = last_stand::LastStand::default();
    let local_iraq = seats == 2 && controlled.len() == 1 && cfg.native_seats() == 1
        && cfg.seats[0].country == 6 && cfg.seats[0].name == "Learner"
        && cfg.seats.iter().all(|s| s.team.is_none())
        && cfg.short_game == Some(true) && cfg.interval_frames == 16
        && cfg.defense.is_none() && !cfg.unverified_objective && !realtime;
    let mut commands = Vec::with_capacity(10);""")
    source = base.change(source, "                let start = commands.len();", """
                // The fallback controller acts only on an empty learner reply.
                // Use the game's own surrender command, recorded like any other
                // command. The engine handles the loss and the score itself.
                if local_iraq && seat == 0 && mode(modes, seat) == Mode::Stdio
                    && ending.decide(frame, &view.tsv, orders.is_empty()) {
                    commands.push(CommandEnvelope::new(owner, frame + 1, Command::Destruct));
                }
                let start = commands.len();""")
    return {**base.generated(), LIB: source.encode(), LIB.with_name("last_stand.rs"): SOURCE.read_bytes()}


def isolated():
    # Reuse the terrain build recipe in a separate module and source tree.
    spec = importlib.util.spec_from_file_location("_last_stand_build", base.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    signature = hashlib.sha256("".join(map(digest, [Path(__file__), SOURCE, Path(base.__file__), base.ROWS])).encode())
    module.DIR = arena.RUNTIME / "last-stand-host" / signature.hexdigest()[:12]
    module.MASTER = module.DIR / "source"
    module.generated = generated
    return module


def runner():
    return isolated().runner()


if __name__ == "__main__":
    print(isolated().build())
