"""Check offline challenge settings and VERA's native match outcomes."""
from configparser import ConfigParser
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import fight_ice
import tactical_player


class ChallengeTest(unittest.TestCase):
    def test_opposite_starts_and_full_tech(self):
        for reverse in (False, True):
            ini = ConfigParser()
            ini.read_string(fight_ice.scenario(0, reverse, 1234, 2))
            settings = ini["Settings"]
            self.assertEqual(settings.getint("Side"), 0)
            self.assertEqual(ini.getint("HouseCountries", "Multi2"), 6)
            self.assertEqual(settings.getint("TechLevel"), 10)
            self.assertEqual(settings.getint("Credits"), 10000)
            self.assertTrue(settings.getboolean("Superweapons"))
            self.assertFalse(settings.getboolean("OfflineCheats"))
            seats = [ini.getint("SpawnLocations", k) for k in ("Multi1", "Multi2")]
            self.assertEqual(seats, [6, 0] if reverse else [0, 6])

    def test_early_quits_decisive_results_and_draw(self):
        for result, code, frame in (("quit", 0, 59999), ("won", 10, 60000),
                                    ("lost", 11, 7880), ("draw", 12, 60000)):
            raw = dict(mode="single", result=result, exit_code=code, frames=frame)
            self.assertEqual(fight_ice.verdict(raw, code, 60000)["result"], result)
            with self.assertRaises(ValueError):
                fight_ice.verdict(raw, code + 1, 60000)

    def test_untimed_allows_post_cutoff_wins_or_quitting(self):
        for result, code in (("won", 10), ("lost", 11), ("quit", 0)):
            raw = dict(mode="single", result=result, exit_code=code, frames=73011)
            self.assertIsNone(fight_ice.verdict(raw, code)["frame_limit"])
        with self.assertRaises(ValueError):
            fight_ice.verdict(dict(mode="single", result="draw", exit_code=12, frames=60000), 12)

    def test_visible_recovery_rejects_blank_or_truncated_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame = Path(tmp) / "SCRN0000.pcx"
            header = bytearray(128)
            header[:4] = bytes((10, 5, 1, 8))
            header[8], header[65], header[66] = 63, 3, 64
            for data in (bytes([224, 255]) * 6, bytes([224, 1]) * 6, bytes([216]), bytes(range(190))):
                frame.write_bytes(header + data)
                with self.assertRaises(ValueError):
                    fight_ice.check_game_frame(frame)
            frame.write_bytes(header + bytes(range(96)) * 2)
            self.assertEqual(fight_ice.check_game_frame(frame), (64, 1))

    def test_invalid_results(self):
        for result, code, frame in (("draw", 12, 59999), ("quit", 0, 60000),
                                    ("lost", 0, 100), ("disconnected", 13, 100)):
            with self.assertRaises(ValueError):
                fight_ice.verdict(dict(mode="single", result=result, exit_code=code, frames=frame), code, 60000)


class PoolChallengeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.net = self.root / "runtime/ice-contributor/networks"
        self.net.mkdir(parents=True)
        self.latest = self.net.parent / "latest.json"
        self.actor = self.root / "local.exe"
        self.actor.write_bytes(b"locally built tactical actor")
        for name,path in (("ROOT",self.root), ("RUNTIME",self.root/"runtime"),
                          ("GAME",self.root), ("HOST",self.root/"arena.exe")):
            self.enterContext(patch.object(fight_ice.arena,name,path))
        fight_ice.arena.HOST.write_bytes(b"synthetic map")
        self.enterContext(patch.object(fight_ice,"MAP_SHA",fight_ice.digest(fight_ice.arena.HOST)))
        self.enterContext(patch.object(fight_ice.build,"ready",return_value=True))
        self.enterContext(patch.object(tactical_player,"actor",return_value=self.actor))
        self.run_process = self.enterContext(patch.object(fight_ice.subprocess,"run",side_effect=self.fake))

    def store(self, header=b"RA2G1536", book=b"RA2OPEN2 38 A B C D E F\n", size=31388700):
        policy = self.root / "sample.bin"
        with policy.open("wb") as f:
            f.write(header)
            f.truncate(size)
        text = self.root / "sample.book"
        text.write_bytes(book)
        pin = dict(schema=1, version=8, policy=fight_ice.digest(policy), book=fight_ice.digest(text),
                   actor="a"*64)
        self.policy = policy.replace(self.net / (pin["policy"]+".bin"))
        self.book = text.replace(self.net / (pin["book"]+".book"))
        self.latest.write_text(json.dumps(pin))
        return pin

    def fake(self, command, **kwargs):
        if command[0] == fight_ice.arena.HOST:
            command[-1].write_bytes(b"synthetic map")
            return
        self.assertEqual(command[0],fight_ice.build.CLIENT)
        self.folder = kwargs["cwd"]
        self.env = kwargs["env"]
        self.latest.unlink(missing_ok=True)  # Simulate a contributor update during play.
        (self.folder/"opponent.log").write_text("tick=1024")
        (self.folder/"spawn_result.json").write_text(json.dumps(
            dict(mode="single",result="won",exit_code=10,frames=1024)))
        return SimpleNamespace(returncode=10)

    def test_time_limit_only_by_explicit_choice(self):
        with patch.object(fight_ice, "player", return_value=(None, "net", "book")), \
                patch.dict(fight_ice.os.environ, VERA20K_SPAWN_LEAVE_AT_FRAME="60000", ICE_RESUME_SHA="abc"), \
                redirect_stdout(io.StringIO()):
            fight_ice.main([])
            self.assertNotIn("VERA20K_SPAWN_LEAVE_AT_FRAME", self.env)
            self.assertNotIn("ICE_RESUME_SHA", self.env)
            fight_ice.main(["--timed"])
            self.assertEqual(self.env["VERA20K_SPAWN_LEAVE_AT_FRAME"], "60000")

    def test_local_journal_pins_the_completed_round(self):
        pin = self.store()
        directory = self.root / "runs/ice-remote-tactics"
        directory.mkdir(parents=True)
        self.policy.replace(directory / "v0008.bin")
        self.book.replace(directory / "v0008.book")
        row = dict(version=8, stage="ppo", sha256=pin["policy"], book_sha256=pin["book"],
                   verified_games=32, episodes=32, ice_games=32)
        journal = dict(version=8, settings={"player":pin["actor"]}, history=[row],
                       sha256=pin["policy"], book_sha256=pin["book"])
        (directory / "state.json").write_text(json.dumps(journal))
        with patch.object(fight_ice,"read_state",return_value=journal) as status, redirect_stdout(io.StringIO()):
            fight_ice.main(["--latest"])
            status.assert_called_once_with(directory)
            self.assertEqual(Path(self.env["ICE_POLICY"]), directory / "v0008.bin")
            report = json.loads((self.folder / "challenge.json").read_bytes())
            self.assertEqual(report["local"]["version"], 8)
            row["verified_games"] = 31
            with self.assertRaises(ValueError):
                fight_ice.latest_player("tactics")

    def test_branch_requires_pre_exit_frame_and_real_draw(self):
        folder = self.root / "runs/challenges/test"
        (folder / "replays").mkdir(parents=True)
        (folder / "spawnmap.ini").write_bytes(b"synthetic map")
        (folder / "spawn.ini").write_text(fight_ice.scenario(0, True, 321, 2))
        (folder / "challenge.json").write_text(json.dumps(dict(result="draw", frames=2, frame_limit=2,
            reason="maxFrames reached", side="America", reverse=True, checkpoint="v0047")))
        (folder / "spawn_result.json").write_text(json.dumps(dict(mode="single", frames=2, result="draw", exit_code=12)))
        branch = folder / "replays/replay_tick2_1.json"
        leave = dict(execute_tick=2, payload=dict(SynchronizedRecord=dict(record=[19,0,1])))
        log = dict(header=dict(version=7, seed=321, map_name="spawnmap.ini"),
                   startup=dict(map_sha256=fight_ice.MAP_SHA), ending=dict(state_hash=13,terminal_score_snapshot=None),
                   ticks=[dict(tick=1,commands=[]),dict(tick=2,commands=[],state_hash=12),
                          dict(tick=2,commands=[leave],state_hash=13)])
        branch.write_text(json.dumps(log))
        restored = fight_ice.recovery("test")
        self.assertEqual(fight_ice.recovery("last-draw"), restored)
        with patch.object(fight_ice, "player", return_value=(None, "net", "book")), \
                patch.dict(fight_ice.os.environ, VERA20K_SPAWN_HIDDEN_WINDOW="1", ICE_DISPLAY_PROBE="1"):
            args = SimpleNamespace(side=0, reverse=True, speed=2, version="v0047", smoke=0, display_test=False)
            target, env = fight_ice.prepare(args, restored=restored)
            self.assertNotIn("VERA20K_SPAWN_HIDDEN_WINDOW", env)
            self.assertNotIn("VERA20K_SPAWN_LEAVE_AT_FRAME", env)
            self.assertNotIn("ICE_DISPLAY_PROBE", env)
            self.assertEqual(env["ICE_RESUME_SHA"], fight_ice.digest(target/"resume.json"))
        self.assertEqual((restored["side"],restored["reverse"],restored["seed"],restored["hash"]),(0,True,321,12))
        with self.assertRaises(ValueError):
            fight_ice.recovery(folder.parent)
        leave["payload"]["SynchronizedRecord"]["record"][0] = 18
        branch.write_text(json.dumps(log))
        with self.assertRaises(ValueError):
            fight_ice.recovery("test")

    def test_pool_uses_local_executable_and_pins_game_identity(self):
        pin = self.store()
        with patch.object(fight_ice,"player",side_effect=AssertionError),redirect_stdout(io.StringIO()) as log:
            fight_ice.main(["--pool"])
        report = json.loads((self.folder/"challenge.json").read_bytes())
        label = "pool v0008 " + pin["policy"][:12]
        self.assertEqual(report["checkpoint"],label)
        self.assertIn(label,log.getvalue())
        self.assertIn("Pool reference build",log.getvalue())
        self.assertEqual(report["pool"],dict(version=8,policy_sha256=pin["policy"],book_sha256=pin["book"],
                                             reference_actor_sha256=pin["actor"],
                                             local_actor_sha256=fight_ice.digest(self.actor)))
        self.assertEqual(Path(self.env["ICE_ACTOR"]),self.actor)
        self.assertEqual(Path(self.env["ICE_BOOK"]),self.book)
        self.assertEqual(Path(self.env["ICE_POLICY"]),self.policy)

    def test_released_player_defaults_and_explicit_version(self):
        for argv,version in (([],max(fight_ice.RELEASES)),(["--from","v0047"],"v0047")):
            with patch.object(fight_ice,"player",return_value=(None,"net","book")) as release, \
                    redirect_stdout(io.StringIO()):
                fight_ice.main(argv)
            release.assert_called_once_with(version)
            result = json.loads((self.folder/"challenge.json").read_bytes())
            self.assertEqual(result["checkpoint"],version)
            self.assertNotIn("pool",result)

    def test_pool_never_falls_back_to_release_or_accepts_paths(self):
        for argv in (["--pool"],["--pool","--from","v0047"],["--from","v0047","--pool"]):
            with self.assertRaises(SystemExit),redirect_stderr(io.StringIO()):
                fight_ice.main(argv)
        pin = self.store()
        for change in (dict(policy="../other"),dict(book="A"*64),dict(version=True),dict(version=-1),
                       dict(actor="elsewhere.exe"),dict(schema=2),dict(policy="f"*64)):
            self.latest.write_text(json.dumps(dict(pin,**change)))
            with self.assertRaises(ValueError):
                fight_ice.pool_player()
        self.run_process.assert_not_called()

    def test_bad_size_headers_and_mutated_network_or_book(self):
        for options in (dict(size=32),dict(header=b"RA2GR768"),dict(book=b"RA2OPEN1 38 A B\n")):
            self.store(**options)
            with self.assertRaises(ValueError):
                fight_ice.pool_player()
        self.store()
        self.book.write_bytes(b"RA2OPEN2 38 X B C D E F\n")
        with self.assertRaises(ValueError):
            fight_ice.pool_player()
        self.store()
        with self.policy.open("r+b") as f:
            f.seek(8)
            f.write(b"x")
        with self.assertRaises(ValueError):
            fight_ice.pool_player()
        self.run_process.assert_not_called()
