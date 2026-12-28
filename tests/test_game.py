"""The simulator game: a race runs to the end, the files are saved and the page gets its answers."""

import json
import math
import os
import sys
import tempfile
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import run_game  # noqa: E402


class GameTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.game = run_game.Game(race_s=2.0, records=os.path.join(self.tmp.name, "records.json"), out=self.tmp.name)

    def tearDown(self):
        self.game.running = False
        self.game.leave()
        self.tmp.cleanup()

    def run_race(self, limit=400):
        for _ in range(limit):
            self.game.step()
            if self.game.phase == "finish":
                return
        self.fail("the race did not finish")

    def test_race_finishes_and_is_saved(self):
        self.game.load("canyon")
        self.game.go()
        self.assertEqual(self.game.phase, "countdown")
        self.run_race()
        result = self.game.result
        self.assertGreater(result["speed"], 0.2)
        self.assertEqual(result["off"], 0)
        self.assertFalse(result["manual"])
        for name in ("original.mp4", "overlay.mp4", "commands.csv"):
            self.assertGreater(os.path.getsize(os.path.join(self.game.folder, name)), 500, name)
        with open(self.game.records_file) as f:
            self.assertEqual(json.load(f)["last"]["world"], "canyon")

    def test_keys_drive_the_car_and_pause_stops_it(self):
        self.game.load("jade", manual=True, settings={"save": False, "delay": 0, "real": False})
        self.game.go()
        while self.game.phase == "countdown":
            self.game.step()
        self.game.set_keys(["w", "d", "rubbish"])
        for _ in range(20):
            self.game.step()
        self.assertGreater(self.game.speed, 40)
        self.assertGreater(self.game.wheel, 60)
        self.game.pause(True)
        t = self.game.sim.info.time
        self.game.step()
        self.assertEqual(self.game.sim.info.time, t)
        self.game.pause(False)
        self.run_race()
        self.assertTrue(self.game.result["manual"])
        self.assertFalse(self.game.result["saved"])

    def test_a_person_with_slow_hands_stays_on_the_road(self):
        """Keys only, seen 0.25 s late, like a person: a lap without leaving the road."""
        for level in ("easy", "normal"):
            self.game.load("jade", manual=True, settings={"save": False, "level": level, "noise": 0, "real": False})
            sim, hand = self.game.sim, self.game.hand
            sim.render = lambda: None
            late = [set()] * 6
            while sim.info.lap < 1 and sim.info.time < 30:
                goal = sim.track.center[(sim.idx + int((0.16 + 0.22 * hand.v) / 0.005)) % len(sim.track.center)]
                a = math.atan2(goal[1] - sim.car.y, goal[0] - sim.car.x) - sim.car.yaw
                a = math.atan2(math.sin(a), math.cos(a))
                late.append({"w"} | ({"d"} if a > 0.13 else {"a"} if a < -0.13 else set()))
                hand.keys = late.pop(0)
                sim.step(50, 0)
            self.assertEqual((sim.info.lap, sim.info.offroad_count), (1, 0), level)

    def test_every_world_has_a_track_and_a_page(self):
        for world in run_game.WORLDS:
            info = run_game.track_info(world)
            self.assertGreater(info["length"], 5)
            self.assertTrue(os.path.exists(os.path.join(run_game.PAGES, "worlds", world + ".js")))
            self.assertTrue(os.path.exists(os.path.join(run_game.PAGES, "img", f"wide_{world}.jpg")))

    def test_web_server(self):
        server = run_game.serve(self.game, 8931)
        url = f"http://127.0.0.1:{server.server_address[1]}"
        get = lambda p, **h: urllib.request.urlopen(urllib.request.Request(url + p, headers=h), timeout=20)
        try:
            self.assertIn(b"Amazing Race", get("/").read())
            self.assertEqual(len(json.loads(get("/api/worlds").read())["worlds"]), 6)
            part = get("/img/intro.mp4", Range="bytes=0-99")
            self.assertEqual((part.status, len(part.read())), (206, 100))
            for bad in ("/../run.py", "/%2e%2e/run.py", "/nothing.html"):
                with self.assertRaises(urllib.error.HTTPError):
                    get(bad)
            send = lambda p, b: urllib.request.urlopen(url + p, json.dumps(b).encode(), timeout=20)
            self.assertEqual(json.loads(send("/api/load", {"world": "sakura", "settings": {"noise": 999}}).read())["phase"],
                             "ready")
            self.assertEqual(self.game.settings["noise"], 20)
            with self.assertRaises(urllib.error.HTTPError):
                send("/api/load", {"world": "moon"})
            line = get("/api/stream").readline()
            self.assertTrue(line.startswith(b"data: "))
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
