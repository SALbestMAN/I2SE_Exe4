"""The real program from end to end, without a car: a video made by the simulator goes in, the commands go to
this computer. Runs in a temporary copy, so the settings and the recordings of the project are not touched."""

import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import cv2
from helpers import ROOT, simulated_car


def make_video(path, seconds=7.0, spoil=()):
    """The simulated car drives along the first straight; pictures listed in `spoil` are only grey."""
    s = simulated_car()
    frame = s.reset()
    h, w = frame.shape[:2]
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
    for k in range(int(seconds * 25)):
        out.write(frame * 0 + 90 if k in spoil else frame)
        frame, _ = s.step(50.0, 12.0)
    out.release()


def commands(folder):
    with open(os.path.join(folder, "commands.csv")) as f:
        return list(csv.DictReader(f))


class WholeProgram(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.home = tempfile.mkdtemp()
        shutil.copytree(os.path.join(ROOT, "src"), os.path.join(cls.home, "src"), ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(os.path.join(ROOT, "training"), os.path.join(cls.home, "training"))
        shutil.copy(os.path.join(ROOT, "car.json"), cls.home)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.home, ignore_errors=True)

    def run_program(self, *more, **video):
        path = os.path.join(self.home, "in.mp4")
        make_video(path, **video)
        old = set(glob.glob(os.path.join(self.home, "recordings", "*")))
        r = subprocess.run([sys.executable, os.path.join(self.home, "src", "run_car.py"), "--source", path, "--fake-car",
                            "--no-browser", "--start", "--track", "white", "--port", "8123", *more],
                           capture_output=True, text=True, timeout=90)
        new = set(glob.glob(os.path.join(self.home, "recordings", "*"))) - old
        self.assertEqual(len(new), 1, r.stdout + r.stderr)
        self.assertNotIn("Traceback", r.stdout + r.stderr)
        return new.pop(), r.stdout

    def test_the_three_recordings_belong_together(self):
        folder, _ = self.run_program()
        rows = commands(folder)
        self.assertEqual(list(rows[0]), ["time", "frame", "wheel", "speed"])
        self.assertGreater(len(rows), 50)
        for name in ("original.mp4", "overlay.mp4"):
            video = cv2.VideoCapture(os.path.join(folder, name))
            self.assertEqual(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), len(rows))
        self.assertTrue(all(0 <= float(r["wheel"]) <= 100 for r in rows))
        with open(os.path.join(folder, "run.json")) as f:
            self.assertEqual(json.load(f)["track"], "white")

    def test_the_race_ends_by_itself(self):
        folder, said = self.run_program("--seconds", "5", "--mode", "camera", seconds=9.0)
        rows = commands(folder)
        self.assertAlmostEqual(float(rows[-1]["time"]), 5.0, delta=0.4)

    def test_bad_pictures_do_not_end_the_race(self):
        folder, _ = self.run_program(spoil=(60, 61, 62, 100))
        rows = commands(folder)
        self.assertGreater(float(rows[-1]["time"]), 5.0)


if __name__ == "__main__":
    unittest.main()
