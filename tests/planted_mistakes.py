"""Do the tests find mistakes? This puts one mistake at a time into a temporary copy of the program and runs
the tests on it. Every mistake must make at least one test fail.   python3 tests/planted_mistakes.py"""

import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# file, right, wrong, test that must notice it
MISTAKES = [
    ("car_link.py", "p[14] = p[9] ^ p[10] ^ p[11]", "p[14] = p[9] ^ p[10]", "test_link"),
    ("car_link.py", "> self.watchdog_s", "> 99", "test_link"),
    ("control_page.py", "t = 0.0 if self.warming else t", "t = t", "test_race"),
    ("control_page.py", "False, driven, now", "False, 0.0, now", "test_race"),
    ("control_page.py", "self.warmup and self.mode != \"camera\"", "self.warmup", "test_race"),
    ("track_map.py", "self.before + self.laps + self.at", "self.laps + self.at", "test_track_map"),
    ("track_map.py", "SHORTEST = 2.0 ", "SHORTEST = 9.0 ", "test_track_map"),
    ("controller_simple.py", "self.wheel += turn", "self.wheel -= turn", "test_controller"),
    ("controller_simple.py", "if lane.extra.get(\"wheel_range\") is not None:", "if False:", "test_controller"),
    ("recorder.py", "self.files[1].write(vis)", "pass", "test_whole_program"),
    ("run_car.py", "time.time() - race.t_start > race.seconds:", "False:", "test_whole_program"),
]


def main() -> None:
    missed = 0
    for name, right, wrong, test in MISTAKES:
        with tempfile.TemporaryDirectory() as home:
            for d in ("src", "tests", "training", "tracks"):
                shutil.copytree(os.path.join(ROOT, d), os.path.join(home, d), ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copy(os.path.join(ROOT, "car.json"), home)
            path = os.path.join(home, "src", name)
            with open(path, encoding="utf-8") as f:
                code = f.read()
            if right not in code:
                print(f"NOT IN THE CODE  {name}: {right}")
                missed += 1
                continue
            with open(path, "w", encoding="utf-8") as f:
                f.write(code.replace(right, wrong))
            found = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", test + ".py"],
                                   cwd=home, capture_output=True).returncode != 0
            missed += not found
            print(f"{'found ' if found else 'MISSED'}  {name}: {right}  ->  {wrong}")
    print(f"\n{len(MISTAKES) - missed} of {len(MISTAKES)} mistakes were found")
    sys.exit(missed > 0)


if __name__ == "__main__":
    main()
