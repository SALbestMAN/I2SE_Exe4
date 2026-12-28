"""
One entry point for the whole project.

    python3 run.py                    menu: pick what to run by number
    python3 run.py car                race with the real car (opens the control window)
    python3 run.py car --max-speed 40 ... with a speed limit
    python3 run.py check              first day: connection check and car measurements
    python3 run.py simulator          the simulator as a game in the browser: six worlds, menu, sound
    python3 run.py sim                self-driving car in the simulator (simple window)
    python3 run.py sim class_mat mat  ... on a chosen track and track style
    python3 run.py video videos/7.mp4 middle line + Wheel/Speed overlay on a recorded video
    python3 run.py drive              drive the simulator car yourself (keyboard)
    python3 run.py benchmark          score the driver on the test tracks
    python3 run.py eval               score the lane detection on the labeled real frames
    python3 run.py train              train the driving parameters in the simulator
    python3 run.py test               automatic tests (about one minute, no car needed)

The first run installs what it needs (OpenCV and NumPy) into a local folder `.venv`,
so nothing has to be set up by hand and nothing is installed system-wide.
"""

from __future__ import annotations

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
VENV = os.path.join(ROOT, ".venv")
VENV_PY = os.path.join(VENV, "Scripts", "python.exe") if os.name == "nt" else os.path.join(VENV, "bin", "python")


# ----------------------------------------------------------------------------- setup
def _have_packages() -> bool:
    try:
        import cv2      # noqa: F401
        import numpy    # noqa: F401
        return True
    except ImportError:
        return False


def ensure_ready() -> None:
    """Run inside a working environment. If packages are missing, create .venv once,
    install requirements.txt into it, and restart this script with it."""
    if sys.version_info < (3, 9):
        sys.exit("Python 3.9 or newer is needed. You have " + sys.version.split()[0])
    if _have_packages():
        return
    in_venv = os.path.abspath(sys.prefix) == os.path.abspath(VENV)
    if not in_venv:
        if not os.path.exists(VENV_PY):
            print("First run: creating a local environment in .venv (one time only) ...")
            subprocess.check_call([sys.executable, "-m", "venv", VENV])
        if subprocess.call([VENV_PY, "-c", "import cv2, numpy"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0:
            _install(VENV_PY)
        sys.exit(subprocess.call([VENV_PY, os.path.abspath(__file__)] + sys.argv[1:]))
    _install(sys.executable)
    sys.exit(subprocess.call([sys.executable, os.path.abspath(__file__)] + sys.argv[1:]))


def _install(python: str) -> None:
    print("Installing OpenCV and NumPy (needs internet, about a minute) ...")
    req = os.path.join(ROOT, "requirements.txt")
    if subprocess.call([python, "-m", "pip", "install", "-q", "-r", req]) != 0:
        sys.exit("Installation failed. Check the internet connection and run again.")


# ----------------------------------------------------------------------------- commands
def script(name: str, *args: str) -> int:
    return subprocess.call([sys.executable, os.path.join(SRC, name), *args], cwd=ROOT)


def track_arg(name: str) -> str:
    """Built-in track name, or a track saved in tracks/ (with or without .json)."""
    saved = os.path.join("tracks", name if name.endswith(".json") else name + ".json")
    return saved if os.path.exists(os.path.join(ROOT, saved)) else name


def cmd_sim(args: list[str]) -> int:
    track = track_arg(args[0] if len(args) > 0 else "kidney")
    style = args[1] if len(args) > 1 else "paper"
    return script("run_sim.py", "--track", track, "--style", style, "--real", *args[2:])


def cmd_game(args: list[str]) -> int:
    return script("run_game.py", *args)


def cmd_video(args: list[str]) -> int:
    video = args[0] if args else pick_video()
    if not video:
        return 1
    return script("run_video.py", video, "--show", *args[1:])


def cmd_drive(args: list[str]) -> int:
    track = track_arg(args[0] if args else "kidney")
    style = args[1] if len(args) > 1 else "paper"
    return script("sim_drive.py", "--track", track, "--style", style, "--real")


def cmd_benchmark(args: list[str]) -> int:
    return script("benchmark.py", *args)


def cmd_train(args: list[str]) -> int:
    return script("train.py", *args)


def cmd_car(args: list[str]) -> int:
    return script("run_car.py", *args)


def cmd_check(args: list[str]) -> int:
    return script("car_check.py", *args)


def cmd_eval(args: list[str]) -> int:
    if not os.path.exists(os.path.join(ROOT, "labels", "labels.json")):
        print("No labeled frames found (labels/labels.json).")
        return 1
    return script("eval_real.py", *args)


def cmd_test(args: list[str]) -> int:
    return subprocess.call([sys.executable, "-m", "unittest", "discover", "-s", "tests", *args], cwd=ROOT)


COMMANDS = {
    "car": (cmd_car, "RACE with the real car (opens the control window)"),
    "check": (cmd_check, "First day with the car: connection check and measurements"),
    "simulator": (cmd_game, "The simulator as a game in the browser (six worlds)"),
    "sim": (cmd_sim, "Self-driving car in the simulator (simple window)"),
    "video": (cmd_video, "Overlay (middle line + Wheel/Speed) on a recorded video"),
    "drive": (cmd_drive, "Drive the simulator car yourself (keyboard)"),
    "benchmark": (cmd_benchmark, "Score the driver on the simulator test tracks"),
    "eval": (cmd_eval, "Score the lane detection on the labeled real frames"),
    "test": (cmd_test, "Automatic tests (about one minute, no car needed)"),
    "train": (cmd_train, "Train the driving parameters in the simulator (about 1.5 hours)"),
}


# ----------------------------------------------------------------------------- menu
def ask(question: str, options: list[str], default: int = 1) -> int:
    for i, o in enumerate(options, 1):
        print(f"  {i}. {o}")
    while True:
        a = input(f"{question} [{default}]: ").strip()
        if not a:
            return default
        if a.isdigit() and 1 <= int(a) <= len(options):
            return int(a)
        print("  Please type a number from the list.")


def pick_video() -> str | None:
    folder = os.path.join(ROOT, "videos")
    vids = sorted(f for f in os.listdir(folder) if f.lower().endswith((".mp4", ".mov", ".avi"))) \
        if os.path.isdir(folder) else []
    if not vids:
        print("Put the race videos in the 'videos' folder, or run:  python3 run.py video <file>")
        return None
    print("\nWhich video?")
    return os.path.join("videos", vids[ask("Video", vids) - 1])


def menu() -> int:
    print("\nAmazing Race - autonomous RC car\n")
    names = list(COMMANDS)
    choice = names[ask("What do you want to run?", [COMMANDS[n][1] for n in names]) - 1]
    args: list[str] = []
    if choice in ("sim", "drive"):
        tracks = ["kidney", "oval", "chicane", "serpentine", "grand_prix", "class_mat", "random"]
        print("\nWhich track?")
        args.append(tracks[ask("Track", tracks) - 1])
        print("\nWhich track style?")
        args.append(["paper", "mat", "pink"][ask("Style", ["White paper, black lines", "Dark mat, white lines",
                                                        "Pink board, black lines"]) - 1])
    return COMMANDS[choice][0](args)


def main() -> None:
    ensure_ready()
    if len(sys.argv) < 2:
        sys.exit(menu())
    name, args = sys.argv[1], sys.argv[2:]
    if name not in COMMANDS:
        print(__doc__)
        sys.exit(1)
    sys.exit(COMMANDS[name][0](args))


if __name__ == "__main__":
    main()
