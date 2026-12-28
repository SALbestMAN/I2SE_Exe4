"""
First day with the car: check the connection and measure the car.

    python3 src/car_check.py            # menu, one step at a time

Steps (results are saved in car.json and used by run_car.py):
  1. Connection    - opens the camera, shows frame rate and picture size, saves a snapshot
  2. Directions    - which steering byte turns right, which throttle byte drives forward
                     (lift the car: wheels in the air)
  3. Dead zone     - lowest throttle that turns the wheels (car lifted)
  4. Straight trim - steering byte that drives straight (car on the floor, 1 m free space)
  5. Floor start   - lowest power that moves the car ON THE FLOOR (automatic, camera)
  6. Delay         - time from "go" to the camera seeing motion (automatic, car on the floor)
  7. Video delay   - camera looks at the laptop screen, which flashes (camera + WiFi delay only)
  8. Turning circle- full lock LEFT then RIGHT; film from above (or 2 coins) to measure each
  9. Top speed     - 1.5 s at the highest throttle; you measure the distance with a tape
  10. Manual drive - drive with the keyboard and record a video (W/S, A/D, SPACE, Q)
  11. Steering range - do the wheels turn further than steer_span? (look at the front wheels)

Always keep a hand near the car. Ctrl+C stops the car at any time.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from car_link import CarConfig, CarLink, CameraStream, ROOT          # noqa: E402


def ask(q: str, default: str = "") -> str:
    a = input(f"{q} " + (f"[{default}] " if default else "")).strip()
    return a or default


def yes(q: str) -> bool:
    return ask(q + " (y/n)", "y").lower().startswith("y")


def hold(link: CarLink, steer: int, throttle: int, seconds: float) -> None:
    t_end = time.time() + seconds
    while time.time() < t_end:
        link.drive_raw(steer, throttle)
        time.sleep(0.05)
    link.stop()


# ----------------------------------------------------------------------------- steps
def step_connection(cfg: CarConfig) -> None:
    print("Opening the camera ...")
    cam = CameraStream(cfg.rtsp_url)
    t0, n, last = time.time(), 0, None
    while time.time() - t0 < 5:
        f, _, _ = cam.read(timeout=1)
        if f is not None:
            n, last = n + 1, f
    cam.close()
    if last is None:
        print("No picture. Check: laptop on the car's WiFi, car on, URL", cfg.rtsp_url)
        return
    path = os.path.join(ROOT, "car_snapshot.jpg")
    cv2.imwrite(path, last)
    print(f"OK: {n / 5:.1f} frames/s, picture {last.shape[1]}x{last.shape[0]}. Snapshot: {path}")


def step_directions(cfg: CarConfig, link: CarLink) -> None:
    print("\nLift the car so the wheels do not touch anything.")
    input("Press ENTER when ready ...")
    hold(link, cfg.steer_center + cfg.steer_span, cfg.throttle_stop, 2.0)
    right = yes("The front wheels just turned. Did they turn to the RIGHT?")
    cfg.steer_reversed = not right
    hold(link, cfg.steer_center, cfg.throttle_stop + 12, 1.0)
    fwd = yes("The wheels just spun. Did they spin FORWARD (the car would drive forward)?")
    cfg.throttle_reversed = not fwd
    a, b = abs(cfg.throttle_start - cfg.throttle_stop), abs(cfg.throttle_max - cfg.throttle_stop)
    cfg.throttle_start, cfg.throttle_max = link.forward(a), link.forward(b)
    cfg.save()
    print(f"Saved: steer_reversed={cfg.steer_reversed}, throttle_reversed={cfg.throttle_reversed}")


def step_dead_zone(cfg: CarConfig, link: CarLink) -> None:
    print("\nCar still lifted. The throttle will rise slowly.")
    print("Press ENTER the moment the wheels START to turn.")
    input("Press ENTER to begin ...")
    pressed = threading.Event()
    threading.Thread(target=lambda: (input(), pressed.set()), daemon=True).start()
    found = None
    for step in range(1, 40):
        b = link.forward(step)
        t_end = time.time() + 0.6
        while time.time() < t_end and not pressed.is_set():
            link.drive_raw(cfg.steer_center, b)
            time.sleep(0.05)
        if pressed.is_set():
            found = b
            break
        print(f"  throttle byte 0x{b:02X}")
    link.stop()
    if found is None:
        print("No answer - nothing saved.")
        return
    cfg.throttle_start = int(found)
    if abs(cfg.throttle_max - cfg.throttle_stop) <= abs(found - cfg.throttle_stop):
        cfg.throttle_max = link.forward(abs(found - cfg.throttle_stop) + 10)
    cfg.save()
    print(f"Saved: throttle_start=0x{found:02X}")


def step_trim(cfg: CarConfig, link: CarLink) -> None:
    print("\nPut the car on the floor with at least 1 m of free space ahead.")
    while True:
        input("Press ENTER to drive straight for 1 s ...")
        hold(link, cfg.steer_center, slow(cfg), 1.0)
        a = ask("Where did it go? (s = straight, l = to the left, r = to the right)", "s").lower()
        if a.startswith("s"):
            break
        right_more = (a.startswith("l")) != cfg.steer_reversed       # went left -> steer more right
        cfg.steer_center += 2 if right_more else -2
        print(f"  steering center now 0x{cfg.steer_center:02X}")
    cfg.save()
    print(f"Saved: steer_center=0x{cfg.steer_center:02X}")


def slow(cfg: CarConfig, extra: int = 3) -> int:
    """A slow forward throttle: just above the dead zone."""
    a = abs(cfg.throttle_start - cfg.throttle_stop) + extra
    return int(cfg.throttle_stop + (-a if cfg.throttle_reversed else a))


def step_delay(cfg: CarConfig, link: CarLink) -> None:
    print("\nAutomatic delay test: the car starts from rest 3 times; the program measures when")
    print("the camera picture starts to move. Car on the floor, 50 cm free ahead.")
    input("Press ENTER to begin ...")
    cam = CameraStream(cfg.rtsp_url)
    results = []
    try:
        for k in range(3):
            link.stop()
            time.sleep(1.5)
            base = None
            for _ in range(10):                                        # still picture + its noise
                f, _, _ = cam.read(timeout=1)
                if f is not None:
                    g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
                    base = g if base is None else base
            noise = []
            for _ in range(8):
                f, _, _ = cam.read(timeout=1)
                g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
                noise.append(float(np.mean(cv2.absdiff(g, base))))
            thr = max(np.mean(noise) + 4 * np.std(noise), np.mean(noise) + 1.5)
            t0 = time.time()
            moved = None
            while time.time() - t0 < 1.5:
                link.drive_raw(cfg.steer_center, slow(cfg, 6))
                f, _, tf = cam.read(timeout=0.2)
                if f is None:
                    continue
                g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
                if float(np.mean(cv2.absdiff(g, base))) > thr:
                    moved = tf - t0
                    break
            link.stop()
            if moved is not None:
                results.append(moved)
                print(f"  run {k + 1}: {moved * 1000:.0f} ms")
            else:
                print(f"  run {k + 1}: no motion seen")
            time.sleep(1.0)
    finally:
        link.stop()
        cam.close()
    if results:
        cfg.latency_s = round(float(np.median(results)), 3)
        cfg.save()
        print(f"Saved: latency_s={cfg.latency_s}  (median of {len(results)})")


def step_video_delay(cfg: CarConfig, link: CarLink) -> None:
    """Video delay only: the car's camera looks at the laptop screen, which switches between
    black and white. The time until the camera picture changes = camera + WiFi + decoding."""
    print("\nPoint the car's camera at the laptop screen (about 20-40 cm away, screen filling most")
    print("of the picture). A window will flash black / white 6 times.")
    input("Press ENTER to begin ...")
    cam = CameraStream(cfg.rtsp_url)
    win = "Video delay test"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    black, white = np.zeros((600, 900, 3), np.uint8), np.full((600, 900, 3), 255, np.uint8)

    def level():
        f, _, t = cam.read(timeout=1)
        if f is None:
            return None, t
        h, w = f.shape[:2]
        return float(cv2.cvtColor(f[h // 4:3 * h // 4, w // 4:3 * w // 4], cv2.COLOR_BGR2GRAY).mean()), t

    results = []
    try:
        state = False
        cv2.imshow(win, black)
        cv2.waitKey(300)
        t_end = time.time() + 1.5
        lo = []
        while time.time() < t_end:
            v, _ = level()
            if v is not None:
                lo.append(v)
            cv2.waitKey(1)
        for k in range(6):
            state = not state
            cv2.imshow(win, white if state else black)
            cv2.waitKey(1)
            t0 = time.time()
            ref = np.median(lo[-5:]) if lo else 0
            seen = None
            lo = []
            while time.time() - t0 < 2.0:
                v, tf = level()
                cv2.waitKey(1)
                if v is None:
                    continue
                lo.append(v)
                if seen is None and abs(v - ref) > 25:
                    seen = tf - t0
            if seen is not None:
                results.append(seen)
                print(f"  flash {k + 1}: {seen * 1000:.0f} ms")
            else:
                print(f"  flash {k + 1}: change not seen (is the camera looking at the screen?)")
    finally:
        cam.close()
        cv2.destroyWindow(win)
    if results:
        cfg.video_delay_s = round(float(np.median(results)), 3)
        cfg.save()
        print(f"Saved: video_delay_s={cfg.video_delay_s}")


def step_circle(cfg: CarConfig, link: CarLink) -> None:
    print("\nThe car drives full circles: first full LEFT, then full RIGHT (4 s each).")
    print("Put the car on the floor with about 1 x 1 m free space around it.")
    print("Easiest way to measure: film it from ABOVE with your phone, with a ruler, a sheet of")
    print("A4 paper (29.7 cm) or the track board (70 x 100 cm) in the picture, and send the video.")
    print("Or measure by hand: put a coin where the car's MIDDLE is when it starts; when it is")
    print("half-way round (facing back), put a 2nd coin under its middle. Distance between the")
    print("coins = the diameter.")
    extra = cfg.turn_power or 10
    radius = {}
    pick = ask("Which circle? (l = left, r = right, b = both)", "b").lower()[:1]
    sides = [s for s in (("LEFT", -1), ("RIGHT", 1)) if pick == "b" or s[0][0].lower() == pick]
    for side, sign in sides:
        other = "RIGHT" if side == "LEFT" else "LEFT"
        print(f"\n{side} circle: put the pink board on the car's {other} side, about 20 cm away")
        print("(the car turns away from it). Start filming from above, board and car in the picture.")
        steer = cfg.steer_center + sign * (-1 if cfg.steer_reversed else 1) * cfg.steer_span
        while True:
            input(f"\nPress ENTER to drive a full {side} circle (power: dead zone + {extra}) ...")
            hold(link, steer, slow(cfg, extra), 4.0)
            a = ask(f"Did it drive round smoothly? (y = yes, n = it stopped / too slow, f = too fast)", "y")
            if a.lower().startswith("y"):
                break
            extra = extra + 5 if a.lower().startswith("n") else max(3, extra - 3)
            if extra > 60:
                print("Even high power does not move it - check the battery.")
                return
        d = ask(f"{side} circle: diameter in cm (ENTER = I filmed it / will measure later):", "")
        if d:
            radius[side] = float(d) / 200.0
    if "LEFT" in radius:
        cfg.turn_radius_left_m = round(radius["LEFT"], 3)
    if "RIGHT" in radius:
        cfg.turn_radius_right_m = round(radius["RIGHT"], 3)
    if radius:
        cfg.turn_radius_m = round(sum(radius.values()) / len(radius), 3)
    cfg.turn_power = extra
    cfg.save()
    print(f"Saved: left {cfg.turn_radius_left_m} m, right {cfg.turn_radius_right_m} m, "
          f"power in a full turn = dead zone + {extra}")


def step_floor_start(cfg: CarConfig, link: CarLink) -> None:
    """The dead zone measured in the air is too low on the floor (the car's weight, friction).
    Here the power rises with the car ON THE FLOOR until the camera sees it move."""
    print("\nCar on the floor, 50 cm free ahead. The power rises slowly until the camera sees motion.")
    input("Press ENTER to begin ...")
    cam = CameraStream(cfg.rtsp_url)
    found = None
    try:
        def gray():
            f, _, _ = cam.read(timeout=1)
            return None if f is None else cv2.GaussianBlur(
                cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
        base = None
        for _ in range(10):
            g = gray()
            base = g if g is not None else base
        noise = [float(np.mean(cv2.absdiff(gray(), base))) for _ in range(8)]
        thr = max(np.mean(noise) + 4 * np.std(noise), np.mean(noise) + 1.5)
        for step in range(abs(cfg.throttle_start - cfg.throttle_stop), 60):
            t_end = time.time() + 0.5
            moved = False
            while time.time() < t_end:
                link.drive_raw(cfg.steer_center, link.forward(step))
                g = gray()
                if g is not None and float(np.mean(cv2.absdiff(g, base))) > thr:
                    moved = True
                    break
            print(f"  power {step}")
            if moved:
                found = step
                break
    finally:
        link.stop()
        cam.close()
    if found is None:
        print("No motion seen - nothing saved.")
        return
    cfg.throttle_start = link.forward(found)
    if abs(cfg.throttle_max - cfg.throttle_stop) <= found:
        cfg.throttle_max = link.forward(found + 20)
    cfg.save()
    print(f"Saved: throttle_start=0x{cfg.throttle_start:02X} (lowest power that moves the car on the floor)")


def step_speed(cfg: CarConfig, link: CarLink) -> None:
    print(f"\nThe car drives straight for 1.5 s at the top throttle (0x{cfg.throttle_max:02X}).")
    print("Mark the start, then measure the distance it drove. Needs about 2 m of space.")
    if not yes("Ready, with 2 m free ahead?"):
        return
    hold(link, cfg.steer_center, link.throttle_byte(100), 1.5)
    d = ask("Distance driven in cm:", "")
    if d:
        # about 0.25 s is lost accelerating, so the speed is distance / (1.5 - 0.25)
        cfg.speed_ms_at_max = round(float(d) / 100.0 / 1.25, 2)
        cfg.save()
        print(f"Saved: speed_ms_at_max={cfg.speed_ms_at_max} m/s")
    if yes("Try a higher top throttle (+4)?"):
        cfg.throttle_max = link.forward(abs(cfg.throttle_max - cfg.throttle_stop) + 4)
        cfg.save()
        print(f"  throttle_max now 0x{cfg.throttle_max:02X} - run this step again to measure it")


def step_manual(cfg: CarConfig, link: CarLink) -> None:
    cam = CameraStream(cfg.rtsp_url)
    out = os.path.join(ROOT, "recordings", "manual_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    writer = None
    wheel, speed = 50.0, 0.0
    print("Click the window. W/S faster/slower, A/D steer, C center, SPACE stop, Q quit. Recording ...")
    try:
        while True:
            f, _, _ = cam.read(timeout=0.5)
            if f is None:
                link.stop()
                continue
            if writer is None:
                writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), cam.fps, (f.shape[1], f.shape[0]))
            writer.write(f)
            link.drive(wheel, speed)
            v = cv2.resize(f, (640, int(640 * f.shape[0] / f.shape[1])))
            cv2.putText(v, f"Wheel {wheel:.0f}  Speed {speed:.0f}", (10, 30), 0, 0.8, (255, 255, 255), 2)
            cv2.imshow("Manual drive", v)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            wheel = {ord("a"): max(0, wheel - 10), ord("d"): min(100, wheel + 10), ord("c"): 50}.get(k, wheel)
            speed = {ord("w"): min(100, speed + 10), ord("s"): max(0, speed - 10), ord(" "): 0}.get(k, speed)
    finally:
        link.stop()
        cam.close()
        if writer:
            writer.release()
            print("Saved", out)
        cv2.destroyAllWindows()


def step_steer_range(cfg: CarConfig, link: CarLink) -> None:
    """Does the steering turn further than steer_span? Look at the FRONT WHEELS. Each side alone."""
    print("\nPut the car on the floor (it does NOT drive) and look at the FRONT WHEELS from above.")
    side = ask("Which side? (l = left, r = right)", "l").lower()[:1]
    sign = (-1 if side == "l" else 1) * (-1 if cfg.steer_reversed else 1)
    name = "LEFT" if side == "l" else "RIGHT"
    for span in (64, 80, 96, 112, 127):
        input(f"Press ENTER: wheels to the {name} with span {span} ...")
        hold(link, cfg.steer_center + sign * span, cfg.throttle_stop, 2.0)
    best = ask(f"Biggest value where the wheels still turned FURTHER to the {name} (64/80/96/112/127):", "")
    if best.strip().isdigit():
        if side == "l":
            cfg.steer_span_left = int(best)
        else:
            cfg.steer_span_right = int(best)
        cfg.save()
        print(f"Saved steer_span_{'left' if side == 'l' else 'right'}={best}. "
              f"Now film step 8 ({side}) again so the program knows the new circle.")


STEPS = [("Connection", step_connection), ("Directions (car lifted)", step_directions),
         ("Dead zone (car lifted)", step_dead_zone), ("Straight trim", step_trim),
         ("Start power on the floor (automatic)", step_floor_start),
         ("Delay (automatic)", step_delay), ("Video delay (camera looks at the laptop screen)", step_video_delay), ("Turning circle", step_circle),
         ("Top speed", step_speed), ("Manual drive + record", step_manual),
         ("Steering range (look at the wheels)", step_steer_range)]


def main() -> None:
    cfg = CarConfig.load()
    link = CarLink(cfg, watchdog_s=1.0)
    try:
        while True:
            print("\nCar check  (results saved in car.json)")
            for i, (name, _) in enumerate(STEPS, 1):
                print(f"  {i}. {name}")
            print("  0. Quit")
            a = ask("Step:", "0")
            if a == "0" or not a.isdigit() or not 1 <= int(a) <= len(STEPS):
                break
            name, fn = STEPS[int(a) - 1]
            try:
                fn(cfg) if fn is step_connection else fn(cfg, link)
            except ConnectionError as e:
                print(e, "- is the laptop on the car's WiFi?")
            link.stop()
    except KeyboardInterrupt:
        pass
    finally:
        link.close()
        print("\nCar stopped. Settings in car.json:")
        print(open(os.path.join(ROOT, "car.json")).read() if os.path.exists(os.path.join(ROOT, "car.json"))
              else "  (nothing saved yet)")


if __name__ == "__main__":
    main()
