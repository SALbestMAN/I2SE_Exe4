"""
Link to the real car: camera in, commands out.

    CarConfig    - the car's numbers, saved in car.json (filled in by car_check.py)
    CarLink      - sends Wheel/Speed to the car over UDP, 20 times per second (heartbeat),
                   and always leaves the car stopped when the program ends
    CameraStream - reads the car's RTSP video in the background and always gives the
                   NEWEST frame (old frames are dropped, so the delay does not grow)

Protocol (from the course's starting code, beginner_car_control.py):
    16-byte UDP packet to 172.16.11.1:23458
    byte 9  = steering  (0x80 straight, 0x40 .. 0xC0 full lock)
    byte 10 = throttle  (0x80 stop, above = forward)
    byte 14 = checksum  = byte9 XOR byte10 XOR byte11
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from dataclasses import asdict, dataclass, fields

import cv2

from geometry import full_frame

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAR_JSON = os.path.join(ROOT, "car.json")

BASE_PACKET = bytes.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")


@dataclass
class CarConfig:
    car_ip: str = "172.16.11.1"
    control_port: int = 23458
    rtsp_url: str = "rtsp://172.16.11.1/live/ch00_1"
    steer_center: int = 0x80          # byte that drives straight (trim)
    steer_span: int = 0x40            # center +- span = full lock
    steer_reversed: bool = False      # True if a bigger byte turns LEFT
    throttle_stop: int = 0x80
    throttle_start: int = 0x84        # lowest byte that moves the car (dead zone)
    throttle_max: int = 0x96          # byte used for Speed 100% (raise carefully)
    throttle_reversed: bool = False   # True if a bigger byte drives BACKWARD
    latency_s: float = 0.12           # camera + WiFi + car delay (measured by car_check.py)
    video_delay_s: float = 0.0        # camera + WiFi only (screen flash test; 0 = not measured)
    turn_radius_m: float = 0.0        # measured by car_check.py (0 = not measured yet); average of both sides
    turn_radius_left_m: float = 0.0   # full lock to the left
    steer_span_left: int = 0          # 0 = same as steer_span (some cars turn less to one side)
    steer_span_right: int = 0
    turn_radius_right_m: float = 0.0  # full lock to the right
    turn_power: int = 0               # extra power (above throttle_start) a full turn needs
    speed_ms_at_max: float = 0.0      # measured by car_check.py (0 = not measured yet), real m/s
    world_scale: float = 1.86         # simulator metres per real metre (road 0.22 m in the simulator,
                                      # about 0.118 m on the real boards; see photo_track.py)

    @staticmethod
    def load(path: str = CAR_JSON) -> "CarConfig":
        cfg = CarConfig()
        if os.path.exists(path):
            data = json.load(open(path))
            for f in fields(CarConfig):
                if f.name in data:
                    setattr(cfg, f.name, data[f.name])
        return cfg

    def save(self, path: str = CAR_JSON) -> None:
        json.dump(asdict(self), open(path, "w"), indent=2)


def build_packet(steer_byte: int, throttle_byte: int) -> bytes:
    p = bytearray(BASE_PACKET)
    p[9] = max(0, min(255, int(steer_byte)))
    p[10] = max(0, min(255, int(throttle_byte)))
    p[14] = p[9] ^ p[10] ^ p[11]
    return bytes(p)


class CarLink:
    """Wheel 0..100 (50 = straight, 100 = full right) and Speed 0..100 -> UDP packets.
    A background thread repeats the latest command 20 times per second. If the program
    stops sending new commands for `watchdog_s`, the car is stopped automatically."""

    def __init__(self, cfg: CarConfig, watchdog_s: float = 0.4, rate_hz: float = 20.0):
        self.cfg = cfg
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addr = (cfg.car_ip, cfg.control_port)
        self.watchdog_s = watchdog_s
        self.period = 1.0 / rate_hz
        self._lock = threading.Lock()
        self._bytes = (cfg.steer_center, cfg.throttle_stop)
        self._last_cmd = time.time()
        self._running = True
        self.packets_sent = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # -- mapping ---------------------------------------------------------------
    def steer_byte(self, wheel: float) -> int:
        c = self.cfg
        x = (max(0.0, min(100.0, wheel)) - 50.0) / 50.0          # -1 left .. +1 right
        if c.steer_reversed:
            x = -x
        span = c.steer_span
        side_left = (x < 0) != c.steer_reversed                    # wheel < 50 = left
        if side_left and c.steer_span_left:
            span = c.steer_span_left
        if not side_left and c.steer_span_right:
            span = c.steer_span_right
        return int(max(0, min(255, round(c.steer_center + x * span))))

    def throttle_byte(self, speed: float) -> int:
        c = self.cfg
        if speed <= 0.5:
            return c.throttle_stop
        s = max(0.0, min(100.0, speed)) / 100.0
        a, b = abs(c.throttle_start - c.throttle_stop), abs(c.throttle_max - c.throttle_stop)
        return self.forward(a + s * (b - a))

    def forward(self, amount: float) -> int:
        """Throttle byte `amount` steps above stop, in the forward direction."""
        c = self.cfg
        return int(round(c.throttle_stop + (-amount if c.throttle_reversed else amount)))

    # -- commands --------------------------------------------------------------
    def drive(self, wheel: float, speed: float) -> None:
        with self._lock:
            self._bytes = (self.steer_byte(wheel), self.throttle_byte(speed))
            self._last_cmd = time.time()
        self._send(*self._bytes)

    def drive_raw(self, steer_byte: int, throttle_byte: int) -> None:
        with self._lock:
            self._bytes = (steer_byte, throttle_byte)
            self._last_cmd = time.time()
        self._send(*self._bytes)

    def stop(self) -> None:
        with self._lock:
            self._bytes = (self.cfg.steer_center, self.cfg.throttle_stop)
            self._last_cmd = time.time()
        for _ in range(5):
            self._send(*self._bytes)
            time.sleep(0.02)

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1)
        for _ in range(10):                                      # make sure "stop" arrives
            self._send(self.cfg.steer_center, self.cfg.throttle_stop)
            time.sleep(0.05)
        self.sock.close()

    # -- heartbeat -------------------------------------------------------------
    def _send(self, s: int, t: int) -> None:
        try:
            self.sock.sendto(build_packet(s, t), self.addr)
            self.packets_sent += 1
        except OSError:
            pass                                                  # WiFi hiccup: next beat retries

    def _loop(self) -> None:
        while self._running:
            with self._lock:
                s, t = self._bytes
                if time.time() - self._last_cmd > self.watchdog_s:
                    s, t = self.cfg.steer_center, self.cfg.throttle_stop   # program stalled: stop
            self._send(s, t)
            time.sleep(self.period)


class CameraStream:
    """Background reader that keeps only the newest frame.
    Source: the car's RTSP URL, or a video file (played at its real speed, for testing)."""

    def __init__(self, source: str):
        if source.startswith("rtsp"):
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                                  "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0")
        self.source = source
        self.is_file = not source.startswith("rtsp")
        # one decoding thread: every extra thread keeps one more old picture (more delay)
        self.cap = (cv2.VideoCapture(source, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1,
                                                         cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 6000,
                                                         cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
                    if source.startswith("rtsp") else cv2.VideoCapture(source))
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise ConnectionError(f"Cannot open the video: {source}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 120 else 25.0
        self._frame = None
        self._time = 0.0
        self._count = 0
        self._cond = threading.Condition()
        self._running = True
        self.ended = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        t_next = time.time()
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                if self.is_file:
                    self.ended = True
                    break
                time.sleep(0.01)
                continue
            if self.is_file:                                      # play a file at its real speed
                t_next += 1.0 / self.fps
                time.sleep(max(0.0, t_next - time.time()))
            if self.is_file:
                frame = full_frame(frame)                         # a cropped recording
            with self._cond:
                self._frame, self._time = frame, time.time()
                self._count += 1
                self._cond.notify_all()
        self.cap.release()                                        # only here: never while reading

    def read(self, timeout: float = 1.0):
        """Wait for a frame newer than the last one returned. Returns (frame, number, time)
        or (None, ...) on timeout."""
        with self._cond:
            last = getattr(self, "_last_read", 0)
            self._cond.wait_for(lambda: self._count > last or self.ended, timeout=timeout)
            if self._count == last:
                return None, self._count, self._time
            self._last_read = self._count
            return self._frame, self._count, self._time

    def leave(self) -> None:
        """Give this connection up without waiting; its thread closes it."""
        self._running = False

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1)
