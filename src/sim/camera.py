"""
Camera: turn the top-down track picture into what the car's FPV camera sees.

For every pixel of the camera image we know (once, at start-up) which direction
its ray points to. When the car moves we only rotate and move those rays and look
up where they hit the floor -> one cv2.remap per frame, a few milliseconds.

The settings below were chosen to match the real videos:
  * horizon a bit below the middle of the image (about 53% of the height)
  * very wide lens with barrel distortion (straight lines bend near the edges)
  * camera only a few centimetres above the floor
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from geometry import CameraGeometry


@dataclass
class CameraConfig(CameraGeometry):
    """Camera settings. The geometry (height, lens, horizon) lives in geometry.py so the
    driving code and the simulator always use the same numbers."""
    max_range_m: float = 3.5     # floor further than this is not drawn


class Camera:
    def __init__(self, config: CameraConfig | None = None):
        self.cfg = c = config or CameraConfig()
        W, H = c.width, c.height
        u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        right, down = c.rays(u, v)                         # ray: forward = 1
        self.valid = down > 1e-4
        t = np.where(self.valid, c.height_m / np.maximum(down, 1e-4), 0)
        self.valid &= t < c.max_range_m
        self.fwd_d = (t * 1.0).astype(np.float32)          # metres forward
        self.right_d = (t * right).astype(np.float32)      # metres to the right
        # background above the horizon: a plain wall, slightly darker at the top
        wall = np.linspace(0.82, 1.0, H, dtype=np.float32)[:, None, None] * np.array([205, 208, 212], np.float32)
        self.wall = np.broadcast_to(wall, (H, W, 3)).astype(np.uint8)
        self.floor_rows = int(np.argmax(self.valid.any(1)))

    def render(self, top_map: np.ndarray, mpp: float, x: float, y: float, yaw: float,
               floor_color=(70, 95, 125)) -> np.ndarray:
        cs, sn = math.cos(yaw), math.sin(yaw)
        gx = x + self.fwd_d * cs - self.right_d * sn
        gy = y + self.fwd_d * sn + self.right_d * cs
        mx, my = gx / mpp, gy / mpp
        mx[~self.valid] = -10
        img = cv2.remap(top_map, mx, my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=floor_color)
        img[~self.valid] = self.wall[~self.valid]
        return img
