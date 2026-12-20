"""
Camera geometry: turn an image point into a point on the floor (metres).

The camera looks forward from a known height. A pixel below the horizon sees the
floor at one exact spot, so every pixel can be converted to:
    forward  (m in front of the camera)
    right    (m to the right, negative = left)

The same numbers are used by the simulator to draw the image, so the two always agree.
They were calibrated against the real FPV videos (see docs/simulation.md). If the real
camera is mounted differently, change them here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class CameraGeometry:
    width: int = 848             # reference image size (any image with the same shape ratio works)
    height: int = 478
    height_m: float = 0.06       # camera height above the floor
    hfov_deg: float = 118.0      # horizontal field of view
    horizon: float = 0.535       # horizon row as a fraction of the image height
    distortion: float = 0.12     # barrel distortion strength (0 = none)

    @property
    def f(self) -> float:
        return (self.width / 2) / math.tan(math.radians(self.hfov_deg) / 2)

    def rays(self, u, v):
        """Pixel (u, v) in reference-image pixels -> ray (right, down) for forward = 1."""
        f = self.f
        xd = (np.asarray(u, dtype=np.float64) - self.width / 2) / f
        yd = (np.asarray(v, dtype=np.float64) - self.horizon * self.height) / f
        r2 = (xd ** 2 + yd ** 2) / ((self.width / 2 / f) ** 2)
        scale = 1 + self.distortion * r2
        return xd * scale, yd * scale

    def to_ground(self, u, v):
        """Pixels -> (forward, right) in metres. Points at or above the horizon give NaN."""
        right, down = self.rays(u, v)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(down > 1e-4, self.height_m / down, np.nan)
        return t, t * right

    def to_ground_from(self, u, v, img_w: int, img_h: int):
        """Same, for points given in another image size (e.g. the small work image)."""
        su, sv = self.width / img_w, self.height / img_h
        return self.to_ground(np.asarray(u) * su, np.asarray(v) * sv)

    def from_ground(self, fw, rt, img_w: int, img_h: int):
        """(forward, right) metres -> pixels in an image of size img_w x img_h (inverse of
        to_ground_from; the lens distortion is undone by a few fixed-point steps)."""
        fw = np.asarray(fw, dtype=np.float64)
        rt = np.asarray(rt, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            xu, yu = rt / fw, self.height_m / fw
        xd, yd = xu, yu
        for _ in range(6):
            r2 = (xd ** 2 + yd ** 2) / ((self.width / 2 / self.f) ** 2)
            xd, yd = xu / (1 + self.distortion * r2), yu / (1 + self.distortion * r2)
        u = (xd * self.f + self.width / 2) * img_w / self.width
        v = (yd * self.f + self.horizon * self.height) * img_h / self.height
        return u, v

