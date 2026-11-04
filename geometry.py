"""Pinhole camera on the car and flat-ground back-projection.

Car frame: x forward, y left, z up, origin on the ground under the camera.
The camera sits at height h and is pitched down by `pitch` radians.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    fx: float = 900.0
    fy: float = 900.0
    cx: float = 640.0
    cy: float = 360.0
    width: int = 1280
    height: int = 720
    h: float = 1.0          # camera height above the ground (m)
    pitch: float = np.deg2rad(5.0)  # tilt below horizontal (rad)

    def axes(self, pitch=None):
        """Camera right, down, forward axes expressed in the car frame."""
        t = self.pitch if pitch is None else pitch
        right = np.array([0.0, -1.0, 0.0])
        down = np.array([-np.sin(t), 0.0, -np.cos(t)])
        fwd = np.array([np.cos(t), 0.0, -np.sin(t)])
        return right, down, fwd

    def project(self, pts, pitch=None):
        """(N,3) car-frame points -> (N,2) pixels and (N,) depth along the optical axis."""
        r, d, f = self.axes(pitch)
        p = np.atleast_2d(pts) - np.array([0.0, 0.0, self.h])
        X, Y, Z = p @ r, p @ d, p @ f
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = np.stack([self.fx * X / Z + self.cx, self.fy * Y / Z + self.cy], axis=1)
        return uv, Z

    def ground_point(self, uv, pitch=None):
        """(N,2) pixels of cone base points -> (N,2) ground (x, y) in the car frame.

        Assumes the ground is flat and the pitch is known. Pixels above the
        horizon have no ground intersection and come back as NaN.
        """
        r, d, f = self.axes(pitch)
        uv = np.atleast_2d(uv)
        X = (uv[:, 0] - self.cx) / self.fx
        Y = (uv[:, 1] - self.cy) / self.fy
        ray = X[:, None] * r + Y[:, None] * d + f  # (N,3)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(ray[:, 2] < 0, -self.h / ray[:, 2], np.nan)
        return ray[:, :2] * t[:, None]
