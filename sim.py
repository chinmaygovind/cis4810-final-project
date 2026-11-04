"""Synthetic FSAE trackdrive: cone layout, a lap of car poses, noisy odometry, noisy detections.

Stands in for real recordings until we have a surveyed layout and logged laps.
Colours: 0 = blue (left boundary), 1 = yellow (right boundary).
"""
import numpy as np

from geometry import Camera

BLUE, YELLOW = 0, 1


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def make_track(R=30.0, width=3.0, spacing=4.0, n=4000):
    """Closed wobbly loop. Returns centreline (n,2) and cones (M,2) with colours (M,)."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = R * (1 + 0.25 * np.sin(2 * t) + 0.1 * np.cos(3 * t))
    c = np.stack([r * np.cos(t), 0.6 * r * np.sin(t)], axis=1)
    tang = np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    normal = np.stack([-tang[:, 1], tang[:, 0]], axis=1)  # points left (track runs CCW)

    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    idx = np.searchsorted(s, np.arange(0, s[-1], spacing))
    left = c[idx] + width / 2 * normal[idx]
    right = c[idx] - width / 2 * normal[idx]
    cones = np.vstack([left, right])
    colours = np.array([BLUE] * len(idx) + [YELLOW] * len(idx))
    return c, cones, colours


def drive(centre, v=8.0, dt=0.05, laps=1.0):
    """Poses (T,3) = (x, y, yaw) driving the centreline at constant speed, plus the true (v, w) per step."""
    seg = np.linalg.norm(np.diff(centre, axis=0, append=centre[:1]), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]
    loop = np.vstack([centre, centre[:1]])
    st = np.arange(0, laps * L, v * dt)
    x = np.interp(st % L, s, loop[:, 0])
    y = np.interp(st % L, s, loop[:, 1])
    yaw = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    w = np.gradient(yaw) / dt
    # Integrate the same unicycle model the filter uses, so odometry and truth agree exactly
    # (the path then strays a few dm from the centreline, which doesn't matter).
    pose = np.zeros((len(st), 3))
    pose[0] = x[0], y[0], yaw[0]
    for k in range(1, len(st)):
        px, py, th = pose[k - 1]
        pose[k] = px + v * dt * np.cos(th), py + v * dt * np.sin(th), th + w[k] * dt
    pose[:, 2] = wrap(pose[:, 2])
    return pose, np.full(len(st), v), w


def odometry(v, w, rng, sv=0.05, sw=0.02, w_bias=0.01):
    """Wheel speed and yaw rate as the car would report them: relative noise on v, noise plus bias on w."""
    return v * (1 + sv * rng.standard_normal(len(v))), w + w_bias + sw * rng.standard_normal(len(w))


def detect(pose, cones, colours, cam: Camera, rng, px_noise=1.5, pitch_noise=np.deg2rad(1.0),
           max_range=25.0, p_miss_far=0.4, p_colour_flip=0.02, n_false=0.3, return_ids=False):
    """What the segmentation model would hand us for one frame.

    Returns pixels (K,2) of cone base points, their colours (K,), and the true
    pitch used for the frame (chassis pitch wobbles from braking and bumps; the
    estimator does not know it).
    """
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    rel = cones - [x, y]
    car = np.stack([c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]], axis=1)
    rng_ = np.linalg.norm(car, axis=1)

    pitch = cam.pitch + pitch_noise * rng.standard_normal()
    uv, Z = cam.project(np.column_stack([car, np.zeros(len(car))]), pitch)
    vis = (Z > 0.5) & (rng_ < max_range) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) \
        & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
    vis &= rng.random(len(car)) > p_miss_far * (rng_ / max_range) ** 2  # far cones get missed more

    uv = uv[vis] + px_noise * rng.standard_normal((vis.sum(), 2))
    col = colours[vis].copy()
    flip = rng.random(len(col)) < p_colour_flip
    col[flip] = 1 - col[flip]

    k = rng.poisson(n_false)  # phantom cones somewhere below the horizon
    if k:
        fp = np.column_stack([rng.uniform(0, cam.width, k), rng.uniform(cam.cy + 40, cam.height, k)])
        uv = np.vstack([uv, fp])
        col = np.concatenate([col, rng.integers(0, 2, k)])
    if return_ids:  # which true cone each detection came from, -1 for phantoms
        return uv, col, pitch, np.concatenate([np.flatnonzero(vis), np.full(k, -1)])
    return uv, col, pitch
