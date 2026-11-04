"""Sample gallery: individual frames, with the 2D->3D predictions next to the ground truth.

    python3 samples.py                  # 4 random frames, saved to results/samples.png and shown
    python3 samples.py --n 6 --seed 3
    python3 samples.py --frames 10 200 --no-pitch-noise   # specific frames, camera pitch perfectly known

Each row is one frame.
Left: the (simulated) camera image. Cones are drawn as triangles; a dot on a cone's base means the
detector found it, a cone with no dot was missed, and a red dot is a phantom detection.
Right: the same frame from above, in the car's frame (car at the bottom, driving up the page).
Hollow circles are where the cones really are, filled dots are where flat-ground projection put
them, and the grey line between them is the error (labelled in metres).
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from geometry import Camera
from sim import detect, drive, make_track

CONE = {0: "tab:blue", 1: "gold"}
OUT = Path(__file__).parent / "results"
CONE_H, CONE_HALF_W = 0.325, 0.114  # FSAE small cone (m)


def car_frame(pose, pts):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return (pts - pose[:2]) @ np.array([[c, -s], [s, c]])


def draw_image(ax, cam, car, colours, pitch, uv, col, ids):
    hy = cam.cy - cam.fy * np.tan(pitch)
    ax.add_patch(plt.Rectangle((0, 0), cam.width, hy, color="#cfe3f5"))
    ax.add_patch(plt.Rectangle((0, hy), cam.width, cam.height - hy, color="#b9b9b0"))
    r = np.hypot(*car.T)
    for j in np.argsort(-r):  # far cones first so near ones are drawn on top
        x, y = car[j]
        if x < 0.5 or r[j] > 25:
            continue
        tri, Z = cam.project(np.array([[x, y + CONE_HALF_W, 0], [x, y - CONE_HALF_W, 0], [x, y, CONE_H]]), pitch)
        if np.all(Z > 0):
            ax.add_patch(plt.Polygon(tri, closed=True, fc=CONE[colours[j]], ec="k", lw=0.5))
    real = ids >= 0
    ax.scatter(*uv[real].T, s=22, c="k", zorder=3)
    ax.scatter(*uv[~real].T, s=40, c="red", marker="o", zorder=3)
    ax.set_xlim(0, cam.width), ax.set_ylim(cam.height, 0), ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])


def draw_topdown(ax, cam, car, colours, pred, col, ids, max_range=25):
    for rr in (5, 10, 15, 20, 25):
        t = np.linspace(-np.pi / 2, np.pi / 2, 100)
        ax.plot(rr * np.sin(t), rr * np.cos(t), color="0.85", lw=0.6, zorder=0)
        ax.text(0.3, rr + 0.2, f"{rr} m", fontsize=7, color="0.5")
    hf = np.arctan2(cam.cx, cam.fx)
    for a in (-hf, hf):
        ax.plot([0, max_range * np.sin(a)], [0, max_range * np.cos(a)], ":", color="0.6", lw=0.8)

    near = (car[:, 0] > 0) & (np.hypot(*car.T) < max_range + 3)
    for c in (0, 1):
        m = near & (colours == c)
        ax.scatter(-car[m, 1], car[m, 0], s=70, facecolors="none", edgecolors=CONE[c], lw=1.3)

    errs = []
    for p, c, i in zip(pred, col, ids):
        if not np.all(np.isfinite(p)):
            continue
        if i < 0:
            ax.scatter(-p[1], p[0], s=45, c="red", marker="x", lw=2)
            continue
        t = car[i]
        e = np.linalg.norm(p - t)
        errs.append(e)
        ax.plot([-t[1], -p[1]], [t[0], p[0]], color="0.4", lw=1)
        ax.scatter(-p[1], p[0], s=22, c=CONE[c], edgecolors="k", lw=0.5, zorder=3)
        if e > 0.3:
            ax.text(-p[1] + 0.3, p[0], f"{e:.1f}", fontsize=7)
    ax.add_patch(plt.Polygon([[0, 0.8], [-0.5, -0.6], [0.5, -0.6]], fc="k"))
    ax.set_xlim(-14, 14), ax.set_ylim(-1.5, 28), ax.set_aspect("equal")
    ax.set_xlabel("right (m)"), ax.set_ylabel("forward (m)")
    return np.array(errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, nargs="+", help="specific frame numbers (0-414) instead of random ones")
    ap.add_argument("--no-pitch-noise", action="store_true", help="camera pitch exactly as calibrated")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    cam = Camera()
    centre, cones, colours = make_track()
    poses, _, _ = drive(centre, laps=1)
    frames = args.frames or sorted(rng.choice(len(poses), args.n, replace=False))
    pn = 0.0 if args.no_pitch_noise else np.deg2rad(1.0)

    fig, axes = plt.subplots(len(frames), 2, figsize=(14, 3.9 * len(frames)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1.6, 1]))
    for (axi, axt), k in zip(axes, frames):
        uv, col, pitch, ids = detect(poses[k], cones, colours, cam, rng, pitch_noise=pn, return_ids=True)
        car = car_frame(poses[k], cones)
        pred = cam.ground_point(uv)  # the prediction: assumes flat ground and the calibrated pitch
        draw_image(axi, cam, car, colours, pitch, uv, col, ids)
        errs = draw_topdown(axt, cam, car, colours, pred, col, ids)
        missed = int(np.sum((car[:, 0] > 0.5) & (np.hypot(*car.T) < 25))) - int(np.sum(ids >= 0))
        axi.set_title(f"frame {k}: camera pitch off by {np.rad2deg(pitch - cam.pitch):+.2f} deg, "
                      f"{int(np.sum(ids >= 0))} detections, {int(np.sum(ids < 0))} phantom, ~{max(missed, 0)} missed or out of view",
                      fontsize=9)
        axt.set_title(f"prediction vs truth: median error {np.median(errs):.2f} m, worst {errs.max():.2f} m"
                      if len(errs) else "no detections", fontsize=9)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    out = OUT / "samples.png"
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
