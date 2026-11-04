"""Frame-by-frame visualizer for the projection + EKF-SLAM pipeline on the simulated track.

    python3 viz.py                       # interactive: slider, space = play/pause, left/right = step
    python3 viz.py --window 0            # whole track instead of following the car
    python3 viz.py --save results/slam.mp4 --every 2     # write a video (.mp4 or .gif)

Left: what the camera sees. Hollow circles are where the true cones land in the image; filled dots
are the detections handed to the pipeline (colour = detected class). Each detection's outline shows
what SLAM did with it: green = matched an existing landmark, orange = started a new landmark,
grey = ambiguous (dropped), light = beyond max range (ignored).

Right: top-down world view. Hollow circles are the true cones, x marks the mapped landmarks with their
2-sigma ellipses (faded until seen twice). Black is the true car and path, green the EKF estimate,
red dashed odometry alone. Detections are drawn where flat-ground projection put them, seen from
the EKF pose; green lines join each match to its landmark.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.widgets import Slider

from geometry import Camera
from run import slam_lap
from sim import make_track

CONE = {0: "tab:blue", 1: "gold"}
EDGE = {"match": "limegreen", "new": "darkorange", "ambiguous": "grey", "skip": "lightgrey"}
CIRCLE = np.stack([np.cos(np.linspace(0, 2 * np.pi, 33)), np.sin(np.linspace(0, 2 * np.pi, 33))])


def ellipses(means, covs, k=2.0):
    """(n,2), (n,2,2) -> (n,33,2) polylines of k-sigma ellipses."""
    if len(means) == 0:
        return np.zeros((0, 33, 2))
    L = np.linalg.cholesky(covs + 1e-12 * np.eye(2))
    return means[:, None, :] + k * np.einsum("nij,jm->nmi", L, CIRCLE)


def to_world(pose, z):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return pose[:2] + z @ np.array([[c, s], [-s, c]])


def car_triangle(pose, size=1.5):
    pts = np.array([[size, 0], [-size * 0.6, size * 0.5], [-size * 0.6, -size * 0.5]])
    return to_world(pose, pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--laps", type=float, default=2.0)
    ap.add_argument("--max-range", type=float, default=10.0)
    ap.add_argument("--window", type=float, default=20.0, help="half-width (m) of the follow view; 0 = whole track")
    ap.add_argument("--save", help="write an .mp4 or .gif instead of opening a window")
    ap.add_argument("--every", type=int, default=1, help="with --save, keep every n-th frame")
    args = ap.parse_args()

    cam = Camera()
    log = []
    print("running SLAM...")
    stats = slam_lap(cam, np.random.default_rng(args.seed), laps=args.laps, max_range=args.max_range,
                     log=log, plot=False)
    print(f"{len(log)} frames, {stats['mapped']}/{stats['cones']} cones mapped, map RMSE {stats['map_rmse']:.2f} m")
    _, cones, colours = make_track()
    true_path = np.array([f["true"] for f in log])
    est_path = np.array([f["est"] for f in log])
    odom_path = np.array([f["odom"] for f in log])

    fig, (axc, axw) = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw=dict(width_ratios=[1.15, 1]))
    fig.subplots_adjust(bottom=0.14, top=0.9, left=0.04, right=0.98, wspace=0.12)

    # camera panel
    axc.set_xlim(0, cam.width), axc.set_ylim(cam.height, 0), axc.set_aspect("equal")
    axc.set_facecolor("#e9eef2")
    axc.set_title("Camera view")
    sky = axc.add_patch(plt.Rectangle((0, 0), cam.width, 0, color="#cfe3f5"))
    horizon, = axc.plot([0, cam.width], [0, 0], "k--", lw=0.8)
    cam_true = axc.scatter([], [], s=220, facecolors="none", edgecolors="k", lw=0.8)
    cam_det = axc.scatter([], [], s=90, lw=2.5)
    from matplotlib.lines import Line2D
    axc.legend([Line2D([], [], ls="", marker="o", mfc="none", mec="k", ms=10)] +
               [Line2D([], [], ls="", marker="o", mfc="w", mec=c, mew=2.5, ms=8) for c in EDGE.values()],
               ["true cone", "matched", "new landmark", "ambiguous (dropped)", "beyond max range"],
               loc="lower right", fontsize=8)

    # world panel
    axw.set_aspect("equal")
    axw.set_title("Top-down map")
    for c in (0, 1):
        m = colours == c
        axw.scatter(*cones[m].T, s=45, facecolors="none", edgecolors=CONE[c], lw=1)
    axw.plot(*true_path[:, :2].T, color="k", lw=0.4, alpha=0.3)
    ell = LineCollection([], lw=0.7)
    axw.add_collection(ell)
    links = LineCollection([], colors="limegreen", lw=0.8)
    axw.add_collection(links)
    fov = LineCollection([], colors="k", lw=0.6, linestyles=":")
    axw.add_collection(fov)
    lm_sc = axw.scatter([], [], marker="x", s=25)
    det_sc = axw.scatter([], [], s=40, lw=1.5)
    est_ln, = axw.plot([], [], "g-", lw=1.2, label="EKF-SLAM")
    odo_ln, = axw.plot([], [], "r--", lw=1, label="odometry only")
    tru_ln, = axw.plot([], [], "k-", lw=1.2, label="true")
    car_true = plt.Polygon(np.zeros((3, 2)), closed=True, fc="k")
    car_est = plt.Polygon(np.zeros((3, 2)), closed=True, fc="g", alpha=0.7)
    axw.add_patch(car_true), axw.add_patch(car_est)
    pose_ell, = axw.plot([], [], "g-", lw=1)
    axw.legend(loc="upper right", fontsize=8)
    info = fig.suptitle("")
    if args.window <= 0:
        pad = 5
        axw.set_xlim(cones[:, 0].min() - pad, cones[:, 0].max() + pad)
        axw.set_ylim(cones[:, 1].min() - pad, cones[:, 1].max() + pad)

    half_fov = np.arctan2(cam.cx, cam.fx)

    def draw(k):
        k = int(k)
        f = log[k]
        # camera
        rng_c = cones - f["true"][:2]
        c, s = np.cos(f["true"][2]), np.sin(f["true"][2])
        car = rng_c @ np.array([[c, -s], [s, c]])
        uv_t, Z = cam.project(np.column_stack([car, np.zeros(len(car))]), f["pitch"])
        ok = (Z > 0.5) & (np.hypot(*car.T) < 30)
        cam_true.set_offsets(uv_t[ok] if ok.any() else np.zeros((0, 2)))
        hy = cam.cy - cam.fy * np.tan(f["pitch"])
        horizon.set_ydata([hy, hy])
        sky.set_height(hy)
        st = [o[0] for o in f["outcome"]]
        cam_det.set_offsets(f["uv"] if len(f["uv"]) else np.zeros((0, 2)))
        cam_det.set_facecolors([CONE[c] for c in f["col"]])
        cam_det.set_edgecolors([EDGE[x] for x in st])

        # world
        n = len(f["lm"])
        lm_sc.set_offsets(f["lm"] if n else np.zeros((0, 2)))
        conf = f["lm_hits"] >= 2
        lm_sc.set_color([(*plt.matplotlib.colors.to_rgb(CONE[c]), 1.0 if h else 0.3) for c, h in zip(f["lm_col"], conf)])
        ell.set_segments(list(ellipses(f["lm"], f["lm_cov"])))
        ell.set_color([(*plt.matplotlib.colors.to_rgb(CONE[c]), 0.6 if h else 0.2) for c, h in zip(f["lm_col"], conf)])

        good = np.all(np.isfinite(f["z"]), axis=1) if len(f["z"]) else np.zeros(0, bool)
        wz = to_world(f["est_before"], f["z"][good]) if good.any() else np.zeros((0, 2))
        det_sc.set_offsets(wz)
        det_sc.set_facecolors([CONE[c] for c in f["col"][good]])
        det_sc.set_edgecolors([EDGE[x] for x, g in zip(st, good) if g])
        segs = [[p, f["lm"][o[1]]] for p, o in zip(wz, [o for o, g in zip(f["outcome"], good) if g]) if o[0] == "match"]
        links.set_segments(segs)

        e = f["est"]
        fov.set_segments([[e[:2], e[:2] + args.max_range * np.array([np.cos(e[2] + a), np.sin(e[2] + a)])]
                          for a in (-half_fov, half_fov)])
        est_ln.set_data(*est_path[:k + 1, :2].T)
        odo_ln.set_data(*odom_path[:k + 1, :2].T)
        tru_ln.set_data(*true_path[:k + 1, :2].T)
        car_true.set_xy(car_triangle(f["true"]))
        car_est.set_xy(car_triangle(e))
        pose_ell.set_data(*ellipses(e[None, :2], f["P_pose"][None])[0].T)
        if args.window > 0:
            axw.set_xlim(e[0] - args.window, e[0] + args.window)
            axw.set_ylim(e[1] - args.window * 0.75, e[1] + args.window * 0.75)

        counts = {x: st.count(x) for x in EDGE}
        info.set_text(
            f"frame {k}/{len(log) - 1}   pitch error {np.rad2deg(f['pitch'] - cam.pitch):+.2f} deg   "
            f"pose error EKF {np.linalg.norm(e[:2] - f['true'][:2]):.2f} m / odometry "
            f"{np.linalg.norm(f['odom'][:2] - f['true'][:2]):.2f} m\nlandmarks {int(conf.sum())} (+{n - int(conf.sum())} unconfirmed)   "
            f"detections: {counts['match']} matched, {counts['new']} new, {counts['ambiguous']} ambiguous, {counts['skip']} too far")
        return []

    if args.save:
        frames = range(0, len(log), args.every)
        anim = FuncAnimation(fig, draw, frames=frames, blit=False)
        fps = max(1, round(20 / args.every))
        anim.save(args.save, fps=fps, dpi=100)
        print(f"wrote {args.save}")
        return

    sax = fig.add_axes([0.12, 0.04, 0.76, 0.03])
    slider = Slider(sax, "frame", 0, len(log) - 1, valinit=0, valstep=1)
    slider.on_changed(lambda v: (draw(v), fig.canvas.draw_idle()))
    state = dict(play=False)

    def tick():
        if state["play"]:
            slider.set_val((slider.val + 1) % len(log))

    timer = fig.canvas.new_timer(interval=50)
    timer.add_callback(tick)
    timer.start()

    def key(ev):
        if ev.key == " ":
            state["play"] = not state["play"]
        elif ev.key == "right":
            slider.set_val(min(slider.val + 1, len(log) - 1))
        elif ev.key == "left":
            slider.set_val(max(slider.val - 1, 0))

    fig.canvas.mpl_connect("key_press_event", key)
    draw(0)
    plt.show()


if __name__ == "__main__":
    main()
