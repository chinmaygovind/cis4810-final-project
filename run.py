"""Experiments on the simulated track. Prints tables and writes plots to results/.

    python3 run.py            # both experiments
    python3 run.py --seed 3
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ekf_slam import EKFSLAM
from geometry import Camera
from sim import detect, drive, make_track, odometry, wrap

OUT = Path(__file__).parent / "results"
BINS = [0, 5, 10, 15, 20, 25]


def range_error(cam, rng, pitch_noise, n=20000):
    """Flat-ground projection of single cones: |error| binned by true range."""
    pts = np.column_stack([rng.uniform(2, 25, n), rng.uniform(-6, 6, n), np.zeros(n)])
    pitch = cam.pitch + pitch_noise * rng.standard_normal(n)
    uv = np.array([cam.project(p, t)[0][0] for p, t in zip(pts, pitch)]) + 1.5 * rng.standard_normal((n, 2))
    est = cam.ground_point(uv)
    ok = np.all(np.isfinite(est), axis=1)
    err = np.linalg.norm(est - pts[:, :2], axis=1)
    r = np.linalg.norm(pts[:, :2], axis=1)
    rows = []
    for lo, hi in zip(BINS, BINS[1:]):
        m = ok & (r >= lo) & (r < hi)
        if m.any():
            rows.append((lo, hi, np.median(err[m]), np.percentile(err[m], 90), 1 - m.sum() / ((r >= lo) & (r < hi)).sum()))
    return rows


def match_map(est, est_col, cones, colours, tol=1.0):
    """Pair each estimated landmark with the nearest true cone of its colour. Returns errors and false-landmark count."""
    errs, false = [], 0
    for p, c in zip(est, est_col):
        d = np.linalg.norm(cones[colours == c] - p, axis=1)
        if d.min() < tol:
            errs.append(d.min())
        else:
            false += 1
    return np.array(errs), false


def slam_lap(cam, rng, laps=2.0, dt=0.05, min_hits=2, max_range=15.0, log=None, plot=True):
    """Run EKF-SLAM on the simulated track. If `log` is a list, one dict per frame is appended (for viz.py)."""
    centre, cones, colours = make_track()
    poses, v, w = drive(centre, dt=dt, laps=laps)
    vo, wo = odometry(v, w, rng)

    ekf = EKFSLAM(poses[0])
    dr = poses[0].astype(float).copy()
    est_traj, dr_traj = [], []
    for k in range(len(poses)):
        if k:
            ekf.predict(vo[k], wo[k], dt)
            dr = dr + [vo[k] * dt * np.cos(dr[2]), vo[k] * dt * np.sin(dr[2]), wo[k] * dt]
            dr[2] = wrap(dr[2])
        uv, col, pitch = detect(poses[k], cones, colours, cam, rng)
        z = cam.ground_point(uv)
        pose_before = ekf.mu[:3].copy()  # the pose the detections were placed from
        outcome = ekf.update(z, col, max_range)
        est_traj.append(ekf.mu[:3].copy())
        dr_traj.append(dr.copy())
        if log is not None:
            n = len(ekf.colour)
            log.append(dict(
                true=poses[k].copy(), est=ekf.mu[:3].copy(), est_before=pose_before, P_pose=ekf.P[:2, :2].copy(),
                odom=dr.copy(), uv=uv, col=col, pitch=pitch, z=z, outcome=outcome,
                lm=ekf.landmarks.copy(), lm_col=np.array(ekf.colour), lm_hits=np.array(ekf.hits),
                lm_cov=ekf.P[3:, 3:].reshape(n, 2, n, 2)[np.arange(n), :, np.arange(n), :].copy(),
            ))
    est_traj, dr_traj = np.array(est_traj), np.array(dr_traj)

    keep = np.array(ekf.hits) >= min_hits
    lm, lcol = ekf.landmarks[keep], np.array(ekf.colour)[keep]
    errs, false = match_map(lm, lcol, cones, colours)
    pos_rmse = lambda tr: np.sqrt(np.mean(np.sum((tr[:, :2] - poses[:, :2]) ** 2, axis=1)))
    stats = dict(
        cones=len(cones), mapped=len(errs), false=false, dropped=int((~keep).sum()),
        map_rmse=np.sqrt(np.mean(errs ** 2)) if len(errs) else np.nan,
        pose_rmse_ekf=pos_rmse(est_traj), pose_rmse_odom=pos_rmse(dr_traj),
        final_err_ekf=np.linalg.norm(est_traj[-1, :2] - poses[-1, :2]),
        final_err_odom=np.linalg.norm(dr_traj[-1, :2] - poses[-1, :2]),
    )

    if not plot:
        return stats
    fig, ax = plt.subplots(figsize=(8, 6))
    for c, name in [(0, "tab:blue"), (1, "gold")]:
        m = colours == c
        ax.scatter(*cones[m].T, s=30, facecolors="none", edgecolors=name, label=f"true {'blue' if c == 0 else 'yellow'}")
        ax.scatter(*lm[lcol == c].T, s=8, c=name, marker="x")
    ax.plot(*poses[:, :2].T, "k-", lw=1, label="true path")
    ax.plot(*est_traj[:, :2].T, "g-", lw=1, label="EKF-SLAM")
    ax.plot(*dr_traj[:, :2].T, "r--", lw=1, label="odometry only")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"Simulated track, {laps:g} laps (x = mapped cones)")
    fig.savefig(OUT / "slam_map.png", dpi=150, bbox_inches="tight")
    return stats


def _one(job):
    r, seed = job
    return r, slam_lap(Camera(), np.random.default_rng(seed), max_range=r, plot=False)


def sweep(ranges, seeds):
    """Exp 2 for every (max range, seed) pair in parallel; print mean and std per range."""
    from multiprocessing import Pool
    with Pool() as pool:
        res = pool.map(_one, [(r, s) for r in ranges for s in range(seeds)])
    keys = ["mapped", "false", "map_rmse", "pose_rmse_ekf", "final_err_ekf", "pose_rmse_odom", "final_err_odom"]
    print(f"== Exp 2 sweep: {seeds} seeds per max range, mean +- std (84 true cones) ==")
    print("| Max range | " + " | ".join(keys) + " |")
    print("|---" * (len(keys) + 1) + "|")
    for r in ranges:
        rows = np.array([[st[k] for k in keys] for rr, st in res if rr == r])
        cells = [f"{m:.2f} +- {sd:.2f}" for m, sd in zip(rows.mean(0), rows.std(0))]
        print(f"| {r:g} m | " + " | ".join(cells) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-range", type=float, default=15.0, help="ignore detections farther than this (m)")
    ap.add_argument("--sweep", type=float, nargs="+", help="max ranges to compare (Exp 2 only), e.g. --sweep 6 8 10 12 15")
    ap.add_argument("--seeds", type=int, default=10, help="seeds per max range for --sweep")
    args = ap.parse_args()
    if args.sweep:
        return sweep(args.sweep, args.seeds)
    rng = np.random.default_rng(args.seed)
    OUT.mkdir(exist_ok=True)
    cam = Camera()

    print("== Exp 1: flat-ground 2D->3D range error (1.5 px noise) ==")
    for label, pn in [("pitch known", 0.0), ("pitch +-1 deg unmodelled", np.deg2rad(1.0))]:
        print(f"-- {label}")
        print("  range (m)   median err (m)   p90 err (m)   lost (above horizon)")
        for lo, hi, med, p90, lost in range_error(cam, rng, pn):
            print(f"  {lo:>2}-{hi:<2}        {med:6.3f}           {p90:6.3f}         {lost:5.1%}")

    print(f"\n== Exp 2: EKF-SLAM vs odometry only (2 laps, noisy detections, +-1 deg pitch, max range {args.max_range:g} m) ==")
    s = slam_lap(cam, rng, max_range=args.max_range)
    print(f"  cones mapped        {s['mapped']}/{s['cones']}  (false landmarks {s['false']}, "
          f"{s['dropped']} seen once and discarded)")
    print(f"  map RMSE            {s['map_rmse']:.3f} m")
    print(f"  pose RMSE           EKF {s['pose_rmse_ekf']:.3f} m   odometry {s['pose_rmse_odom']:.3f} m")
    print(f"  final pos. error    EKF {s['final_err_ekf']:.3f} m   odometry {s['final_err_odom']:.3f} m")
    print(f"\n  plot: {OUT / 'slam_map.png'}")


if __name__ == "__main__":
    main()
