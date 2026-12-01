"""Trajectory error with evo (APE = absolute position error, RPE = drift per 10 m driven), translation part, in metres.

Sim:    EKF-SLAM and odometry-only vs the simulator's true path (10 seeds, 10 m max range, as in the README sweep).
REV 11: no ground truth, so GPS is the reference. Odometry-only (log speed + IMU yaw, dead reckoned) shows the drift GPS removes;
        cone-corrected vs GPS is the size of the correction the mapped cones apply (live.LiveMapper.localize).

Run:  python eval_traj.py            (sim only, ~1 min)
      python eval_traj.py may12 apr9 (plus REV 11 runs; needs data/rev11 from the shared Drive folder)
"""
import os, sys
import numpy as np
from evo.core import metrics, sync
from evo.core.trajectory import PoseTrajectory3D
from geometry import Camera
from run import slam_lap


def traj(t, x, y, yaw):
    """Planar (x, y, yaw) poses -> evo trajectory."""
    q = np.c_[np.cos(yaw / 2), np.zeros((len(t), 2)), np.sin(yaw / 2)]                 # wxyz, rotation about z
    return PoseTrajectory3D(np.c_[x, y, np.zeros(len(t))], q, np.asarray(t, float))


def errors(ref, est):
    """-> (APE rmse, RPE rmse per 10 m) of est against ref, translation only."""
    ref, est = sync.associate_trajectories(ref, est, max_diff=0.05)
    ape = metrics.APE(metrics.PoseRelation.translation_part); ape.process_data((ref, est))
    rpe = metrics.RPE(metrics.PoseRelation.translation_part, delta=10, delta_unit=metrics.Unit.meters, all_pairs=False)
    rpe.process_data((ref, est))
    return ape.get_statistic(metrics.StatisticsType.rmse), rpe.get_statistic(metrics.StatisticsType.rmse)


def sim(seeds=10, max_range=10.0, dt=0.05):
    rows = []
    for s in range(seeds):
        log = []; slam_lap(Camera(), np.random.default_rng(s), max_range=max_range, dt=dt, plot=False, log=log)
        t = np.arange(len(log)) * dt
        P = {k: np.array([f[k] for f in log]) for k in ('true', 'est', 'odom')}
        ref = traj(t, *P['true'].T)
        rows.append([*errors(ref, traj(t, *P['est'].T)), *errors(ref, traj(t, *P['odom'].T))])
    m, sd = np.mean(rows, 0), np.std(rows, 0)
    print(f'== Sim, {seeds} seeds, 2 laps, max range {max_range:g} m (reference: true path) ==')
    print('| Trajectory | APE RMSE (m) | RPE RMSE per 10 m (m) |\n|---|---|---|')
    print(f'| EKF-SLAM | {m[0]:.2f} +- {sd[0]:.2f} | {m[1]:.2f} +- {sd[1]:.2f} |')
    print(f'| Odometry only | {m[2]:.2f} +- {sd[2]:.2f} | {m[3]:.2f} +- {sd[3]:.2f} |')


def rev11(run):
    import gopro_map as G
    from live import map_sightings
    sys.path.insert(0, 'viz'); from make_data import RUNS, LOC_GAIN, DET_FPS, corrected
    stem, day, spans, min_frames = RUNS[run]
    log = G.fetch_day(day); offset, synced = G.chapters(spans)
    det = G.detect(None, stem, fps=DET_FPS); det = det[synced(det[:, 0])]               # cached detections
    _, p0, _ = G.calibrate(stem, log, offset, det)
    w = G.place(det, log, offset, np.load(f'data/rev11/selfcal_{run}.npy'), p0)
    L, _ = map_sightings(w, mapper=True, min_frames=min_frames * DET_FPS // 10, loc_gain=LOC_GAIN)
    cor = corrected(log, L)
    m = np.zeros(len(log['t']), bool)
    for a, b, o in spans: m |= (log['t'] >= a + o) & (log['t'] < b + o)
    t, yaw = log['t'][m], log['yaw'][m]
    th = np.pi / 2 - yaw                                                                 # log yaw is cw from north; evo wants ccw from east
    gps = traj(t, log['e'][m], log['n'][m], th)
    # dead reckoning from speed + yaw, restarted at the GPS position at the start of each synced chapter
    dt = np.r_[0, np.diff(t)]; v = log['speed'][m]
    seg = np.cumsum(dt > 1); dt[dt > 1] = 0
    de, dn = v * dt * np.cos(th), v * dt * np.sin(th)
    oe, on = np.zeros(len(t)), np.zeros(len(t))
    for k in np.unique(seg):
        i = seg == k; oe[i] = log['e'][m][i][0] + np.cumsum(de[i]); on[i] = log['n'][m][i][0] + np.cumsum(dn[i])
    a1, r1 = errors(gps, traj(t, oe, on, th))
    a2, r2 = errors(gps, traj(t, cor['e'][m], cor['n'][m], th))
    print(f'| {run} | odometry only | {a1:.2f} | {r1:.2f} |')
    print(f'| {run} | cone-corrected | {a2:.2f} | {r2:.2f} |')


def orb(run):
    """ORB-SLAM3 monocular (orbslam/: prep.py + Docker) vs GPS. Monocular has no metric scale, so it gets a Sim(3) alignment
    (rotation, translation and scale fitted to GPS: flattering to ORB). ORB loses tracking and starts new maps, so only the
    keyframes of its biggest map are scored, and coverage = that map's time span / the synced run's length."""
    import gopro_map as G
    sys.path.insert(0, 'viz'); from make_data import RUNS
    d = f'data/rev11/orb/{run}'
    a = np.loadtxt(f'{d}/KeyFrameTrajectoryBiggestMap.txt')
    stamps = [float(l.split()[0]) for l in open(f'{d}/rgb.txt') if not l.startswith('#')]
    maps = open(f'{d}/orb.log').read().count('New Map created')
    t = a[:, 0] / 1e9 if a[0, 0] > 1e12 else a[:, 0]                                    # EuRoC stamps are ns
    est = PoseTrajectory3D(a[:, 1:4], a[:, [7, 4, 5, 6]], t)
    log = G.fetch_day(RUNS[run][1]); th = np.pi / 2 - log['yaw']
    ref = traj(log['t'], log['e'], log['n'], th)
    r, e = sync.associate_trajectories(ref, est, max_diff=0.05)
    scale = e.align(r, correct_scale=True)[2]
    p = e.positions_xyz
    ape, rpe = errors(ref, traj(e.timestamps, p[:, 0], p[:, 1], np.interp(e.timestamps, log['t'], th)))
    print(f'| {run} | ORB-SLAM3, biggest map, Sim(3)-aligned | {ape:.2f} | {rpe:.2f} |  covers {np.ptp(t) / 60:.1f} of '
          f'{np.ptp(stamps) / 60:.1f} min; {maps} maps in total; fitted scale {scale:.0f}')


if __name__ == '__main__':
    sim()
    if sys.argv[1:]:
        print('\n== REV 11 (reference: GPS, not ground truth) ==')
        print('| Run | Trajectory | APE RMSE vs GPS (m) | RPE RMSE per 10 m (m) |\n|---|---|---|---|')
        for r in sys.argv[1:]:
            rev11(r)
            if os.path.exists(f'data/rev11/orb/{r}/KeyFrameTrajectoryBiggestMap.txt'): orb(r)
