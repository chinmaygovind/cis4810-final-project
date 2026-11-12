"""Package GoPro runs for the 3D viewer: car path, camera model, per-frame detections, sightings, cones -> viz/data/<run>.json.

Run from the repo root:  python viz/make_data.py may12 may2 apr9
Coordinates: x = east, z = -north (three.js, y up), metres, centred on the run; times in seconds from the run start.
"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, '.'); sys.path.append('../driverless-perception/src')
import gopro_map as G, rev11_map as R
from eval_det import load_new

RUNS = {  # stem, log day, chapters [(video t0, t1, log offset)] from gopro_map.sync (every 60 s window in a chapter agrees)
    'may12': ('02_5_12_Endurance_Run', '2026-05-12', [(95, 1305, 1778599210.1), (1305, 2880, 1778599233.2)], 3),
    'may2': ('03_5_2_Endurance_Testing_Owen', '2026-05-02', [(45, 1035, 1777737107.0)], 2),        # 360p upload: fewer frames per pass
    'apr9': ('04_4.9.26_0.75_endurance', '2026-04-09', [(135, 1335, 1775742027.8), (1335, 1935, 1775744714.9)], 3),
}   # last field: sightings a pass needs to count (a cone is confirmed once it is seen on 2 passes)
PASSES = 2
DET_FPS = 30                                                    # the detector runs on every frame of the 30 fps video
r3 = lambda a, k=3: np.round(np.asarray(a, float), k).tolist()


def make(run, model):
    stem, day, spans, MIN_FRAMES = RUNS[run]
    log = G.fetch_day(day); offset, synced = G.chapters(spans)
    det = G.detect(model, stem, fps=DET_FPS); det = det[synced(det[:, 0])]   # every video frame
    cam, p0, _ = G.calibrate(stem, log, offset, det)
    cal = f'data/rev11/selfcal_{run}.npy'
    if os.path.exists(cal): x = np.load(cal)
    else:                                                      # fit on the first 60 % of the run, as for 5/12
        x0 = np.array([cam.fx, 0, cam.h, cam.pitch, 0]); tt = offset(det[:, 0]); cut = np.quantile(tt, 0.6)
        x, _ = G.self_calibrate(det, log, offset, x0, p0, lambda t: t < cut); np.save(cal, x)
    w = G.place(det, log, offset, x, p0)
    MIN_FRAMES *= DET_FPS // 10                                     # the per-pass minimum was set for 10 fps
    tr = G.tracks(w); tr = tr[tr[:, 5] >= MIN_FRAMES]                 # one estimate per cone per pass
    cones = G.cones_from_tracks(tr, min_passes=PASSES, min_frames=MIN_FRAMES)
    tr = tr[np.argsort(tr[:, 4])]                                       # by the time the pass ended (the viewer counts with a binary search)
    first, conf = cones[:, 5], cones[:, 4]
    # car path in the synced chapters, 10 Hz
    T0 = min(offset(np.array([a + 1e-3]))[0] for a, _, _ in spans)
    m = np.zeros(len(log['t']), bool)
    for a, b, o in spans: m |= (log['t'] >= a + o) & (log['t'] < b + o)
    e0, n0 = np.median(log['e'][m]), np.median(log['n'][m])
    X = lambda e: e - e0; Z = lambda n: -(n - n0)
    dv = det[np.abs(det[:, 0] * 10 - np.round(det[:, 0] * 10)) < 1e-3]          # the overlay draws one frame's boxes per 0.1 s
    os.makedirs('viz/media', exist_ok=True)
    link = f'viz/media/{stem}.mp4'
    if not os.path.islink(link): os.symlink(os.path.abspath(f'{G.DIR}/{stem}.mp4'), link)
    out = dict(
        name=run, day=day, passes=PASSES, video=f'media/{stem}.mp4', chapters=[[a, b, o - T0] for a, b, o in spans],   # log t (run s) = video t + offset
        camera=dict(f=x[0], k1=x[1], h=x[2], pitch=x[3], dx=x[4], W=G.W, H=G.H, crop_top=8),
        path=dict(t=r3(log['t'][m] - T0, 2), x=r3(X(log['e'][m]), 2), z=r3(Z(log['n'][m]), 2), yaw=r3(log['yaw'][m], 4),
                  pitch=r3(log['pitch'][m] - p0, 4), v=r3(log['speed'][m], 2)),
        dets=dict(t=r3(dv[:, 0], 1), u=r3(dv[:, 1], 1), v=r3(dv[:, 2], 1), h=r3(dv[:, 3], 1), c=dv[:, 4].astype(int).tolist()),   # 10 fps for the video overlay
        sightings=dict(x=r3(X(w[::3, 0]), 2), z=r3(Z(w[::3, 1]), 2), c=w[::3, 2].astype(int).tolist(), t=r3(w[::3, 3] - T0, 2)),   # every 3rd: only the shimmer and rays use them
        tracks=dict(x=r3(X(tr[:, 0]), 2), z=r3(Z(tr[:, 1]), 2), c=tr[:, 2].astype(int).tolist(), t=r3(tr[:, 4] - T0, 2)),
        cones=dict(x=r3(X(cones[:, 0]), 2), z=r3(Z(cones[:, 1]), 2), c=cones[:, 2].astype(int).tolist(), passes=cones[:, 3].astype(int).tolist(), share=r3(cones[:, 6], 2),
                   first=r3(np.array(first) - T0, 2), conf=r3(np.array(conf) - T0, 2)),
    )
    os.makedirs('viz/data', exist_ok=True)
    json.dump(out, open(f'viz/data/{run}.json', 'w'), separators=(',', ':'))
    print(run, f'{len(out["path"]["t"])} path pts, {len(w)} sightings, {len(tr)} pass-tracks, {len(cones)} cones, camera {np.round(x, 3)}',
          f'{os.path.getsize(f"viz/data/{run}.json") / 1e6:.1f} MB')


if __name__ == '__main__':
    model = load_new(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    for run in sys.argv[1:] or RUNS: make(run, model)
    json.dump(sorted(f[:-5] for f in os.listdir('viz/data') if f.endswith('.json') and f != 'runs.json'), open('viz/data/runs.json', 'w'))
