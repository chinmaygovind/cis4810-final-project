"""Package GoPro runs for the 3D viewer: car path, camera model, per-frame detections, sightings, cones -> viz/data/<run>.json.

Run from the repo root:  python viz/make_data.py may12 may2 apr9
Coordinates: x = east, z = -north (three.js, y up), metres, centred on the run; times in seconds from the run start.
"""
import json, os, subprocess, sys
import numpy as np, torch
sys.path.insert(0, '.'); sys.path.append('../driverless-perception/src')
import gopro_map as G, rev11_map as R
from eval_det import load_new
from live import map_sightings

RUNS = {  # stem, log day, chapters [(video t0, t1, log offset)] from gopro_map.sync (every 60 s window in a chapter agrees)
    'may12': ('02_5_12_Endurance_Run', '2026-05-12', [(95, 1305, 1778599210.1), (1305, 2880, 1778599233.2)], 3),
    'may2': ('03_5_2_Endurance_Testing_Owen', '2026-05-02', [(45, 1035, 1777737107.0)], 3),        # 360p upload, and the camera gets moved: the noisiest run
    'apr9': ('04_4.9.26_0.75_endurance', '2026-04-09', [(135, 1335, 1775742027.8), (1335, 1935, 1775744714.9)], 3),
    # 3/22 driver selection: portrait phone behind the driver (gopro_map.CROP), one chapter each, synced at corr 0.8-0.99
    'mar22_jc': ('05_3.22.26_Driver_Selection_-_JC', '2026-03-22', [(2, 355, 1774190729.7)], 3),
    'mar22_leshinskie': ('06_3.22.26_Driver_Selection_-_Leshinskie', '2026-03-22', [(2, 352, 1774191409.3)], 3),
    'mar22_theo': ('07_3.22.26_Driver_Selection_-_Theo', '2026-03-22', [(2, 470, 1774189468.0)], 3),
    'mar22_owen': ('08_3.22.26_Driver_Selection_-_Owen', '2026-03-22', [(2, 392, 1774188802.7)], 3),
}   # last field: sightings a pass needs to count (a cone is confirmed once it is seen on 2 passes)
CAM_H = 1.20                                                    # GoPro on top of the main roll hoop (REV 11 CAD: hoop top 1.20 m)
LOC_GAIN = 0.01                                                 # GPS correction from the cones (live.LiveMapper.localize): 5/12 pass agreement 0.48 -> 0.29 m
PASSES = 1                                                      # cones confirm on the first approach (live.LiveMapper)
DET_FPS = 30                                                    # the detector runs on every frame of the 30 fps video
r3 = lambda a, k=3: np.round(np.asarray(a, float), k).tolist()


def corrected(log, L):
    """The log with the mapper's running GPS correction added to east / north (unchanged where it never ran)."""
    if not L.corr_log: return log
    c = np.array(L.corr_log); return dict(log, e=log['e'] + np.interp(log['t'], c[:, 0], c[:, 1]), n=log['n'] + np.interp(log['t'], c[:, 0], c[:, 2]))


def tips(cones, w, log, near=1.0, max_r=8.0):
    """Knocked-over cones from the pose head: each confirmed cone's close sightings (within `near` m of it, seen from under `max_r` m,
    where the box is tall enough to read) vote, weighted 1/range^2. -> per cone None (upright, or no pose in the data) or the
    heading its tip points (rad, clockwise from north): tip left / right in the image = left / right of the camera, end on = along it."""
    out = [None] * len(cones)
    if w.shape[1] < 8: return out
    w = w[w[:, 4] < max_r]; wt = 1 / np.maximum(w[:, 4], 1) ** 2
    head = np.interp(w[:, 3], log['t'], log['yaw']) + np.select([w[:, 7] == 1, w[:, 7] == 2], [-np.pi / 2, np.pi / 2], 0)
    for i, (e, n) in enumerate(cones[:, :2]):
        k = np.hypot(w[:, 0] - e, w[:, 1] - n) < near
        if not k.any() or np.average(w[k, 6], weights=wt[k]) < .5: continue
        k &= w[:, 7] > 0
        if k.any(): out[i] = round(float(np.arctan2((wt[k] * np.sin(head[k])).sum(), (wt[k] * np.cos(head[k])).sum())), 2)
    return out


def overlay(det, hold=0):
    """Every detection for the video overlay, keyed by 30 fps frame index (whole pixels: the boxes are drawn ~400 px wide).
    hold: also show each frame's boxes on the `hold` frames either side (detections made at 10 fps)."""
    f = np.round(det[:, 0] * 30).astype(int); d = det
    if hold: f = np.concatenate([f + k for k in range(-hold, hold + 1)]); d = np.tile(det, (2 * hold + 1, 1))
    o = np.argsort(f, kind='stable'); f, d = f[o], d[o]; i = lambda a: np.round(a).astype(int).tolist()
    out = dict(f=f.tolist(), u=i(d[:, 1]), v=i(d[:, 2]), h=i(d[:, 3]), c=d[:, 4].astype(int).tolist())
    if d.shape[1] >= 8: out['k'] = (d[:, 6] > .5).astype(int).tolist()            # knocked over (pose head)
    return out


def steer(stem, log, offset, synced, t):
    """Front wheel angles along the path (rad, + = right): read off the video where the wheels are in shot, else bicycle + Ackermann."""
    sl, sr = G.steering(stem, log, offset, synced, t); return dict(sl=r3(sl, 3), sr=r3(sr, 3))


def view(stem):
    """Where the 640x352 detector image sits in the video frame (x, y, w, h as fractions) and the video's real content (x, w)."""
    if stem in G.CROP: w, h, x, y = G.PORTRAIT; return dict(frame=[x / 1280, y / 720, w / 1280, h / 720], content=[x / 1280, w / 1280])
    return dict(frame=[0, 8 / 360, 1, 352 / 360], content=[0, 1])


def make(run, model):
    stem, day, spans, MIN_FRAMES = RUNS[run]
    log = G.fetch_day(day); offset, synced = G.chapters(spans)
    det = G.detect(model, stem, fps=DET_FPS); det = det[synced(det[:, 0])]   # every video frame
    cam, p0, _ = G.calibrate(stem, log, offset, det)
    cal = f'data/rev11/selfcal_{run}.npy'
    if stem in G.CROP: x = np.array([cam.fx, 0, cam.h, cam.pitch, 0])   # short runs: self-calibration shrinks the map (h -> 0.2-0.5 m), keep the horizon fit
    elif os.path.exists(cal): x = np.load(cal)
    else:                                                      # fit on the first 60 % of the run, as for 5/12
        x0 = np.array([cam.fx, 0, CAM_H, cam.pitch, 0]); tt = offset(det[:, 0]); cut = np.quantile(tt, 0.6)
        x, _ = G.self_calibrate(det, log, offset, x0, p0, lambda t: t < cut, fixed=(0, 2, 3)); np.save(cal, x)   # focal from turning, height measured, pitch from the horizon
    w = G.place(det, log, offset, x, p0)
    MIN_FRAMES *= DET_FPS // 10                                     # the per-pass minimum was set for 10 fps
    # the live mapper: localizes against the cones it has mapped (GPS correction), confirms cones on the first approach
    L, w = map_sightings(w, mapper=True, min_frames=MIN_FRAMES, loc_gain=LOC_GAIN); cones = L.confirmed(); hist = L.history()
    log = corrected(log, L)                                             # the car where the cones say it is
    tr = G.tracks(w); tr = tr[tr[:, 5] >= MIN_FRAMES]                 # one estimate per cone per pass (the dots)
    tr = tr[np.argsort(tr[:, 4])]                                       # by the time the pass ended (the viewer counts with a binary search)
    first = conf = cones[:, 4]
    # car path in the synced chapters, 10 Hz
    T0 = min(offset(np.array([a + 1e-3]))[0] for a, _, _ in spans)
    m = np.zeros(len(log['t']), bool)
    for a, b, o in spans: m |= (log['t'] >= a + o) & (log['t'] < b + o)
    e0, n0 = np.median(log['e'][m]), np.median(log['n'][m])
    X = lambda e: e - e0; Z = lambda n: -(n - n0)
    os.makedirs('viz/media', exist_ok=True)
    link = f'viz/media/{stem}.mp4'
    if not os.path.islink(link): os.symlink(os.path.abspath(f'{G.DIR}/{stem}.mp4'), link)
    out = dict(
        name=run, day=day, passes=PASSES, video=f'media/{stem}.mp4', chapters=[[a, b, o - T0] for a, b, o in spans],   # log t (run s) = video t + offset
        camera=dict(f=x[0], k1=x[1], h=x[2], pitch=x[3], dx=x[4], W=G.W, H=G.H, **view(stem)),
        path=dict(t=r3(log['t'][m] - T0, 2), x=r3(X(log['e'][m]), 2), z=r3(Z(log['n'][m]), 2), yaw=r3(log['yaw'][m], 4),
                  pitch=r3(log['pitch'][m] - p0, 4), v=r3(log['speed'][m], 2), **steer(stem, log, offset, synced, log['t'][m])),
        dets=overlay(det),
        sightings=dict(x=r3(X(w[::3, 0]), 2), z=r3(Z(w[::3, 1]), 2), c=w[::3, 2].astype(int).tolist(), t=r3(w[::3, 3] - T0, 2)),   # every 3rd: only the shimmer and rays use them
        tracks=dict(x=r3(X(tr[:, 0]), 2), z=r3(Z(tr[:, 1]), 2), c=tr[:, 2].astype(int).tolist(), t=r3(tr[:, 4] - T0, 2)),
        cones=dict(x=r3(X(cones[:, 0]), 2), z=r3(Z(cones[:, 1]), 2), c=cones[:, 2].astype(int).tolist(), passes=cones[:, 3].astype(int).tolist(), share=r3(cones[:, 5], 2),
                   first=r3(np.array(first) - T0, 2), conf=r3(np.array(conf) - T0, 2), tip=tips(cones, w, log),
                   ht=[r3(h[:, 0] - T0, 2) for h in hist], hx=[r3(X(h[:, 1]), 2) for h in hist], hz=[r3(Z(h[:, 2]), 2) for h in hist]),   # estimate over time
    )
    os.makedirs('viz/data', exist_ok=True)
    json.dump(out, open(f'viz/data/{run}.json', 'w'), separators=(',', ':'))
    ahead = np.hypot(np.interp(cones[:, 4], log['t'], log['e']) - cones[:, 0], np.interp(cones[:, 4], log['t'], log['n']) - cones[:, 1])
    print(run, f'confirmed a median {np.median(ahead):.1f} m from the car (p10 {np.percentile(ahead, 10):.1f} m),', f'{len(out["path"]["t"])} path pts, {len(w)} sightings, {len(tr)} pass-tracks, {len(cones)} cones, camera {np.round(x, 3)}',
          f'{os.path.getsize(f"viz/data/{run}.json") / 1e6:.1f} MB')


SKIDPAD = {  # Ray-Ban Meta clips worn by the driver: log, steering log, clips (see rev11_meta.ipynb for how each is synced)
    'jun9_skidpad': ('data/rev11/log_jun9_session1614.csv', R.STEER, R.CLIPS),
    'jun11_skidpad': ('data/rev11/log_jun11.csv', 'data/rev11/steer_jun11.csv', ['IMG_0530', 'IMG_0534']),
}


def make_skidpad(run, model, max_range=6):
    """The glasses runs in the same format. The camera moves with the driver's head, so the onboard view is only approximate;
    sightings come from rev11_map (per-frame horizon fit + head yaw from the cockpit and the map), then the same
    live mapper as the GoPro runs, so cones confirm (and pop in) the same way."""
    logf, steer_f, clips = SKIDPAD[run]
    log = R.load_log(logf)
    coarse = R.sync(log)[0] if run == 'jun9_skidpad' else R.joint_offset(clips, log, steer_f)[0]
    # one video: the clips back to back (portrait, 480 wide, 30 fps); chapter k = clip k
    concat = f'{R.VIDEOS}/{run}.mp4'; durs = [float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', R.video(c)])) for c in clips]
    if not os.path.exists(concat) or os.path.getsize(concat) == 0:
        fc = ';'.join(f'[{i}:v]fps=30,scale=480:640,setsar=1[v{i}]' for i in range(len(clips))) + ';' + ''.join(f'[v{i}]' for i in range(len(clips))) + f'concat=n={len(clips)}:v=1:a=0[v]'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', *sum((['-i', R.video(c)] for c in clips), []), '-filter_complex', fc, '-map', '[v]', '-c:v', 'libx264', '-crf', '26', '-g', '30', '-movflags', '+faststart', concat], check=True)
    W_all, dets, spans, frames, C0 = [], [], [], [], 0.0
    for clip, dur in zip(clips, durs):
        det_f = f'data/rev11/{clip}_det.npy'
        if os.path.exists(det_f): det = np.load(det_f)
        else: det, _ = R.detect_clip(model, clip); np.save(det_f, det)
        (Wc, r0, r1), cam = R.crop(clip); Hc = max(map(int, subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', R.video(clip)]).decode().split(',')))
        frames.append([0, r0 / Hc, 1, (r1 - r0) / Hc])                                # clips are 3:4 to within 1 %, all shown at 480x640
        off, _ = R.steer_offset(clip, coarse, steer=steer_f); t0 = R.created(R.video(clip)) + off
        g = R.ground(det, cam, max_range)
        cy = R.cockpit_yaw(clip); dyaw = R.refine_head_yaw(g, t0, log, np.interp(g[:, 0], np.arange(len(cy)) / 30, cy))
        w = R.to_world(g, t0, log, dyaw); t = t0 + g[:, 0]
        moving = np.interp(t, log['t'], log['speed']) / 2.37 > 2                    # wheel speed reads 2.37 x m/s
        W_all.append(np.c_[w, t, np.hypot(g[:, 1], g[:, 2]), np.ones(len(g))][moving])
        dets.append(np.c_[det[:, 0] + C0, det[:, 1:]]); spans.append((C0, C0 + dur, t0 - C0)); C0 += dur
    w = np.vstack(W_all); det = np.vstack(dets)
    tr = G.tracks(w); tr = tr[tr[:, 5] >= 3]; tr = tr[np.argsort(tr[:, 4])]
    cones = map_sightings(w, min_frames=3)                              # 10 fps: 3 frames = the same 0.3 s as the GoPro runs
    T0 = min(o + a for a, _, o in spans) - 5; T1 = max(o + b for _, b, o in spans) + 5
    m = (log['t'] >= T0) & (log['t'] <= T1)
    e0, n0 = np.median(log['e'][m]), np.median(log['n'][m]); X = lambda e: e - e0; Z = lambda n: -(n - n0)
    os.makedirs('viz/media', exist_ok=True); link = f'viz/media/{run}.mp4'
    if not os.path.islink(link): os.symlink(os.path.abspath(concat), link)
    out = dict(
        name=run, day=run, kind='glasses', passes=PASSES, video=f'media/{run}.mp4', chapters=[[a, b, o - T0] for a, b, o in spans],
        # head-worn: eye ~1 m up, ~0.9 m ahead of the rear axle (about 0.1 m behind the gps point); pitch is a typical head tilt
        camera=dict(f=cam.fx, k1=0, h=1.0, pitch=0.25, dx=-0.1, mount_z=0.9, W=640, H=352, frame=np.mean(frames, 0).tolist(), content=[0, 1], aspect=3 / 4),
        path=dict(t=r3(log['t'][m] - T0, 2), x=r3(X(log['e'][m]), 2), z=r3(Z(log['n'][m]), 2), yaw=r3(log['yaw'][m], 4),
                  pitch=[0] * int(m.sum()), v=r3(log['speed'][m] / 2.37, 2), **steer(None, dict(log, speed=log['speed'] / 2.37), None, None, log['t'][m])),
        dets=overlay(det, hold=1),                                     # glasses detections are 10 fps
        sightings=dict(x=r3(X(w[:, 0]), 2), z=r3(Z(w[:, 1]), 2), c=w[:, 2].astype(int).tolist(), t=r3(w[:, 3] - T0, 2)),
        tracks=dict(x=r3(X(tr[:, 0]), 2), z=r3(Z(tr[:, 1]), 2), c=tr[:, 2].astype(int).tolist(), t=r3(tr[:, 4] - T0, 2)),
        cones=dict(x=r3(X(cones[:, 0]), 2), z=r3(Z(cones[:, 1]), 2), c=cones[:, 2].astype(int).tolist(), passes=cones[:, 3].astype(int).tolist(), share=r3(cones[:, 5], 2),
                   first=r3(cones[:, 4] - T0, 2), conf=r3(cones[:, 4] - T0, 2)),
    )
    json.dump(out, open(f'viz/data/{run}.json', 'w'), separators=(',', ':'))
    print(run, f'{len(w)} sightings, {len(tr)} pass-tracks, {len(cones)} cones', f'{os.path.getsize(f"viz/data/{run}.json") / 1e6:.1f} MB')


if __name__ == '__main__':
    model = load_new(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    for run in sys.argv[1:] or [*RUNS, *SKIDPAD]: (make_skidpad if run in SKIDPAD else make)(run, model)
    json.dump(sorted(f[:-5] for f in os.listdir('viz/data') if f.endswith('.json') and f != 'runs.json'), open('viz/data/runs.json', 'w'))
