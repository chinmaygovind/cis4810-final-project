"""REV 11 GoPro footage (car-mounted, YouTube playlist) + car log -> cone map.

The GoPro is bolted to the car looking forward, so unlike the glasses there is no head motion: camera heading = car heading,
and the camera's tilt / height are fixed for a whole video. YouTube strips timestamps, so each video is synced to its day's
log by its turn rate (far-scene flow) against the IMU yaw rate, minute by minute (uploads can be several GoPro chapters).
"""
import json, os, subprocess
from dataclasses import replace
import cv2, numpy as np, pandas as pd, requests, torch
from geometry import Camera
from real_samples import fit_horizon, SMALL
from cone_det import decode

DIR = 'data/rev11/GoPro'
VIDEOS = {  # file stem -> log day (from the video titles)
    '02_5_12_Endurance_Run': '2026-05-12', '03_5_2_Endurance_Testing_Owen': '2026-05-02', '04_4.9.26_0.75_endurance': '2026-04-09',
    '05_3.22.26_Driver_Selection_-_JC': '2026-03-22', '01_First_Person_POV_Accel_Run': None, '06_3.22.26_Driver_Selection_-_Leshinskie': '2026-03-22',
    '07_3.22.26_Driver_Selection_-_Theo': '2026-03-22', '08_3.22.26_Driver_Selection_-_Owen': '2026-03-22'}
FPS, W, H = 10, 640, 352           # frames go 1280x720 -> 640x360 -> top 8 rows dropped -> 640x352 (no squash)
# How much of the logged IMU pitch tilts the camera in place(). 0: the logged pitch reads braking as tilt, and following it made far
# sightings disagree more with the close-up ones (4/9 upright: bias +0.12 -> -0.04 m, typical error 0.35 -> 0.26 m at gain 0).
PITCH_GAIN = 0.0
# the 3/22 driver-selection uploads are a portrait phone video pillarboxed in 16:9 (content x 437-842 of 1280): the phone sits behind
# the driver looking forward, so the detector sees the band from just above the horizon to the cockpit rim, upscaled x1.58
PORTRAIT = (406, 223, 437, 300)    # crop w, h, x, y in 1280x720 source pixels
CROP = {s: 'scale=1280:720,crop=%d:%d:%d:%d,scale=640:352' % PORTRAIT for s in VIDEOS if '3.22.26' in s}


def video(stem): return f'{DIR}/{stem}.mp4'


def fetch_day(day, password=None):
    """10 Hz lat / lon / yaw (circular mean) / pitch for every logged session that day (cached); speed from the gps track."""
    out = f'data/rev11/log_{day}.csv'
    if not os.path.exists(out):
        U = 'https://dataserver.pennelectricracing.com'
        tok = requests.post(U + '/api/v1/auth/team-internal-programmatic/token', json={'password': password or os.environ['PER_PW']}).json()['token']
        def q(sql):
            for attempt in range(4):                                          # the link drops big responses now and then
                try: return requests.post(U + '/api/v1/timeline/query', headers={'Authorization': 'Bearer ' + tok}, json={'sql': sql, 'max_rows': 2000000}, timeout=600).json()
                except requests.RequestException:
                    if attempt == 3: raise
        ids = {234069: 'lat', 234070: 'lon', 234085: 'yaw', 234083: 'pitch'}
        a, b = [int(pd.Timestamp(f'{day} {h}', tz='UTC').timestamp() * 1e6) for h in ('00:00', '23:59:59')]
        v = 'CASE WHEN var_id = 234085 THEN degrees(atan2(avg(sin(radians(value))), avg(cos(radians(value))))) ELSE avg(value) END'
        r = q(f"SELECT time_bucket(100000, t_us) t_us, var_id, {v} v FROM timeline_samples WHERE t_us BETWEEN {a} AND {b}"
              f" AND var_id IN ({','.join(map(str, ids))}) GROUP BY 1, 2")
        if 'error' in r or r.get('truncated'): raise RuntimeError(r.get('error', 'truncated'))
        pd.DataFrame(r['rows'], columns=r['columns']).pivot(index='t_us', columns='var_id', values='v').rename(columns=ids).to_csv(out)
    d = pd.read_csv(out, index_col=0).dropna(subset=['lat', 'lon', 'yaw'])
    d = d[(d.lat != 0) & (d.lon != 0)]
    d = d[(abs(d.lat - d.lat.median()) < 0.01) & (abs(d.lon - d.lon.median()) < 0.01)]
    t = d.index.values / 1e6
    lat0, lon0 = np.radians(d.lat.median()), np.radians(d.lon.median())
    e, n = (np.radians(d.lon.values) - lon0) * 6371e3 * np.cos(lat0), (np.radians(d.lat.values) - lat0) * 6371e3
    # speed from the position track: wheel-speed channels are not in every log era
    sp = np.hypot(np.gradient(e, t), np.gradient(n, t)); sp[np.r_[np.diff(t) > 1, False] | np.r_[False, np.diff(t) > 1]] = 0
    return dict(t=t, e=e, n=n, yaw=np.unwrap(np.radians(d.yaw.values)),
                pitch=np.radians(d.pitch.ffill().fillna(0).values) if 'pitch' in d else np.zeros(len(t)),
                speed=np.convolve(sp, np.ones(5) / 5, 'same'))


def frames(stem, fps=FPS, gray=False):
    """Yield (t_video, frame) at fps: 640x352 rgb, or 640x352 gray."""
    fmt, ch = ('gray', 1) if gray else ('rgb24', 3)
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', video(stem), '-vf', f'fps={fps},' + CROP.get(stem, 'scale=640:360,crop=640:352:0:8'), '-pix_fmt', fmt,
                          '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    k, n = 0, W * H * ch
    while len(buf := p.stdout.read(n)) == n:
        yield k / fps, np.frombuffer(buf, np.uint8).reshape((H, W) if gray else (H, W, 3)); k += 1


def turn_rate(stem):
    """Far-scene sideways flow per frame (px / frame at 10 fps), median over tracked points just below the horizon band. Cached.
    For a car-fixed camera this is focal_px * car yaw rate / fps (distant points move by rotation only)."""
    out = f'data/rev11/{stem}_flow.npy'
    if os.path.exists(out): return np.load(out)
    mask = np.zeros((H, W), np.uint8); mask[int(.25 * H):int(.42 * H)] = 255     # far ground just below the horizon, above the car
    prev, res = None, []
    for _, g in frames(stem, gray=True):
        r = np.nan
        if prev is not None and (p0 := cv2.goodFeaturesToTrack(prev, 300, 0.01, 7, mask=mask)) is not None and len(p0) >= 10:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, winSize=(21, 21), maxLevel=3)
            ok = st[:, 0] == 1
            if ok.sum() >= 10: r = -np.median(p1[ok, 0, 0] - p0[ok, 0, 0])
        res.append(r); prev = g
    res = np.array(res); np.save(out, res); return res


def sync(stem, log, win=60, step=30):
    """Piecewise clock offset (log time = offset + video time): for each `win` s window of the video, the offset that best
    correlates its turn rate with the IMU yaw rate anywhere in the day's log (FFT cross-correlation at 10 Hz).
    Returns rows [video t centre, offset, correlation]."""
    flow = np.nan_to_num(turn_rate(stem))
    tg = np.arange(log['t'][0], log['t'][-1], 1 / FPS)                          # day log on a regular 10 Hz grid
    rate = np.interp(tg, log['t'], np.gradient(log['yaw'], log['t']))
    gap = np.interp(tg, log['t'][1:], np.diff(log['t'])) > 1                     # no data -> zero, never matches
    rate[gap] = 0
    out = []
    for s in range(0, len(flow) - win * FPS, step * FPS):
        x = flow[s:s + win * FPS]
        if x.std() < 1e-3: continue
        x = (x - x.mean()) / x.std()
        n = len(rate) + len(x)
        c = np.fft.irfft(np.fft.rfft(rate, n) * np.conj(np.fft.rfft(x, n)), n)[:len(rate) - len(x)]
        # normalise by the log window's energy so quiet stretches can't win
        e = np.sqrt(np.convolve(rate ** 2, np.ones(len(x)), 'valid')[:len(c)] + 1e-9) * np.sqrt(len(x))
        k = int(np.argmax(c / e))
        out.append((s / FPS + win / 2, tg[k] - s / FPS, (c / e)[k]))
    return np.array(out)


WHEELBASE, TRACK = 1.53, 1.17                         # metres, measured off the REV11 CAD
WHEELS_IN_SHOT = {'02_5_12_Endurance_Run', '04_4.9.26_0.75_endurance'}   # both front wheels in the bottom corners all video (03's mount moves)


def ackermann(delta):
    """Bicycle-model steer angle (+ = right) -> (left wheel, right wheel) angles with ideal Ackermann: the inside wheel turns more."""
    k = np.tan(delta) * TRACK / (2 * WHEELBASE)
    return np.arctan(np.tan(delta) / (1 + k)), np.arctan(np.tan(delta) / (1 - k))


def wheel_crops(stem):
    """10 fps 24x18 grey thumbnails of the two front wheels (bottom corners of the GoPro frame), cached: (frames, 2 * 432)."""
    out = f'data/rev11/{stem}_wheelcrops.npy'
    if os.path.exists(out): return np.load(out)
    res = [np.r_[cv2.resize(g[262:352, 120:235], (24, 18), interpolation=cv2.INTER_AREA).ravel(),
                 cv2.resize(g[262:352, 370:470], (24, 18), interpolation=cv2.INTER_AREA).ravel()] for _, g in frames(stem, gray=True)]
    res = np.array(res, np.uint8); np.save(out, res); return res


def steering(stem, log, offset, synced, t_out):
    """Front wheel angles (left, right; rad, + = right) at log times t_out. The car's steering sensor is dead in these logs, so:
    target = Ackermann angles of the bicycle model atan(wheelbase * yaw rate / speed); where the GoPro sees the wheels, a ridge
    regression from the two wheels' thumbnails to each wheel's own target reads the angle off the video (held-out r 0.94 on 5/12;
    a road-only patch of the same size scores 0.08, so it is the wheels it reads). Elsewhere the target itself is used."""
    from scipy.ndimage import median_filter
    def target(t):
        yr = np.interp(t, log['t'], np.gradient(log['yaw'], log['t'])); v = np.interp(t, log['t'], log['speed'])
        d = np.where(v > 1.5, np.arctan(WHEELBASE * yr / np.maximum(v, 0.1)), 0)
        return np.clip(median_filter(d, 5), -0.45, 0.45), v
    d_out = ackermann(target(t_out)[0])
    if stem not in WHEELS_IN_SHOT: return d_out
    X = wheel_crops(stem).astype(np.float32); tv = np.arange(len(X)) / FPS; ok = synced(tv); t = offset(tv)
    d, v = target(np.where(ok, t, log['t'][0])); good = ok & (v > 4) & (np.abs(d) < 0.45)
    out = []
    A = (X - X[good].mean(0)) / (X[good].std(0) + 1)                                # both wheels' pixels inform each angle (r 0.94 / 0.86 held out on 5/12 / 4/9)
    for side, tgt in enumerate(ackermann(d)):
        w = np.linalg.solve(A[good].T @ A[good] + 300 * np.eye(A.shape[1]), A[good].T @ tgt[good])
        p = median_filter(np.clip(A @ w, -0.5, 0.5), 3)
        seen = ok & (v > 1.5)                                                         # moving (the fit never saw a parked car)
        out.append(np.where(np.interp(t_out, t[seen], np.ones(seen.sum()), left=0, right=0) > 0, np.interp(t_out, t[seen], p[seen]), d_out[side]))
    return tuple(out)


CAR = (0.28 * W, 0.70 * W, 0.62 * H)                 # the car's own nose / roll hoop: x range and top row of the bottom-centre block
CARS = {s: (-1, 0.86 * W, 0.48 * H) for s in CROP}    # portrait phone: the cockpit fills the bottom-left


@torch.no_grad()
def detect(model, stem, thresh=0.5, fps=FPS):
    """Detections at `fps` (10 or the video's full 30), cached: rows [t_video, u_foot, v_foot, h_px, colour, score, P(knocked over),
    pose index into cone_det.POSES] (caches from before the pose head stop at score).
    Boxes on the car's body are dropped."""
    out = f'data/rev11/{stem}_det.npy' if fps == FPS else f'data/rev11/{stem}_det{fps}.npy'
    if os.path.exists(out): return np.load(out)
    dev, res, car = next(model.parameters()).device, [], CARS.get(stem, CAR)
    for t, im in frames(stem, fps=fps):
        d = decode(*model(torch.tensor(im, dtype=torch.float32, device=dev).permute(2, 0, 1)[None]), thresh=thresh)[0].cpu().numpy()
        for x0, y0, x1, y1, s, c, pk, po in d:
            u = (x0 + x1) / 2
            if car[0] < u < car[1] and y1 > car[2]: continue
            res.append((t, u, y1, y1 - y0, c, s, pk, po))
    res = np.array(res).reshape(-1, 8); np.save(out, res); return res


def calibrate(stem, log, offset, det):
    """Fixed-mount camera: focal length from turn rate (far-scene flow px/frame = f * imu yaw rate / fps), then one horizon row and
    camera height from every cone sighting in the video at once (car pitch from the imu shifts the horizon per frame)."""
    flow = turn_rate(stem); tv = np.arange(len(flow)) / FPS
    rate = np.interp(offset(tv), log['t'], np.gradient(log['yaw'], log['t'])) / FPS
    ok = np.isfinite(flow) & (np.abs(rate) > 0.005) & (np.abs(rate) < 0.15)
    f = np.median(flow[ok] / rate[ok])
    p = np.interp(offset(det[:, 0]), log['t'], log['pitch'])
    v = det[:, 2] + f * (p - np.median(p))                       # undo car pitch: as if every frame had the median pitch
    v_h, h, inl = fit_horizon(v, det[:, 3], SMALL)
    return Camera(fx=f, fy=f, cx=W / 2, cy=H / 2, width=W, height=H, h=h, pitch=np.arctan((H / 2 - v_h) / f)), np.median(p), inl.mean()


def to_world(det, cam, p0, log, offset, max_range=15):
    """Detections -> world [east, north, colour, t_log] with the car pose; the camera points where the car points."""
    t = offset(det[:, 0])
    pitch = cam.pitch + (np.interp(t, log['t'], log['pitch']) - p0)       # nose-down car = camera tilted down more
    xy = np.full((len(det), 2), np.nan)
    for tv in np.unique(det[:, 0]):                                       # one pitch per frame
        m = det[:, 0] == tv; xy[m] = cam.ground_point(det[m, 1:3], pitch[m][0])
    ok = np.isfinite(xy).all(1) & (xy[:, 0] > 0) & (np.hypot(*xy.T) < max_range) & (np.interp(t, log['t'], log['speed']) > 2)
    xy, t, c = xy[ok], t[ok], det[ok, 4]
    th, E, N = np.interp(t, log['t'], log['yaw']), np.interp(t, log['t'], log['e']), np.interp(t, log['t'], log['n'])
    return np.c_[E + xy[:, 0] * np.sin(th) - xy[:, 1] * np.cos(th), N + xy[:, 0] * np.cos(th) + xy[:, 1] * np.sin(th), c, t]


def chapters(spans):
    """Piecewise offset from [(video_t0, video_t1, offset), ...] -> (offset function, mask function for synced video times)."""
    def offset(tv):
        tv = np.asarray(tv, float); o = np.full(tv.shape, np.nan)
        for a, b, off in spans: o[(tv >= a) & (tv < b)] = off
        return o + tv
    return offset, lambda tv: np.isfinite(offset(tv))


def build(model, stem, log, spans, max_range=15):
    """Synced detections of one video -> (world sightings [east, north, colour, t_log], camera)."""
    offset, synced = chapters(spans)
    det = detect(model, stem); det = det[synced(det[:, 0])]
    cam, p0, _ = calibrate(stem, log, offset, det)
    return to_world(det, cam, p0, log, offset, max_range), cam


def place(det, log, offset, x, p0, max_range=15):
    """Detections -> world [east, north, colour, t_log, range, score, (P(knocked over), pose) if det has them] with a self-calibrated camera x = (focal px, k1 radial distortion,
    height m, pitch rad, camera metres ahead of the gps point). Car pitch from the imu tilts the camera per frame."""
    f, k1, h, pitch, dx = x
    t = offset(det[:, 0])
    xd, yd = (det[:, 1] - W / 2) / f, (det[:, 2] - H / 2) / f
    s = 1 + k1 * (xd * xd + yd * yd); X, Y = xd * s, yd * s                      # one-step radial undistortion
    pt = pitch + PITCH_GAIN * (np.interp(t, log['t'], log['pitch']) - p0)
    rx, ry, rz = np.cos(pt) - Y * np.sin(pt), -X, -np.sin(pt) - Y * np.cos(pt)   # ray in the car frame (x fwd, y left, z up)
    with np.errstate(divide='ignore', invalid='ignore'):
        lam = np.where(rz < 0, -h / rz, np.nan)
    fw, lf = rx * lam, ry * lam
    ok = np.isfinite(fw) & (fw > 0) & (np.hypot(fw, lf) < max_range) & (np.interp(t, log['t'], log['speed']) > 2)
    t, fw, lf, c, sc = t[ok], fw[ok], lf[ok], det[ok, 4], det[ok, 5]
    th, E, N = np.interp(t, log['t'], log['yaw']), np.interp(t, log['t'], log['e']), np.interp(t, log['t'], log['n'])
    E, N = E + dx * np.sin(th), N + dx * np.cos(th)
    return np.c_[E + fw * np.sin(th) - lf * np.cos(th), N + fw * np.cos(th) + lf * np.sin(th), c, t, np.hypot(fw, lf), sc, det[ok, 6:]]


def tracks(w, gate=1.5, idle=0.6):
    """Follow each cone through one pass, whatever colour the detector calls it frame to frame: a sighting joins the open track
    whose estimate is within `gate` m and that was updated in the last `idle` s, else starts a new track. Position = the
    1/range^2-weighted mean of its sightings (close-up views dominate); colour = a vote weighted by score / range^2.
    w rows [east, north, colour, t, range, score] ->
    track rows [east, north, colour, t_first, t_last, n, min_range, weight, vote_blue, vote_yellow, vote_orange]."""
    w = w[np.argsort(w[:, 3])]; out, open_ = [], []        # open track: [sx, sy, sw, t_first, t_last, n, min_r, v0, v1, v2]
    for row in w:
        e, n, c, t, r = row[:5]; sc = row[5] if len(row) > 5 else 1.0
        wt = 1 / max(r, 1.0) ** 2
        open_ = [k for k in open_ if t - k[4] <= idle or out.append(k)]
        best, bd = None, gate
        for k in open_:
            d = np.hypot(k[0] / k[2] - e, k[1] / k[2] - n)
            if d < bd: best, bd = k, d
        if best is None: best = [0., 0., 0., t, t, 0, r, 0., 0., 0.]; open_.append(best)
        best[0] += wt * e; best[1] += wt * n; best[2] += wt; best[4] = t; best[5] += 1; best[6] = min(best[6], r); best[7 + int(c)] += wt * sc
    out += open_
    return np.array([[k[0] / k[2], k[1] / k[2], int(np.argmax(k[7:10])), k[3], k[4], k[5], k[6], k[2], *k[7:10]] for k in out]).reshape(-1, 11)


def cones_from_tracks(tr, r=1.0, min_passes=2, min_frames=3, dedupe=1.0):
    """Merge per-pass tracks into cones by position only (a colour flip must not split one cone in two), weighted by each
    track's weight; the colour is the summed vote of all its passes. A cone is confirmed once seen on >= min_passes passes
    (tracks of >= min_frames sightings); finally any two cones closer than `dedupe` m become one (FSAE cones never are).
    -> rows [east, north, colour, passes, t_confirmed, t_first_seen, colour_share]."""
    tr = tr[tr[:, 5] >= min_frames]; left = np.ones(len(tr), bool); out = []
    for i in np.argsort(-tr[:, 7]):                           # strongest tracks seed the cones
        if not left[i]: continue
        for _ in range(2):                                    # gather, re-centre, gather again
            ce, cn = (tr[i, 0], tr[i, 1]) if _ == 0 else (e, n)
            m = left & (np.hypot(tr[:, 0] - ce, tr[:, 1] - cn) < r)
            wt = tr[m, 7]; e, n = (tr[m, 0] * wt).sum() / wt.sum(), (tr[m, 1] * wt).sum() / wt.sum()
        left &= ~m
        if m.sum() < min_passes: continue
        votes = tr[m, 8:11].sum(0)
        out.append([e, n, int(np.argmax(votes)), m.sum(), np.sort(tr[m, 4])[min_passes - 1], tr[m, 3].min(), votes.max() / votes.sum(), wt.sum(), *votes])
    out = np.array(out).reshape(-1, 11); keep = np.ones(len(out), bool)
    for i in np.argsort(-out[:, 7]):                          # dedupe: the stronger cone absorbs a weaker one within `dedupe` m
        if not keep[i]: continue
        near = keep & (np.hypot(out[:, 0] - out[i, 0], out[:, 1] - out[i, 1]) < dedupe); near[i] = False
        if near.any():
            out[i, 8:11] += out[near, 8:11].sum(0); out[i, 3] += out[near, 3].sum(); out[i, 4] = min(out[i, 4], out[near, 4].min()); out[i, 5] = min(out[i, 5], out[near, 5].min())
            out[i, 2] = int(np.argmax(out[i, 8:11])); out[i, 6] = out[i, 8:11].max() / out[i, 8:11].sum(); keep &= ~near
    return out[keep][:, :7]


def self_calibrate(det, log, offset, x0, p0, fit_mask, fixed=()):
    """Camera model that makes sightings of the same cone from different passes agree (no ground truth): minimise the
    median distance from each sighting to the nearest same-colour sighting > 8 s away. Fit only on `fit_mask` times.
    `fixed` indices of x keep their x0 value: pass agreement alone cannot pin the height (h = 1.0-1.85 m all agree within 1 cm
    on 5/12, with pitch and focal making up the difference), so measured values are held."""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    def spread(x, sel):
        w = place(det, log, offset, x, p0); w = w[sel(w[:, 3])]
        d, i = cKDTree(w[:, :2]).query(w[:, :2], k=40, distance_upper_bound=4); i = np.minimum(i, len(w) - 1)
        good = (d < 4) & (w[i, 2] == w[:, 2:3]) & (np.abs(w[i, 3] - w[:, 3:4]) > 8)
        return np.median(np.where(good, d, 4).min(1))
    free = [k for k in range(5) if k not in fixed]
    def full(z): x = np.array(x0, float); x[free] = z; return x
    steps = np.array([40, 0.15, 0.3, 0.05, 0.8])[free]; z0 = np.asarray(x0, float)[free]
    simplex = np.vstack([z0] + [z0 + np.eye(len(free))[k] * steps[k] for k in range(len(free))])
    z = minimize(lambda z: spread(full(z), fit_mask), z0, method='Nelder-Mead', options=dict(maxiter=400, xatol=1e-3, fatol=1e-4, initial_simplex=simplex)).x
    return full(z), spread


def plot_track(log, w, cones, t0, t1, title=''):
    """Top-down track map (driven path, every sighting, mapped cones) + the same in 3d on a true-scale ground plane."""
    import matplotlib.pyplot as plt
    m = (log['t'] > t0) & (log['t'] < t1) & (log['speed'] > 2)
    e, n = log['e'][m], log['n'][m]
    col = np.array(['tab:blue', 'gold', 'darkorange'])
    fig = plt.figure(figsize=(18, 9)); fig.suptitle(title)
    ax = fig.add_subplot(1, 2, 1)
    ax.plot(e, n, '-', c='0.6', lw=.3, label='car path (gps, every lap)')
    ax.scatter(w[:, 0], w[:, 1], s=1, c=col[w[:, 2].astype(int)], alpha=.15)
    ax.scatter(cones[:, 0], cones[:, 1], c=col[cones[:, 2].astype(int)], marker='^', s=30, edgecolors='k', lw=.4, zorder=3, label='mapped cones')
    ax.set_aspect('equal'); ax.set_xlabel('east (m)'); ax.set_ylabel('north (m)'); ax.legend(loc='upper right')
    ax3 = fig.add_subplot(1, 2, 2, projection='3d')
    ax3.plot(e, n, 0, '-', c='0.6', lw=.3)
    k = np.linspace(0, 2 * np.pi, 10); h, rb = 0.325 * 4, 0.114 * 4              # cones drawn 4x real size so they show
    for x, y, c, _ in cones:
        ax3.plot_trisurf(np.r_[x + rb * np.cos(k), x], np.r_[y + rb * np.sin(k), y], np.r_[np.zeros(10), h], color=col[int(c)], linewidth=0)
    span = max(np.ptp(e), np.ptp(n))
    ax3.set_xlim(e.mean() - span / 2, e.mean() + span / 2); ax3.set_ylim(n.mean() - span / 2, n.mean() + span / 2); ax3.set_zlim(0, span / 8)
    ax3.set_box_aspect((1, 1, 1 / 8)); ax3.view_init(45, -60); ax3.set_xlabel('east (m)'); ax3.set_ylabel('north (m)')
    return fig
