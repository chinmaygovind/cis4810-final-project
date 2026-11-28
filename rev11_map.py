"""REV 11 Ray-Ban Meta skidpad clips (June 9, session 1614) + car log -> cone map.

Steps: sync each clip to the log (audio loudness vs wheel speed), detect cones with ConeDet,
put them on the ground (per-frame horizon fit), place them in the world with the GPS/IMU pose,
then correct each frame's unknown head yaw by aligning it to the map of all other frames.
"""
import os, subprocess
from dataclasses import replace
import cv2, numpy as np, pandas as pd, requests, torch
from scipy.ndimage import median_filter
from PIL import Image
from geometry import Camera
from real_samples import fit_horizon, SMALL
from cone_det import decode

CLIPS = ['IMG_0514', 'IMG_0515', 'IMG_0516', 'IMG_0518']   # IMG_0517 is a re-export of IMG_0516
LOG = 'data/rev11/log_jun9_session1614.csv'
STEER = 'data/rev11/steer_jun9_session1614.csv'      # ludwig.steeringWheel.angle, 50 Hz
BAND = (0.236, 0.651)        # rows of the tall frame kept: below the cap brim, above the cockpit (aspect 640:352)
F_PER_W = 0.695              # focal length / frame width: 100 deg diagonal fov on a 3:4 frame (Ray-Ban Meta spec)
FPS = 10
VIDEOS = 'data/rev11/MetaGlasses'                 # the Ray-Ban Meta clips (caches stay in data/rev11)


def video(clip): return f'{VIDEOS}/{clip}.MOV'


def created(f):
    """com.apple.quicktime.creationdate of a clip, unix seconds (glasses clock)."""
    s = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format_tags=com.apple.quicktime.creationdate', '-of', 'csv=p=0', f], capture_output=True, text=True).stdout
    return pd.Timestamp(s.strip()).timestamp()


def loudness(f, hz):
    a = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', f, '-ac', '1', '-ar', '8000', '-f', 's16le', '-'], capture_output=True).stdout, np.int16).astype(float)
    n = 8000 // hz
    return np.log(np.sqrt((a[:len(a) // n * n].reshape(-1, n) ** 2).mean(1)) + 1)


def fetch_log(password=None):
    """10 Hz lat / lon / yaw / rear wheel speeds for 21:15-21:45 UTC June 9 from the data server timeline (cached)."""
    if not os.path.exists(LOG):
        U = 'https://dataserver.pennelectricracing.com'
        tok = requests.post(U + '/api/v1/auth/team-internal-programmatic/token', json={'password': password or os.environ['PER_PW']}).json()['token']
        ids = {234069: 'lat', 234070: 'lon', 234085: 'yaw', 613: 'wl', 614: 'wr'}
        a, b = [int(pd.Timestamp(t).timestamp() * 1e6) for t in ('2026-06-09 21:15Z', '2026-06-09 21:45Z')]
        # yaw is averaged as a unit vector: a plain mean of +179 and -179 deg would give 0
        v = 'CASE WHEN var_id = 234085 THEN degrees(atan2(avg(sin(radians(value))), avg(cos(radians(value))))) ELSE avg(value) END'
        sql = (f"SELECT time_bucket(100000, t_us) t_us, var_id, {v} v FROM timeline_samples WHERE session_id=1614"
               f" AND t_us BETWEEN {a} AND {b} AND var_id IN ({','.join(map(str, ids))}) GROUP BY 1, 2")
        r = requests.post(U + '/api/v1/timeline/query', headers={'Authorization': 'Bearer ' + tok}, json={'sql': sql, 'max_rows': 200000}).json()
        pd.DataFrame(r['rows'], columns=r['columns']).pivot(index='t_us', columns='var_id', values='v').rename(columns=ids).ffill().to_csv(LOG)
    return load_log(LOG)


def load_log(path):
    """Cached 10 Hz log csv -> dict of arrays: unix time, east / north metres, unwrapped heading (cw from north), wheel speed."""
    d = pd.read_csv(path, index_col=0)
    d = d[(d.lat != 0) & (d.lon != 0)]                         # gps reads 0,0 with no fix (e.g. at session start)
    d = d[(abs(d.lat - d.lat.median()) < 0.01) & (abs(d.lon - d.lon.median()) < 0.01)]   # and 100 ms buckets can half-average a 0 in
    t = d.index.values / 1e6
    e = (np.radians(d.lon.values) - np.radians(-75.16)) * 6371e3 * np.cos(np.radians(39.9))
    n = (np.radians(d.lat.values) - np.radians(39.9)) * 6371e3
    return dict(t=t, e=e, n=n, yaw=np.unwrap(np.radians(d.yaw.values)), speed=(d.wl.values + d.wr.values) / 2)


def wheel_angles(clip):
    """Steering-wheel logo angle (mod 120 deg) per frame at 30 fps, where the white outline triangle is visible. Cached."""
    out = f'data/rev11/{clip}_wheel.npy'
    if os.path.exists(out): return np.load(out)
    f = video(clip)
    w, h = map(int, subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', f], capture_output=True, text=True).stdout.split(','))
    W = 640; H = int(round(max(w, h) / min(w, h) * W / 2) * 2)
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', f, '-vf', f'scale={W}:{H}', '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    res, k = [], 0
    while len(buf := p.stdout.read(W * H * 3)) == W * H * 3:
        hsv = cv2.cvtColor(np.frombuffer(buf, np.uint8).reshape(H, W, 3), cv2.COLOR_BGR2HSV)
        white = ((hsv[..., 1] < 70) & (hsv[..., 2] > 160)).astype(np.uint8) * 255; white[:int(.55 * H)] = 0
        cs, hier = cv2.findContours(white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE); best = None
        for c, hh in zip(cs, hier[0] if hier is not None else []):
            if hh[2] < 0 or hh[3] >= 0 or not 300 < (a := cv2.contourArea(c)) < 8000: continue   # outline triangle: has a hole
            ap = cv2.approxPolyDP(c, 0.1 * cv2.arcLength(c, True), True).reshape(-1, 2).astype(float)
            if len(ap) != 3: continue
            sides = np.linalg.norm(ap - np.roll(ap, 1, 0), axis=1)
            if sides.max() / sides.min() > 1.4: continue                                        # near-equilateral
            d = ap - ap.mean(0)
            if best is None or a > best[1]: best = (np.angle(np.exp(3j * np.arctan2(d[:, 1], d[:, 0])).mean()) / 3, a)
        if best: res.append((k / 30, best[0]))
        k += 1
    res = np.array(res); np.save(out, res); return res


def steer_offset(clip, around, span=1.5, steer=STEER):
    """Frame-accurate clock offset for one clip: logo angle x3 vs logged steering x3 (x3 cancels the triangle's 120 deg symmetry).
    The creationdate is whole seconds, so each clip needs its own offset."""
    wa = wheel_angles(clip); st = pd.read_csv(steer)
    c0 = created(video(clip))
    offs = np.arange(around - span, around + span, 1 / 30)
    coh = [abs(np.exp(3j * (wa[:, 1] - np.interp(c0 + o + wa[:, 0], st.t_us.values / 1e6, np.radians(st.v.values)))).mean()) for o in offs]
    return offs[int(np.argmax(coh))], max(coh)


def sync(log):
    """One clock offset shared by all clips: coarse at 2 Hz over +-300 s, then refined at 10 Hz to 0.1 s."""
    clips = {c: (created(video(c)), loudness(video(c), 2), loudness(video(c), 10)) for c in CLIPS}
    def mean_corr(offs, k, hz):
        return np.nanmean([[np.corrcoef(np.interp(c0 + o + np.arange(len(L[k])) / hz, log['t'], log['speed']), L[k])[0, 1] for o in offs]
                           for c0, *L in clips.values()], 0)
    coarse = np.arange(-300, 300.)
    o = coarse[np.nanargmax(mean_corr(coarse, 0, 2))]
    fine = np.arange(o - 2, o + 2, 0.1)
    c = mean_corr(fine, 1, 10)
    return fine[np.nanargmax(c)], np.nanmax(c), {k: v[0] for k, v in clips.items()}


def crop(clip):
    """The ground band of a tall frame as (W, r0, r1) plus the pinhole camera of the 640x352 crop."""
    f = video(clip)
    w, h = map(int, subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', f], capture_output=True, text=True).stdout.split(','))
    W, H = min(w, h), max(w, h)                 # ffmpeg applies the rotation tag, so decoded frames are portrait
    r0 = int(BAND[0] * H); s = 640 / W
    return (W, r0, r0 + int(W * 352 / 640)), Camera(fx=F_PER_W * W * s, fy=F_PER_W * W * s, cx=320, cy=(H / 2 - r0) * s, width=640, height=352)


def frames(clip):
    """Yield (t_video, crop (352, 640, 3) uint8, cam) at FPS; the crop keeps the frame's aspect, so pixels stay square."""
    f = video(clip)
    (W, r0, r1), cam = crop(clip)
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', f, '-vf', f'fps={FPS},crop={W}:{r1 - r0}:0:{r0},scale=640:352', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    k = 0
    while len(buf := p.stdout.read(640 * 352 * 3)) == 640 * 352 * 3:
        yield k / FPS, np.frombuffer(buf, np.uint8).reshape(352, 640, 3), cam
        k += 1


@torch.no_grad()
def detect_clip(model, clip, thresh=0.4):
    """Per-frame detections, cached: rows [t_video, u_foot, v_foot, h_px, colour, score] + the clip's camera."""
    out, cam = [], None
    dev = next(model.parameters()).device
    for t, im, cam in frames(clip):
        d = decode(*model(torch.tensor(im, dtype=torch.float32, device=dev).permute(2, 0, 1)[None]), thresh=thresh)[0].cpu().numpy()
        out += [(t, (x0 + x1) / 2, y1, y1 - y0, c, s) for x0, y0, x1, y1, s, c in d[:, :6]]
    return np.array(out).reshape(-1, 6), cam


CONE_H = 0.325                                     # FSAE small cone height, m


def ground(det, cam, max_range=15, by_size=True):
    """Per frame: fit horizon (pitch + height) from its cones when it has >= 3, else borrow the nearest fitted frame within 1 s,
    else (by_size) range each cone from its own size alone: distance = focal * 0.325 m / box height (loose: ~15 % median off
    the horizon-fit range), bearing from its column. Returns rows [t_video, fwd, left, colour] in the camera's ground frame."""
    ts = np.unique(det[:, 0]); fit = {}
    for t in ts:
        d = det[det[:, 0] == t]
        if len(d) >= 3:
            v_h, h, _ = fit_horizon(d[:, 2], d[:, 3], SMALL)
            if 0.5 < h < 1.6: fit[t] = (v_h, h)            # driver's eye height in an FSAE car is ~1 m
    ft = np.array(sorted(fit)); out = []
    for t in ts:
        near = ft[np.abs(ft - t).argmin()] if len(ft) else None
        if near is None or abs(near - t) > 1:
            if not by_size: continue
            d = det[det[:, 0] == t]; r = cam.fy * CONE_H / d[:, 3]; a = np.arctan((d[:, 1] - cam.cx) / cam.fx)
            ok = r < max_range
            out += [(t, ri * np.cos(ai), -ri * np.sin(ai), col) for ri, ai, col in zip(r[ok], a[ok], d[ok, 4])]
            continue
        v_h, h = fit[near]
        c = replace(cam, h=h, pitch=np.arctan((cam.cy - v_h) / cam.fy))
        d = det[det[:, 0] == t]
        xy = c.ground_point(d[:, 1:3])
        ok = np.isfinite(xy).all(1) & (xy[:, 0] > 0) & (np.hypot(*xy.T) < max_range)
        out += [(t, f, l, col) for (f, l), col in zip(xy[ok], d[ok, 4])]
    return np.array(out).reshape(-1, 4)


def to_world(g, t0, log, dyaw=None):
    """Ground-frame cones -> world (east, north) with the car pose at log time t0 + t_video, plus a per-frame head yaw."""
    t = t0 + g[:, 0]
    th = np.interp(t, log['t'], log['yaw']) + (0 if dyaw is None else dyaw)
    E, N = np.interp(t, log['t'], log['e']), np.interp(t, log['t'], log['n'])
    # heading is clockwise from north: forward = (sin, cos), left = (-cos, sin)
    return np.c_[E + g[:, 1] * np.sin(th) - g[:, 2] * np.cos(th), N + g[:, 1] * np.cos(th) + g[:, 2] * np.sin(th), g[:, 3]]


def cluster(w, r=1.0, min_hits=10):
    """Greedy colour-aware clustering of world detections -> cones [east, north, colour, hits]; a cone needs min_hits sightings.
    More sightings = better placed (with 6 m range, 10 -> ~50 cones per skidpad, median ~0.5 m off the rules' rings). ponytail: O(n^2), fine for ~10k points."""
    left, cones = np.ones(len(w), bool), []
    while left.any():
        i = np.flatnonzero(left)[0]
        m = left & (w[:, 2] == w[i, 2]) & (np.hypot(*(w[:, :2] - w[i, :2]).T) < r)
        c = np.median(w[m, :2], 0)
        m = left & (w[:, 2] == w[i, 2]) & (np.hypot(*(w[:, :2] - c).T) < r)  # re-gather around the median
        cones.append((*np.median(w[m, :2], 0), w[i, 2], m.sum())); left &= ~m
    cones = np.array(cones).reshape(-1, 4)
    return cones[cones[:, 3] >= min_hits]


def cockpit_yaw(clip, cache_dir='data/rev11'):
    """Head yaw relative to the car at 30 fps, from the cockpit: it is bolted to the car, so its sideways flow in the image
    is the head turning (+ = looking right). Median flow of tracked cockpit points (hands are outliers), summed. Cached."""
    out = f'{cache_dir}/{clip}_cockpit_yaw.npy'
    if os.path.exists(out): return np.load(out)
    f = video(clip)
    w, h = map(int, subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', f], capture_output=True, text=True).stdout.split(','))
    W = 640; H = int(round(max(w, h) / min(w, h) * W / 2) * 2); fx = F_PER_W * W
    mask = np.zeros((H, W), np.uint8); mask[int(.62 * H):int(.97 * H)] = 255
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', f, '-vf', f'scale={W}:{H},format=gray', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    prev, rate = None, []
    while len(buf := p.stdout.read(W * H)) == W * H:
        g = np.frombuffer(buf, np.uint8).reshape(H, W); r = 0.0
        if prev is not None and (p0 := cv2.goodFeaturesToTrack(prev, 300, 0.01, 7, mask=mask)) is not None and len(p0) >= 10:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, winSize=(21, 21), maxLevel=3)
            ok = st[:, 0] == 1
            if ok.sum() >= 10: r = -np.median(p1[ok, 0, 0] - p0[ok, 0, 0]) / fx
        rate.append(r); prev = g
    yaw = np.cumsum(rate)
    yaw -= median_filter(yaw, size=60 * 30, mode='nearest')   # summing steps drifts; over a minute the head averages ~forward
    np.save(out, yaw); return yaw


def refine_head_yaw(g, t0, log, init=None, iters=3, span=np.radians(15), step=np.radians(1)):
    """Each frame's head yaw = the rotation (within +-span of `init`, e.g. the cockpit estimate) that best puts its cones
    on the map built from all frames. Removes the cockpit estimate's slow drift. No ground truth is used."""
    dyaw = np.zeros(len(g)) if init is None else init.copy(); base = dyaw.copy(); grid = np.arange(-span, span + step, step)
    for _ in range(iters):
        cones = cluster(to_world(g, t0, log, dyaw), min_hits=3)
        for t in np.unique(g[:, 0]):
            m = g[:, 0] == t
            if m.sum() < 2: continue
            cost = []
            for a in grid:
                w = to_world(g[m], t0, log, base[m] + a)
                dist = [np.min(np.hypot(*(cones[cones[:, 2] == c, :2] - p).T), initial=9) for *p, c in w]
                cost.append(np.minimum(dist, 2.0).sum() + 0.5 * abs(a))     # truncated distance + weak pull to 'looking ahead'
            dyaw[m] = base[m] + grid[int(np.argmin(cost))]
    return dyaw


def turn_rates(clip):
    """Per frame (30 fps): sideways rotation rate of the far ground and of the cockpit (rad / frame, + = right). Cached.
    The cockpit rides with the car, the ground does not, so (ground - cockpit) is the car's own turn rate."""
    out = f'data/rev11/{clip}_rates.npy'
    if os.path.exists(out): return np.load(out)
    f = video(clip)
    w, h = map(int, subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', f], capture_output=True, text=True).stdout.split(','))
    W = 640; H = int(round(max(w, h) / min(w, h) * W / 2) * 2); fx = F_PER_W * W
    masks = [np.zeros((H, W), np.uint8) for _ in range(2)]
    masks[0][int(.28 * H):int(.60 * H)] = 255; masks[1][int(.62 * H):int(.97 * H)] = 255
    def rate(a, b, mask):
        p0 = cv2.goodFeaturesToTrack(a, 300, 0.01, 7, mask=mask)
        if p0 is None or len(p0) < 10: return np.nan
        p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=3)
        ok = st[:, 0] == 1
        return -np.median(p1[ok, 0, 0] - p0[ok, 0, 0]) / fx if ok.sum() >= 10 else np.nan
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', f, '-vf', f'scale={W}:{H},format=gray', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    prev, res = None, []
    while len(buf := p.stdout.read(W * H)) == W * H:
        g = np.frombuffer(buf, np.uint8).reshape(H, W)
        res.append((np.nan, np.nan) if prev is None else (rate(prev, g, masks[0]), rate(prev, g, masks[1]))); prev = g
    res = np.array(res); np.save(out, res); return res


def joint_offset(clips, log, steer, offs=np.arange(-4000, 4000, 0.5)):
    """One clock offset shared by several clips, when audio alone is ambiguous (a session repeats the same runs).
    Per clip and offset, three independent scores -- steering-logo coherence, video car-turn-rate vs imu, loudness vs speed --
    are z-scored and summed over signals and clips. Returns (best offset, its z, best z more than 30 s away)."""
    st = pd.read_csv(steer); ts, sv = st.t_us.values / 1e6, np.radians(st.v.values)
    imu = np.gradient(log['yaw'], log['t']); tot = np.zeros(len(offs)); n = np.zeros(len(offs))
    for clip in clips:
        c0, wa, rt = created(video(clip)), wheel_angles(clip), turn_rates(clip)
        car = np.convolve(np.nan_to_num(rt[:, 0] - rt[:, 1]) * 30, np.ones(30) / 30, 'same'); tv = np.arange(len(car)) / 30
        L = loudness(video(clip), 10); tl = np.arange(len(L)) / 10
        S = np.full((len(offs), 3), np.nan)
        for j, o in enumerate(offs):
            tt = c0 + o + tv[::30]; i = np.searchsorted(ts, tt).clip(1, len(ts) - 1)
            if np.abs(ts[i] - tt).max() > 0.5: continue                       # the whole clip must sit inside logged data
            S[j, 0] = abs(np.exp(3j * (wa[:, 1] - np.interp(c0 + o + wa[:, 0], ts, sv))).mean())
            r = np.interp(c0 + o + tv, log['t'], imu); S[j, 1] = np.corrcoef(car, r)[0, 1] if r.std() > 1e-3 else np.nan
            sp = np.interp(c0 + o + tl, log['t'], log['speed']); S[j, 2] = np.corrcoef(L, sp)[0, 1] if sp.std() > 0.5 else np.nan
        ok = ~np.isnan(S).all(1); tot[ok] += np.nansum((S - np.nanmean(S, 0)) / np.nanstd(S, 0), 1)[ok]; n[ok] += 1
    J = np.where(n == len(clips), tot, np.nan); b = np.nanargmax(J)
    return offs[b], J[b], np.nanmax(np.where(np.abs(offs - offs[b]) > 30, J, np.nan))


def skidpad_rings(log, t0, t1):
    """Centres of the two skidpad circles from the GPS path (cw / ccw split by yaw rate, trimmed least squares)."""
    m = (log['t'] > t0) & (log['t'] < t1)
    rate = np.gradient(log['yaw'], log['t'])
    out = []
    for s in (rate > 0.8, rate < -0.8):                   # skidpad circles turn ~1.1 rad/s; entry / exit loops ~0.5
        x, y = log['e'][m & s], log['n'][m & s]; keep = np.ones(len(x), bool)
        for _ in range(5):
            c = np.linalg.lstsq(np.c_[2 * x, 2 * y, np.ones_like(x)][keep], (x * x + y * y)[keep], rcond=None)[0]
            c, r = c[:2], np.sqrt(c[2] + c[:2] @ c[:2])
            res = np.abs(np.hypot(x - c[0], y - c[1]) - r); keep = res <= np.quantile(res, 0.6)
        out.append((c, r))
    return out


def ring_error(pts, rings):
    """Distance from each point to the nearest rules skidpad cone ring (inner r 7.625 m, outer r 10.625 m)."""
    return np.min([np.abs(np.hypot(*(pts[:, :2] - c).T) - R) for c, _ in rings for R in (7.625, 10.625)], 0)


def build_map(model, log, coarse=-82.3, head='cockpit+map', clips=CLIPS, steer=STEER, max_range=6):
    """All four clips -> (per-detection world points [east, north, colour], clustered cones, per-clip info).
    head: 'none' | 'cockpit' | 'cockpit+map' (how each frame's head yaw is set). max_range: distance error grows with
    distance squared, so only sightings within 6 m are kept (a cone is seen up close on every pass anyway)."""
    pts, info = [], {}
    for clip in clips:
        det_f = f'data/rev11/{clip}_det.npy'
        if os.path.exists(det_f): det, cam = np.load(det_f), crop(clip)[1]
        else: det, cam = detect_clip(model, clip); np.save(det_f, det)
        off, coh = steer_offset(clip, coarse[clip] if isinstance(coarse, dict) else coarse, steer=steer)
        t0 = created(video(clip)) + off
        g = ground(det, cam, max_range)
        dyaw = None
        if head != 'none':
            cy = cockpit_yaw(clip); dyaw = np.interp(g[:, 0], np.arange(len(cy)) / 30, cy)
            if head == 'cockpit+map': dyaw = refine_head_yaw(g, t0, log, dyaw)
        w = to_world(g, t0, log, dyaw)
        moving = np.interp(t0 + g[:, 0], log['t'], log['speed']) / 2.37 > 2      # wheel speed reads 2.37 x m/s (vs gps)
        pts.append(w[moving])                    # a parked car re-sees the same few cones for minutes; count driving sightings only
        info[clip] = dict(offset=off, coherence=coh, t0=t0, t1=t0 + det[:, 0].max(), frames=len(np.unique(det[:, 0])), ground=len(g))
    pts = np.vstack(pts)
    return pts, cluster(pts), info


def plot_map(log, info, cones, rings, pts=None, title=''):
    """Top-down + 3d view on one true-scale ground plane: driven path, the rules' rings (grey), mapped cones as 3d cones."""
    import matplotlib.pyplot as plt
    t = np.concatenate([np.arange(log['t'].searchsorted(i['t0']), log['t'].searchsorted(i['t1'])) for i in info.values()])
    e, n = log['e'][t], log['n'][t]
    col = np.array(['tab:blue', 'gold', 'darkorange'])[cones[:, 2].astype(int)]
    a = np.linspace(0, 2 * np.pi, 120)
    fig = plt.figure(figsize=(16, 8)); fig.suptitle(title)
    ax = fig.add_subplot(1, 2, 1)
    if pts is not None: ax.scatter(pts[:, 0], pts[:, 1], s=1, c='0.8', label='single sightings')
    for c, _ in rings:
        for r in (7.625, 10.625): ax.plot(c[0] + r * np.cos(a), c[1] + r * np.sin(a), '--', c='grey', lw=.8)
    ax.plot(e, n, 'k-', lw=.5, label='car path (gps)')
    ax.scatter(cones[:, 0], cones[:, 1], c=col, marker='^', s=70, edgecolors='k', zorder=3, label='mapped cones')
    ax.set_aspect('equal'); ax.set_xlabel('east (m)'); ax.set_ylabel('north (m)'); ax.legend(loc='upper right')
    ax3 = fig.add_subplot(1, 2, 2, projection='3d')
    ax3.plot(e, n, 0, 'k-', lw=.5)
    for c, _ in rings:
        for r in (7.625, 10.625): ax3.plot(c[0] + r * np.cos(a), c[1] + r * np.sin(a), 0, '--', c='grey', lw=.8)
    k = np.linspace(0, 2 * np.pi, 12); h, rb = 0.325 * 3, 0.114 * 3          # cones drawn 3x real size so they are visible
    for (x, y, ci, _), cc in zip(cones, col):
        ax3.plot_trisurf(np.r_[x + rb * np.cos(k), x], np.r_[y + rb * np.sin(k), y], np.r_[np.zeros(12), h], color=cc, linewidth=0)
    span = max(np.ptp(e), np.ptp(n))
    ax3.set_xlim(e.mean() - span / 2, e.mean() + span / 2); ax3.set_ylim(n.mean() - span / 2, n.mean() + span / 2); ax3.set_zlim(0, span / 6)
    ax3.set_box_aspect((1, 1, 1 / 6)); ax3.view_init(40, -70); ax3.set_xlabel('east (m)'); ax3.set_ylabel('north (m)')
    return fig
