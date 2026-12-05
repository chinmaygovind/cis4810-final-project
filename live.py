"""Live cone mapping: one camera frame + the car's current pose in, updated cone map out. Built to run on the car.

Per frame: ConeDet (GPU, fp16) -> ground projection with the IMU pitch -> incremental tracker -> map through a 1 m spatial hash.
A cone is confirmed on its FIRST approach, once a track has followed it for `min_frames` frames (0.3 s, ~10 m ahead of the car),
and later passes refine it: a new pass joins the nearest cone within `assoc` m (its first estimate is from ~10 m away and often
1-2 m off), the rest of that pass's close-up sightings go into the same cone, and cones that end up within `merge` m are merged.
The camera model comes from a one-time mount calibration (gopro_map.self_calibrate or a checkerboard), not per run.

Replay a recorded run as if live and time every stage:   python live.py may12
Export the detector for TensorRT on a Jetson:            python live.py --onnx   ->  models/cone_det.onnx
"""
import sys, time
from collections import defaultdict
import numpy as np, torch
from cone_det import ConeDet, decode, IN_H, IN_W
G_PITCH_GAIN = 0.0                                          # = gopro_map.PITCH_GAIN (not imported: live.py runs on the car without it)


class LiveMapper:
    def __init__(self, model, camera, min_frames=9, gate=1.5, idle=0.6, assoc=1.5, merge=1.0, max_range=15.0, car_mask=(179, 448, 218),
                 loc_gain=0.01, loc_range=8.0, loc_max=3.0):
        """camera = (focal px, k1 radial distortion, height m, pitch rad, camera metres ahead of the gps point), for 640x352 frames.
        car_mask = (u0, u1, v_top): boxes whose foot lands on the car's own bodywork are ignored.
        assoc: a new pass joins the nearest cone within this (its first estimate is from ~10 m away, often 1-2 m off);
        merge: two cones closer than this become one (FSAE cones never are).
        loc_gain: localization, a running correction to the GPS position pulled each frame toward where the established cones
        (seen on >= 2 passes) say the car is, using sightings within loc_range m (the accurate ones). 0 = trust the GPS.
        At 0.01 (time constant ~3 s at 30 fps): 5/12 pass-to-cone agreement 0.48 -> 0.29 m, 413 -> 287 cones (GPS-drift
        duplicates merge), path vs the drawn racing line 0.90 -> 0.77 m; 0.1 over-corrects."""
        self.model, self.dev = (model.eval(), next(model.parameters()).device) if model is not None else (None, torch.device('cpu'))
        self.f, self.k1, self.h, self.pitch, self.dx = camera
        self.min_frames, self.gate, self.idle, self.assoc, self.merge, self.max_range, self.car_mask = min_frames, gate, idle, assoc, merge, max_range, car_mask
        self.open = []                                          # open tracks: [sx, sy, sw, t_first, t_last, n, v0, v1, v2, snapshot or None]
        self.cones = []                                         # cones: [sx, sy, sw, passes, v0, v1, v2, t_confirmed]
        self.grid = defaultdict(list); self.cell = []           # 1 m cell -> cone indices, and each cone's current cell
        self.merged = {}                                        # merged-away cone -> the cone that absorbed it
        self.hist = defaultdict(list)                           # cone -> [(t, east, north)] after every commit that moved it
        self.timing = defaultdict(float); self.frames = 0
        self.loc_gain, self.loc_range, self.loc_max = loc_gain, loc_range, loc_max
        self.corr = np.zeros(2); self.corr_log = []                # GPS correction (east, north m) and its history [t, de, dn]

    @torch.no_grad()
    def detect(self, frame):
        """frame: (352, 640, 3) uint8 rgb -> (N, 4) [u_foot, v_foot, colour, score]."""
        x = torch.from_numpy(frame).to(self.dev, non_blocking=True).permute(2, 0, 1)[None].float()
        with torch.autocast(self.dev.type, torch.float16, enabled=self.dev.type == 'cuda'):
            hm, wh, off, _ = self.model(x)
        d = decode(hm.float(), wh.float(), off.float(), thresh=0.5, k=64)[0].cpu().numpy()
        u0, u1, vt = self.car_mask; u = (d[:, 0] + d[:, 2]) / 2
        keep = ~((u > u0) & (u < u1) & (d[:, 3] > vt))
        return np.c_[u, d[:, 3], d[:, 5], d[:, 4]][keep]

    def to_world(self, det, pose):
        """Foot pixels -> world (east, north) with flat ground and the camera tilted by its mount pitch + the car's pitch."""
        e, n, yaw, car_pitch = pose
        xd, yd = (det[:, 0] - IN_W / 2) / self.f, (det[:, 1] - IN_H / 2) / self.f
        s = 1 + self.k1 * (xd * xd + yd * yd); X, Y = xd * s, yd * s
        pt = self.pitch + G_PITCH_GAIN * car_pitch                # gopro_map.PITCH_GAIN: the logged pitch is not the camera's
        rx, ry, rz = np.cos(pt) - Y * np.sin(pt), -X, -np.sin(pt) - Y * np.cos(pt)
        with np.errstate(divide='ignore', invalid='ignore'): lam = np.where(rz < 0, -self.h / rz, np.nan)
        fw, lf = rx * lam, ry * lam; r = np.hypot(fw, lf)
        ok = np.isfinite(fw) & (fw > 0) & (r < self.max_range)
        ce, cn = e + self.dx * np.sin(yaw), n + self.dx * np.cos(yaw)
        return np.c_[ce + fw * np.sin(yaw) - lf * np.cos(yaw), cn + fw * np.cos(yaw) + lf * np.sin(yaw), det[:, 2], r, det[:, 3]][ok]

    def track(self, t, w):
        """Associate this frame's sightings with open tracks (nearest within the gate), start new ones, close idle ones."""
        still = []
        for k in self.open:
            if t - k[4] > self.idle: self._close(k, t)
            else: still.append(k)
        self.open = still
        for e, n, c, r, sc in w:
            wt = 1 / max(r, 1.0) ** 2; best, bd = None, self.gate
            for k in self.open:
                d = np.hypot(k[0] / k[2] - e, k[1] / k[2] - n)
                if d < bd: best, bd = k, d
            if best is None: best = [0., 0., 0., t, t, 0, 0., 0., 0., None]; self.open.append(best)
            best[0] += wt * e; best[1] += wt * n; best[2] += wt; best[4] = t; best[5] += 1; best[6 + int(c)] += wt * sc
            if best[5] == self.min_frames:                      # followed long enough: confirm now, while still approaching
                best[9] = (list(best[:9]), self._commit(best[:9], t))   # (what was committed, into which cone)
            elif best[9] is not None:                          # confirmed earlier this pass: log the cone's running estimate
                snap, i = best[9]
                while self.cones[i][2] == 0: i = self.merged[i]
                c = self.cones[i]; s = [c[q] + best[q] - snap[q] for q in range(3)]; h = self.hist[i]
                if not h or np.hypot(s[0] / s[2] - h[-1][1], s[1] / s[2] - h[-1][2]) > .05: h.append((t, s[0] / s[2], s[1] / s[2]))

    def localize(self, t, w):
        """Shift this frame's sightings by the running GPS correction, then update it: each near sighting that lands within
        1 m of an established cone votes for the offset that would put it exactly on that cone (weighted 1/range: close
        sightings are the accurate ones); the correction moves loc_gain of the way to the weighted mean vote."""
        if not self.loc_gain or not len(w): return w
        w = w.copy(); w[:, :2] += self.corr; num, den = np.zeros(2), 0.0
        for e, n, c, r, sc in w:
            if r > self.loc_range: continue
            cx, cy = int(np.floor(e)), int(np.floor(n)); best, bd = None, 1.0
            for gx in (cx - 1, cx, cx + 1):
                for gy in (cy - 1, cy, cy + 1):
                    for i in self.grid.get((gx, gy), ()):
                        k = self.cones[i]
                        if k[3] < 2: continue
                        d = np.hypot(k[0] / k[2] - e, k[1] / k[2] - n)
                        if d < bd: best, bd = k, d
            if best is not None: wt = 1 / max(r, 1.0); num += wt * (np.array([best[0] / best[2] - e, best[1] / best[2] - n])); den += wt
        if den:
            self.corr += self.loc_gain * num / den
            if np.hypot(*self.corr) > self.loc_max: self.corr *= self.loc_max / np.hypot(*self.corr)
        self.corr_log.append((t, *self.corr)); return w

    def _close(self, k, t):
        """A pass is over: fold what the track saw after it confirmed (the close-up, best part) into its cone."""
        if k[9] is None: return                                 # never reached min_frames: noise
        snap, i = k[9]; d = [a - b for a, b in zip(k[:9], snap)]
        while self.cones[i][2] == 0: i = self.merged[i]       # its cone was merged into another since
        if d[2] > 0: self._commit(d, t, new_pass=False, into=i)

    def _commit(self, k, t, new_pass=True, into=None):
        """Fold a track estimate into cone `into`, else the nearest cone within `merge` (or start one, confirmed at once).
        Returns the cone's index. The rest of a track always goes into the cone its start confirmed, so the cone slides from its
        far-off first estimate to the close-up one instead of leaving a duplicate behind."""
        e, n = k[0] / k[2], k[1] / k[2]; cx, cy = int(np.floor(e)), int(np.floor(n))
        best, bd = into, (0 if into is not None else self.assoc)
        R = int(np.ceil(max(self.assoc, self.merge)))          # 1 m cells: look far enough for both radii
        for gx in range(cx - R, cx + R + 1):
            for gy in range(cy - R, cy + R + 1):
                for i in self.grid[(gx, gy)]:
                    c = self.cones[i]; d = np.hypot(c[0] / c[2] - e, c[1] / c[2] - n)
                    if d < bd: best, bd = i, d
        if best is None:
            self.cones.append([k[0], k[1], k[2], 1, k[6], k[7], k[8], t]); self.cell.append(None); self._file(len(self.cones) - 1)
            self.hist[len(self.cones) - 1].append((t, e, n)); return len(self.cones) - 1
        c = self.cones[best]
        c[0] += k[0]; c[1] += k[1]; c[2] += k[2]; c[3] += new_pass; c[4] += k[6]; c[5] += k[7]; c[6] += k[8]
        self._file(best)
        # the update moved this cone: if it now sits within `merge` of another cone they are one cone (FSAE cones never are that close)
        e, n = c[0] / c[2], c[1] / c[2]; nx, ny = self.cell[best]
        for gx in range(nx - R, nx + R + 1):
            for gy in range(ny - R, ny + R + 1):
                for j in list(self.grid[(gx, gy)]):
                    o = self.cones[j]
                    if j == best or np.hypot(o[0] / o[2] - e, o[1] / o[2] - n) >= self.merge: continue
                    for q in range(7): c[q] += o[q]
                    c[7] = min(c[7], o[7])
                    hb = self.hist[best]; self.hist[best] = [h for h in self.hist.pop(j, []) if not hb or h[0] < hb[0][0]] + hb   # keep the earlier cone's past
                    self.grid[self.cell[j]].remove(j); self.cell[j] = None; o[:] = [0., 0., 0., 0, 0., 0., 0., np.nan]; self.merged[j] = best
        self._file(best); self.hist[best].append((t, c[0] / c[2], c[1] / c[2])); return best

    def _file(self, i):
        """Keep cone i in the grid cell of its current position (cells are tracked explicitly, so a merge can't desync them)."""
        c = self.cones[i]; cell = (int(np.floor(c[0] / c[2])), int(np.floor(c[1] / c[2])))
        if self.cell[i] == cell: return
        if self.cell[i] is not None: self.grid[self.cell[i]].remove(i)
        self.grid[cell].append(i); self.cell[i] = cell

    def step(self, t, frame, pose, det=None):
        """One live frame. pose = (east m, north m, yaw rad cw from north, car pitch rad) at the frame's time.
        det: already-run detections [u_foot, v_foot, colour, score] (replaying a recording) instead of a frame."""
        a = time.perf_counter()
        if det is None:
            det = self.detect(frame)
            if self.dev.type == 'cuda': torch.cuda.synchronize()
        b = time.perf_counter(); w = self.to_world(det, pose)
        c = time.perf_counter(); w = self.localize(t, w); self.track(t, w)
        d = time.perf_counter()
        self.timing['detect'] += b - a; self.timing['project'] += c - b; self.timing['track+map'] += d - c; self.frames += 1
        return det, w

    def history(self):
        """For each confirmed() row, its estimate over time: (n, 3) [t, east, north], from the first (far-off) estimate to the close-up one."""
        return [np.array(self.hist[i]) for i, c in enumerate(self.cones) if c[2] > 0]

    def confirmed(self):
        """Current map: rows [east, north, colour, passes, t_confirmed, colour share]."""
        C = np.array(self.cones).reshape(-1, 8); C = C[C[:, 2] > 0]; v = C[:, 4:7]
        return np.c_[C[:, 0] / C[:, 2], C[:, 1] / C[:, 2], np.argmax(v, 1), C[:, 3], C[:, 7], v.max(1) / np.maximum(v.sum(1), 1e-9)]


def map_sightings(w, mapper=False, **kw):
    """Run the live mapper's localization + tracking + map over already-placed sightings (rows [east, north, colour, t, range,
    score], e.g. gopro_map.place), frame by frame in time order, exactly as on the car minus the detector.
    -> confirmed() at the end, or (with mapper=True) the LiveMapper and the sightings as it placed them."""
    L = LiveMapper(None, (1, 0, 1, 0, 0), **kw); w = w[np.argsort(w[:, 3], kind='stable')]
    ts, idx = np.unique(w[:, 3], return_index=True); out = []
    for t, a, b in zip(ts, idx, np.r_[idx[1:], len(w)]):
        f = L.localize(t, w[a:b][:, [0, 1, 2, 4, 5]]); L.track(t, f); out.append(f)
    for o in list(L.open): L._close(o, 1e18)
    if not mapper: return L.confirmed()
    f = np.vstack(out); return L, np.c_[f[:, :3], w[:, 3], f[:, 3:], w[:, 6:]]   # extra columns (pose) carried through


def export_onnx(ckpt='models/cone_det.pt', out='models/cone_det.onnx'):
    """Detector -> ONNX (fixed 1x3x352x640, raw 0-255 rgb in; heatmap / size / offset / pose out). On the Jetson:
    trtexec --onnx=cone_det.onnx --fp16 --saveEngine=cone_det.engine"""
    m = ConeDet(); m.load_state_dict(torch.load(ckpt, map_location='cpu')); m.eval()
    torch.onnx.export(m, torch.zeros(1, 3, IN_H, IN_W), out, input_names=['image'], output_names=['heatmap', 'size', 'offset', 'pose'], opset_version=17, dynamo=False)
    print('wrote', out)


if __name__ == '__main__':
    if '--onnx' in sys.argv: export_onnx(); sys.exit()
    sys.path.append('../driverless-perception/src')
    import gopro_map as G
    sys.path.insert(0, 'viz'); from make_data import RUNS
    run = sys.argv[1] if len(sys.argv) > 1 else 'may12'
    stem, day, spans, _ = RUNS[run]
    log = G.fetch_day(day); offset, synced = G.chapters(spans)
    cam = np.load(f'data/rev11/selfcal_{run}.npy'); p0 = 0.0
    det_ref = G.detect(None, stem); p0 = G.calibrate(stem, log, offset, det_ref[synced(det_ref[:, 0])])[1]   # the mount's reference pitch
    m = ConeDet(); m.load_state_dict(torch.load('models/cone_det.pt', map_location='cpu')); m.to('cuda' if torch.cuda.is_available() else 'cpu')
    L = LiveMapper(m, cam)
    for _ in range(10): L.detect(np.zeros((IN_H, IN_W, 3), np.uint8))   # warm-up
    L.timing.clear(); L.frames = 0
    wall0 = time.perf_counter(); video_s = 0.0; decode_s = 0.0; t_prev = time.perf_counter()
    for tv, frame in G.frames(stem, fps=30):
        decode_s += time.perf_counter() - t_prev
        if synced(np.array([tv]))[0]:
            tl = offset(np.array([tv]))[0]
            pose = (np.interp(tl, log['t'], log['e']), np.interp(tl, log['t'], log['n']), np.interp(tl, log['t'], log['yaw']), np.interp(tl, log['t'], log['pitch']) - p0)
            L.step(tl, frame, pose); video_s = tv
        t_prev = time.perf_counter()
    for k in list(L.open): L._close(k, 1e18)
    wall = time.perf_counter() - wall0; n = L.frames
    print(f'{run}: {n} frames ({n / 30 / 60:.1f} min of video at 30 fps)')
    for k, v in L.timing.items(): print(f'  {k:<10} {1000 * v / n:6.2f} ms/frame')
    tot = sum(L.timing.values()) / n
    print(f'  {"total":<10} {1000 * tot:6.2f} ms/frame  ->  {1 / tot:.0f} fps possible, {1 / tot / 30:.1f}x real time (camera is 30 fps)')
    print(f'  (video decoding, which a live camera does not need: {1000 * decode_s / max(n, 1):.2f} ms/frame)')
    C = L.confirmed(); print(f'  map: {len(C)} cones, confirmed on the first approach; {(C[:, 3] >= 2).sum()} seen again on a later pass')
