"""Live cone mapping: one camera frame + the car's current pose in, updated cone map out. Built to run on the car.

Per frame: ConeDet (GPU, fp16) -> ground projection with the IMU pitch -> incremental tracker -> when a track ends, merge it
into the map through a 1 m spatial hash; a cone is confirmed on its 2nd pass. Every step is O(detections in the frame).
The camera model comes from a one-time mount calibration (gopro_map.self_calibrate or a checkerboard), not per run.

Replay a recorded run as if live and time every stage:   python live.py may12
Export the detector for TensorRT on a Jetson:            python live.py --onnx   ->  models/cone_det.onnx
"""
import sys, time
from collections import defaultdict
import numpy as np, torch
from cone_det import ConeDet, decode, IN_H, IN_W


class LiveMapper:
    def __init__(self, model, camera, min_frames=9, gate=1.5, idle=0.6, merge=1.0, passes=2, max_range=15.0, car_mask=(179, 448, 218)):
        """camera = (focal px, k1 radial distortion, height m, pitch rad, camera metres ahead of the gps point), for 640x352 frames.
        car_mask = (u0, u1, v_top): boxes whose foot lands on the car's own bodywork are ignored."""
        self.model, self.dev = model.eval(), next(model.parameters()).device
        self.f, self.k1, self.h, self.pitch, self.dx = camera
        self.min_frames, self.gate, self.idle, self.merge, self.passes, self.max_range, self.car_mask = min_frames, gate, idle, merge, passes, max_range, car_mask
        self.open = []                                          # open tracks: [sx, sy, sw, t_first, t_last, n, v0, v1, v2]
        self.cones = []                                         # cones: [sx, sy, sw, passes, v0, v1, v2, t_confirmed or nan]
        self.grid = defaultdict(list); self.cell = []           # 1 m cell -> cone indices, and each cone's current cell
        self.timing = defaultdict(float); self.frames = 0

    @torch.no_grad()
    def detect(self, frame):
        """frame: (352, 640, 3) uint8 rgb -> (N, 4) [u_foot, v_foot, colour, score]."""
        x = torch.from_numpy(frame).to(self.dev, non_blocking=True).permute(2, 0, 1)[None].float()
        with torch.autocast(self.dev.type, torch.float16, enabled=self.dev.type == 'cuda'):
            hm, wh, off = self.model(x)
        d = decode(hm.float(), wh.float(), off.float(), thresh=0.4, k=64)[0].cpu().numpy()
        u0, u1, vt = self.car_mask; u = (d[:, 0] + d[:, 2]) / 2
        keep = ~((u > u0) & (u < u1) & (d[:, 3] > vt))
        return np.c_[u, d[:, 3], d[:, 5], d[:, 4]][keep]

    def to_world(self, det, pose):
        """Foot pixels -> world (east, north) with flat ground and the camera tilted by its mount pitch + the car's pitch."""
        e, n, yaw, car_pitch = pose
        xd, yd = (det[:, 0] - IN_W / 2) / self.f, (det[:, 1] - IN_H / 2) / self.f
        s = 1 + self.k1 * (xd * xd + yd * yd); X, Y = xd * s, yd * s
        pt = self.pitch + car_pitch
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
            if t - k[4] > self.idle: self._commit(k, t)
            else: still.append(k)
        self.open = still
        for e, n, c, r, sc in w:
            wt = 1 / max(r, 1.0) ** 2; best, bd = None, self.gate
            for k in self.open:
                d = np.hypot(k[0] / k[2] - e, k[1] / k[2] - n)
                if d < bd: best, bd = k, d
            if best is None: best = [0., 0., 0., t, t, 0, 0., 0., 0.]; self.open.append(best)
            best[0] += wt * e; best[1] += wt * n; best[2] += wt; best[4] = t; best[5] += 1; best[6 + int(c)] += wt * sc

    def _commit(self, k, t):
        """A pass is over: fold its estimate into the nearest cone (or start one); confirm on the 2nd pass."""
        if k[5] < self.min_frames: return
        e, n = k[0] / k[2], k[1] / k[2]; cx, cy = int(np.floor(e)), int(np.floor(n))
        best, bd = None, self.merge
        for gx in (cx - 1, cx, cx + 1):
            for gy in (cy - 1, cy, cy + 1):
                for i in self.grid[(gx, gy)]:
                    c = self.cones[i]; d = np.hypot(c[0] / c[2] - e, c[1] / c[2] - n)
                    if d < bd: best, bd = i, d
        if best is None:
            self.cones.append([k[0], k[1], k[2], 1, k[6], k[7], k[8], np.nan]); self.cell.append(None); self._file(len(self.cones) - 1); return
        c = self.cones[best]
        c[0] += k[0]; c[1] += k[1]; c[2] += k[2]; c[3] += 1; c[4] += k[6]; c[5] += k[7]; c[6] += k[8]
        if c[3] >= self.passes and np.isnan(c[7]): c[7] = t
        self._file(best)
        # the update moved this cone: if it now sits within `merge` of another cone they are one cone (FSAE cones never are that close)
        e, n = c[0] / c[2], c[1] / c[2]; nx, ny = self.cell[best]
        for gx in (nx - 1, nx, nx + 1):
            for gy in (ny - 1, ny, ny + 1):
                for j in list(self.grid[(gx, gy)]):
                    o = self.cones[j]
                    if j == best or np.hypot(o[0] / o[2] - e, o[1] / o[2] - n) >= self.merge: continue
                    for q in range(7): c[q] += o[q]
                    if c[3] >= self.passes: c[7] = np.nanmin([t if np.isnan(c[7]) else c[7], o[7]])
                    self.grid[self.cell[j]].remove(j); self.cell[j] = None; o[:] = [0., 0., 0., 0, 0., 0., 0., np.nan]
        self._file(best)

    def _file(self, i):
        """Keep cone i in the grid cell of its current position (cells are tracked explicitly, so a merge can't desync them)."""
        c = self.cones[i]; cell = (int(np.floor(c[0] / c[2])), int(np.floor(c[1] / c[2])))
        if self.cell[i] == cell: return
        if self.cell[i] is not None: self.grid[self.cell[i]].remove(i)
        self.grid[cell].append(i); self.cell[i] = cell

    def step(self, t, frame, pose):
        """One live frame. pose = (east m, north m, yaw rad cw from north, car pitch rad) at the frame's time."""
        a = time.perf_counter(); det = self.detect(frame)
        if self.dev.type == 'cuda': torch.cuda.synchronize()
        b = time.perf_counter(); w = self.to_world(det, pose)
        c = time.perf_counter(); self.track(t, w)
        d = time.perf_counter()
        self.timing['detect'] += b - a; self.timing['project'] += c - b; self.timing['track+map'] += d - c; self.frames += 1
        return det, w

    def confirmed(self):
        """Current map: rows [east, north, colour, passes] for cones seen on >= `passes` passes."""
        C = np.array(self.cones).reshape(-1, 8); C = C[(C[:, 3] >= self.passes) & (C[:, 2] > 0)]
        return np.c_[C[:, 0] / C[:, 2], C[:, 1] / C[:, 2], np.argmax(C[:, 4:7], 1), C[:, 3]]


def export_onnx(ckpt='models/cone_det.pt', out='models/cone_det.onnx'):
    """Detector -> ONNX (fixed 1x3x352x640, raw 0-255 rgb in; heatmap / size / offset out). On the Jetson:
    trtexec --onnx=cone_det.onnx --fp16 --saveEngine=cone_det.engine"""
    m = ConeDet(); m.load_state_dict(torch.load(ckpt, map_location='cpu')); m.eval()
    torch.onnx.export(m, torch.zeros(1, 3, IN_H, IN_W), out, input_names=['image'], output_names=['heatmap', 'size', 'offset'], opset_version=17, dynamo=False)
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
    for k in list(L.open): L._commit(k, 1e18)
    wall = time.perf_counter() - wall0; n = L.frames
    print(f'{run}: {n} frames ({n / 30 / 60:.1f} min of video at 30 fps)')
    for k, v in L.timing.items(): print(f'  {k:<10} {1000 * v / n:6.2f} ms/frame')
    tot = sum(L.timing.values()) / n
    print(f'  {"total":<10} {1000 * tot:6.2f} ms/frame  ->  {1 / tot:.0f} fps possible, {1 / tot / 30:.1f}x real time (camera is 30 fps)')
    print(f'  (video decoding, which a live camera does not need: {1000 * decode_s / max(n, 1):.2f} ms/frame)')
    C = L.confirmed(); print(f'  map: {len(C)} confirmed cones, {len(L.cones)} candidates')
