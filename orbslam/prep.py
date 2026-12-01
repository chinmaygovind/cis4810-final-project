"""GoPro run -> ORB-SLAM3 monocular input: undistorted 640x352 gray frames at the native 30 fps, car nose blacked out,
TUM-style rgb.txt stamped in log time, and a pinhole settings yaml from the run's self-calibration.

Run from the repo root:  python orbslam/prep.py may12   -> data/rev11/orb/may12/
"""
import os, sys
import cv2, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'viz')
import gopro_map as G
from make_data import RUNS

run = sys.argv[1] if len(sys.argv) > 1 else 'may12'
stem, day, spans, _ = RUNS[run]
f, k1, *_ = np.load(f'data/rev11/selfcal_{run}.npy')
out = f'data/rev11/orb/{run}'; os.makedirs(f'{out}/rgb', exist_ok=True)
W, H = G.W, G.H
offset, synced = G.chapters(spans)

# undistortion map, our model (gopro_map.place): undistorted = distorted * (1 + k1 r_d^2); invert per output pixel by fixed point
u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
X, Y = (u - W / 2) / f, (v - H / 2) / f; xd, yd = X.copy(), Y.copy()
for _ in range(20):
    s = 1 + k1 * (xd * xd + yd * yd); xd, yd = X / s, Y / s
mx, my = (xd * f + W / 2).astype(np.float32), (yd * f + H / 2).astype(np.float32)
x0, x1, y0 = (int(c) for c in G.CAR)

cap = cv2.VideoCapture(G.video(stem)); fps = cap.get(cv2.CAP_PROP_FPS); k = 0; lines = []
while True:
    ok, im = cap.read()
    if not ok: break
    tv = k / fps; k += 1
    if not synced(np.array([tv]))[0]: continue
    g = cv2.cvtColor(cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA)[8:], cv2.COLOR_BGR2GRAY)
    g[y0:, x0:x1] = 0                                                   # the car's own nose: never a feature
    g = cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderValue=0)
    name = f'rgb/{k:06d}.jpg'; cv2.imwrite(f'{out}/{name}', g, [cv2.IMWRITE_JPEG_QUALITY, 92])
    lines.append(f'{offset(np.array([tv]))[0]:.4f} {name}')
open(f'{out}/rgb.txt', 'w').write('# timestamp filename\n# \n# \n' + '\n'.join(lines) + '\n')   # mono_tum skips 3 header lines

open(f'{out}/cam.yaml', 'w').write(f"""%YAML:1.0
loopClosing: 0          # ORB-SLAM3 v1.0 aborts in a degenerate Sim(3) merge on this run (Sophus scale assert)
Camera.type: "PinHole"
Camera.fx: {f:.3f}
Camera.fy: {f:.3f}
Camera.cx: {W / 2:.1f}
Camera.cy: {H / 2:.1f}
Camera.k1: 0.0
Camera.k2: 0.0
Camera.p1: 0.0
Camera.p2: 0.0
Camera.width: {W}
Camera.height: {H}
Camera.fps: {fps:.0f}
Camera.RGB: 1
ORBextractor.nFeatures: 2000
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
""")
print(run, len(lines), 'frames ->', out)
