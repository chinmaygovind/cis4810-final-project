"""REV 11 GoPro frames -> data/rev11_pose/{run}_{sec}.jpg (640x352) + labels.json for the detector's pose head.

The SAM 3 training set (MIT) has almost no knocked-over cones (~2 %), but our runs are full of them, so the pose labels come
from our own footage: the current detector's boxes, and inside each box the cone's colour mask -> cone_pose.pose.
Label rows: [x0, y0, x1, y1, colour, state, angle]; state 0 upright, 1 tipped, -1 unknown; angle base -> tip (rad) or nan.
Run: python prep_pose.py   (1 frame per second of every GoPro endurance run)
"""
import json, subprocess, sys
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, 'viz'); sys.path.append('../driverless-perception/src')
import gopro_map as G
from cone_det import ConeDet, decode
from cone_pose import colour_mask, pose
from make_data import RUNS

OUT, MIN_H = Path('data/rev11_pose'), 10          # pose is only read off boxes at least 10 px tall at 640x352


def frames_hd(stem, fps=1):
    """Yield (t, 1280x704 rgb) at fps: the detector's frame at twice the resolution, for the colour masks."""
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', G.video(stem), '-vf', f'fps={fps},scale=1280:720,crop=1280:704:0:16', '-pix_fmt', 'rgb24',
                          '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    k, n = 0, 1280 * 704 * 3
    while len(buf := p.stdout.read(n)) == n:
        yield k / fps, np.frombuffer(buf, np.uint8).reshape(704, 1280, 3); k += 1


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    m = ConeDet(); m.load_state_dict(torch.load('models/cone_det.pt', map_location='cpu'), strict=False); m.cuda().eval()
    labels = {}
    for run in ('may12', 'may2', 'apr9'):
        stem = RUNS[run][0]; n = 0
        for t, hd in frames_hd(stem):
            im = cv2.resize(hd, (640, 352), interpolation=cv2.INTER_AREA)
            with torch.no_grad():
                d = decode(*m(torch.tensor(im, dtype=torch.float32, device='cuda').permute(2, 0, 1)[None])[:3], thresh=0.4)[0].cpu().numpy()
            rows = []
            for x0, y0, x1, y1, s, c in d[:, :6]:
                u = (x0 + x1) / 2
                if G.CAR[0] < u < G.CAR[1] and y1 > G.CAR[2]: continue
                st, ang = -1, np.nan
                if y1 - y0 >= MIN_H and x0 > 1 and x1 < 639 and y1 < 351:
                    mk = colour_mask(hd, (2 * x0, 2 * y0, 2 * x1, 2 * y1), c)
                    r = pose(mk, min_h=2 * MIN_H) if mk is not None else None
                    if r is not None: st, ang = int(r[0]), (np.nan if r[1] is None else float(r[1]))
                rows.append([round(float(v), 1) for v in (x0, y0, x1, y1)] + [int(c), st, None if np.isnan(ang) else round(ang, 3)])
            if any(r[5] >= 0 for r in rows):
                key = f'{run}_{int(t):05d}'; labels[key] = rows; n += 1
                cv2.imwrite(str(OUT / f'{key}.jpg'), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(run, n, 'frames with a pose label', flush=True)
    json.dump(labels, open(OUT / 'labels.json', 'w'))
    rows = [r for v in labels.values() for r in v]
    print('labels: upright', sum(r[5] == 0 for r in rows), 'tipped', sum(r[5] == 1 for r in rows), 'unknown', sum(r[5] == -1 for r in rows))
