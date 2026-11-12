"""Replay video: glasses footage with detections (left) next to the map building itself across clips (right).
Frames where the car is parked are skipped, so the video is the driving only.

Run: python replay.py june9   -> media/june9_replay.mp4   (or june11)
"""
import subprocess, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Wedge
sys.path.append('../driverless-perception/src')
import rev11_map as R

DAYS = {'june9': dict(log=lambda: R.fetch_log(), clips={c: -82.3 for c in R.CLIPS}, steer=R.STEER),
        'june11': dict(log=lambda: R.load_log('data/rev11/log_jun11.csv'), clips={'IMG_0530': -438.5, 'IMG_0534': -437.0},
                       steer='data/rev11/steer_jun11.csv')}
day = sys.argv[1] if len(sys.argv) > 1 else 'june9'
cfg = DAYS[day]; log = cfg['log']()
cols = np.array(['tab:blue', 'gold', 'darkorange'])

# per clip: offset, detections, head yaw, and the sightings that go into the map (with their clip and video time)
clips, W_all, T_all = [], [], []
for ci, (clip, coarse) in enumerate(cfg['clips'].items()):
    off, _ = R.steer_offset(clip, coarse, steer=cfg['steer'])
    t0 = R.created(f'data/rev11/{clip}.MOV') + off
    (_, r0, _), cam = R.crop(clip)
    det = np.load(f'data/rev11/{clip}_det.npy')
    g = R.ground(det, cam, max_range=6)
    cy = R.cockpit_yaw(clip)
    dyaw = R.refine_head_yaw(g, t0, log, np.interp(g[:, 0], np.arange(len(cy)) / 30, cy))
    w = R.to_world(g, t0, log, dyaw)
    mv = np.interp(t0 + g[:, 0], log['t'], log['speed']) / 2.37 > 2
    W_all.append(w[mv]); T_all.append(np.c_[np.full(mv.sum(), ci), g[mv, 0]])
    clips.append(dict(name=clip, t0=t0, r0=r0, det=det, cy=cy))
W_all, T_all = np.vstack(W_all), np.vstack(T_all)
rings = R.skidpad_rings(log, min(c['t0'] for c in clips), max(c['t0'] + c['det'][:, 0].max() for c in clips))
xmin, xmax = min(c[0] for c, _ in rings) - 13, max(c[0] for c, _ in rings) + 13
ymin, ymax = min(c[1] for c, _ in rings) - 13, max(c[1] for c, _ in rings) + 13

fig = plt.figure(figsize=(16, 9), dpi=80)
axv = fig.add_axes([0.01, 0.03, 0.40, 0.9]); axm = fig.add_axes([0.44, 0.06, 0.54, 0.86])
FW, FH = fig.canvas.get_width_height()
Path('media').mkdir(exist_ok=True); out = f'media/{day}_replay.mp4'
enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', f'{FW}x{FH}', '-r', str(R.FPS), '-i', '-',
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', out], stdin=subprocess.PIPE)
a = np.linspace(0, 2 * np.pi, 200); n_frames = 0
for ci, c in enumerate(clips):
    f = f"data/rev11/{c['name']}.MOV"
    w0, h0 = map(int, subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', f], capture_output=True, text=True).stdout.split(','))
    PW, PH = min(w0, h0), max(w0, h0); VH = 720; VW = int(round(PW * VH / PH / 2) * 2); s_crop, s_vid = 640 / PW, VH / PH
    src = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', f, '-vf', f'fps={R.FPS},scale={VW}:{VH}', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    k = 0
    while len(buf := src.stdout.read(VW * VH * 3)) == VW * VH * 3:
        t = k / R.FPS; tl = c['t0'] + t; k += 1
        v_ms = np.interp(tl, log['t'], log['speed']) / 2.37
        if v_ms < 1.5: continue                                           # skip parked stretches
        axv.clear(); axm.clear()
        axv.imshow(np.frombuffer(buf, np.uint8).reshape(VH, VW, 3)); axv.axis('off')
        for _, u, v, hpx, col, sc in c['det'][np.abs(c['det'][:, 0] - t) < 1e-6]:   # crop px -> full frame px -> video px
            U, V, Hh = u / s_crop * s_vid, (v / s_crop + c['r0']) * s_vid, hpx / s_crop * s_vid
            axv.add_patch(Rectangle((U - 0.35 * Hh, V - Hh), 0.7 * Hh, Hh, fill=False, ec=cols[int(col)], lw=2.5))
        head = np.interp(t, np.arange(len(c['cy'])) / 30, c['cy'])
        axv.set_title(f"{c['name']}  ({ci + 1}/{len(clips)})   speed {v_ms:4.1f} m/s   head {np.degrees(head):+4.0f}°", fontsize=13)
        for cc, _ in rings:
            for r in (7.625, 10.625): axm.plot(cc[0] + r * np.cos(a), cc[1] + r * np.sin(a), '--', c='0.8', lw=.8)
        seen = (T_all[:, 0] < ci) | ((T_all[:, 0] == ci) & (T_all[:, 1] <= t))
        conf = R.cluster(W_all[seen]) if seen.any() else np.zeros((0, 4))
        if seen.any(): axm.scatter(W_all[seen, 0], W_all[seen, 1], s=4, c=cols[W_all[seen, 2].astype(int)], alpha=.35)
        if len(conf): axm.scatter(conf[:, 0], conf[:, 1], c=cols[conf[:, 2].astype(int)], marker='^', s=140, edgecolors='k', zorder=4)
        m = (log['t'] >= c['t0']) & (log['t'] <= tl)
        axm.plot(log['e'][m], log['n'][m], 'k-', lw=.8)
        E, N, th = (np.interp(tl, log['t'], log[x]) for x in ('e', 'n', 'yaw'))
        ang = 90 - np.degrees(th + head)                                  # heading is cw from north; matplotlib is ccw from east
        axm.add_patch(Wedge((E, N), 6, ang - 35, ang + 35, color='tab:green', alpha=.2))
        axm.plot(E, N, 'o', c='crimson', ms=9, zorder=5)
        axm.arrow(E, N, 2.2 * np.sin(th), 2.2 * np.cos(th), width=.25, color='crimson', zorder=5)
        axm.set_xlim(xmin, xmax); axm.set_ylim(ymin, ymax); axm.set_aspect('equal'); axm.set_xticks([]); axm.set_yticks([])
        axm.set_title(f'{day}: {seen.sum()} sightings -> {len(conf)} cones (>= 10 sightings)    green = where the driver looks', fontsize=13)
        fig.canvas.draw(); enc.stdin.write(fig.canvas.buffer_rgba().tobytes()); n_frames += 1
    src.stdout.close(); src.wait()
enc.stdin.close(); enc.wait()
print(out, n_frames, 'frames', f'{n_frames / R.FPS:.0f} s')
