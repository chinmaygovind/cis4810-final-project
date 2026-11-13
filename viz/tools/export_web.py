"""Static copy of the viewer for a web host: page + light car + run data + small web videos (480 px, 15 fps, no audio).
Pillarboxed phone uploads are cropped to their picture and the run's camera.frame / content are rewritten to match.

    python viz/tools/export_web.py ~/Github/website/site/cis4810/final-project-demo
"""
import json, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

V = os.path.join(os.path.dirname(__file__), '..')
out = os.path.expanduser(sys.argv[1])
for d in ('assets', 'data', 'media'): os.makedirs(f'{out}/{d}', exist_ok=True)
shutil.copy(f'{V}/index.html', f'{out}/index.html')
for f in ('rev11_light.glb', 'rev11_wheel.glb'): shutil.copy(f'{V}/assets/{f}', f'{out}/assets/{f}')
runs = json.load(open(f'{V}/data/runs.json')); shutil.copy(f'{V}/data/runs.json', f'{out}/data/runs.json')

jobs = []
for run in runs:
    R = json.load(open(f'{V}/data/{run}.json')); src = os.path.realpath(f'{V}/{R["video"]}'); cam = R['camera']
    cx, cw = cam.get('content', [0, 1])
    if cw < 1:                                            # keep only the picture: crop it out, then re-express frame in it
        vf = f'scale=1280:720,crop={round(cw * 1280)}:720:{round(cx * 1280)}:0,scale=240:-2'
        fx, fy, fw, fh = cam['frame']; cam['frame'] = [(fx - cx) / cw, fy, fw / cw, fh]
        cam['aspect'] = cw * 16 / 9; cam['content'] = [0, 1]
    elif cam.get('aspect', 16 / 9) < 1: vf = 'scale=360:-2'
    else: vf = 'scale=480:-2'
    R['video'] = f'media/{run}.mp4'
    json.dump(R, open(f'{out}/data/{run}.json', 'w'), separators=(',', ':'))
    dst = f'{out}/media/{run}.mp4'
    if not os.path.exists(dst):
        jobs.append(['ffmpeg', '-v', 'error', '-y', '-i', src, '-an', '-vf', f'fps=15,{vf}', '-c:v', 'libx264', '-preset', 'slow', '-crf', '31',
                     '-g', '30', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-threads', '4', dst])
with ThreadPoolExecutor(4) as ex: list(ex.map(lambda c: subprocess.run(c, check=True), jobs))
for d in ('assets', 'data', 'media'):
    for f in sorted(os.listdir(f'{out}/{d}')): print(f'{d}/{f}', f'{os.path.getsize(f"{out}/{d}/{f}") / 1e6:.1f} MB')
