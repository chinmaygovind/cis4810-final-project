"""Old pipeline (binary unet -> blobs -> pixel colour) vs ConeDet: accuracy, FLOPs, latency.

Run: python eval_det.py   (prints both tables; the notebook imports these functions)
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from torch.utils.flop_counter import FlopCounterMode
from cone_det import ConeDet, decode, IN_H, IN_W
from real_samples import load_yolo

JEFF = '../driverless-perception/model_ckpt/binary/resnet18_unet/model-28000.pth'
MIN_H = 6                                         # judge cones >= 6 px tall at 352 rows (~12 px at 720p), as in prototype


def load_old(dev):
    sys.path.append('../driverless-perception/src')      # baseline model lives in the PER repo; only needed here
    from segmentation_model import SegmentationModel
    m = SegmentationModel('binary_resnet18_unet', device=dev); m.restore_model(JEFF); m.eval(); return m


def load_new(dev, ckpt='models/cone_det.pt'):
    m = ConeDet(); m.load_state_dict(torch.load(ckpt, map_location='cpu')); return m.to(dev).eval()


@torch.no_grad()
def detect_old(m, im):
    """im (352, 640, 3) uint8 -> (N, 5) boxes [x0 y0 x1 y1 colour], the prototype.ipynb pipeline."""
    x = torch.tensor(im, dtype=torch.float32, device=m.device).permute(2, 0, 1)[None]
    mask = m.forward(x, return_logits=False)[0, 0].cpu().numpy() > 0.5
    lab, _ = ndimage.label(mask); out = []
    for i, s in enumerate(ndimage.find_objects(lab)):
        if s[0].stop - s[0].start < MIN_H: continue
        r, g, b = im[lab == i + 1].mean(0)
        out.append((s[1].start, s[0].start, s[1].stop, s[0].stop, 0 if b > r else 1 if g > 0.7 * r else 2))
    return np.array(out, float).reshape(-1, 5)


@torch.no_grad()
def detect_new(m, im, thresh=0.3):
    x = torch.tensor(im, dtype=torch.float32, device=next(m.parameters()).device).permute(2, 0, 1)[None]
    d = decode(*m(x)[:3], thresh=thresh)[0].cpu().numpy()
    return d[:, [0, 1, 2, 3, 5]]


def iou(a, b):
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return ix * iy / (area(a)[:, None] + area(b)[None] - ix * iy)


def score(dets, gts, thr=0.5):
    """Greedy one-to-one matching at IoU >= thr. Returns recall, precision, colour accuracy of matched cones."""
    tp = fp = fn = right = 0
    for d, g in zip(dets, gts):
        g = g[g[:, 3] - g[:, 1] >= MIN_H]; d = d[d[:, 3] - d[:, 1] >= MIN_H]
        if len(g) == 0: fp += len(d); continue
        if len(d) == 0: fn += len(g); continue
        M = iou(d, g); used = set(); hit = 0
        for i in np.argsort(-M.max(1)):
            j = int(M[i].argmax())
            if M[i, j] >= thr and j not in used: used.add(j); hit += 1; right += d[i, 4] == g[j, 4]
        tp += hit; fp += len(d) - hit; fn += len(g) - hit
    return dict(recall=tp / (tp + fn), precision=tp / max(tp + fp, 1), colour_acc=right / max(tp, 1), cones=tp + fn)


def mit_test(step=1):
    lab = json.load(open('data/mit_det/test.json'))
    for k in sorted(lab)[::step]:
        yield np.asarray(Image.open(f'data/mit_det/test/{k}.jpg')), np.array(lab[k], float).reshape(-1, 5)


def fsoco():
    names = {'blue_cone': 0, 'yellow_cone': 1, 'orange_cone': 2, 'large_orange_cone': 2}
    for p in sorted(Path('data/fsoco_kaggle/images').iterdir()):
        im = Image.open(p).convert('RGB'); sx, sy = IN_W / im.width, IN_H / im.height
        g = [(x0 * sx, y0 * sy, x1 * sx, y1 * sy, names[c]) for x0, y0, x1, y1, c in load_yolo(p.parent.parent / 'labels' / f'{p.stem}.txt', im.width, im.height) if c in names]
        yield np.asarray(im.resize((IN_W, IN_H), Image.BILINEAR)), np.array(g, float).reshape(-1, 5)


def flops(m, fn):
    x = torch.zeros(1, 3, IN_H, IN_W, device=next(m.parameters()).device if hasattr(m, 'parameters') else 'cpu')
    with FlopCounterMode(display=False) as fc: fn(x)
    return fc.get_total_flops() / 2 / 1e9            # multiply-adds, in G


def latency(fn, im, n=30):
    for _ in range(5): fn(im)
    if torch.cuda.is_available(): torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n): fn(im)
    if torch.cuda.is_available(): torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


if __name__ == '__main__':
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    old, new = load_old(dev), load_new(dev)
    for name, data in [('mit test', list(mit_test())), ('fsoco 95', list(fsoco()))]:
        ims, gts = zip(*data)
        for tag, f in [('old', lambda im: detect_old(old, im)), ('new', lambda im: detect_new(new, im))]:
            print(name, tag, {k: round(v, 3) for k, v in score([f(im) for im in ims], gts).items()})
    print('GMACs  old', round(flops(old.encoder, lambda x: old.decoder(old.encoder(x))), 2), ' new', round(flops(new, new), 2))
    im = ims[0]
    for d in ([dev, torch.device('cpu')] if dev.type == 'cuda' else [dev]):
        o, n = load_old(d), load_new(d)
        print(d, 'ms/frame (model + post-processing)  old', round(latency(lambda x: detect_old(o, x), im), 1), ' new', round(latency(lambda x: detect_new(n, x), im), 1))
