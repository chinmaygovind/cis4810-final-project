"""Hand-checked cone boxes on REV 11 frames (data/rev11_pose, from prep_pose.py), for fine-tuning and testing ConeDet.

ConeDet's own boxes can't be the labels: it misses knocked-over cones (almost none in MIT, most of ours), so we review.
  python label_rev11.py propose   -> data/rev11_det/proposals.json + numbered sheets in data/rev11_det/sheets/
     Candidates are ConeDet at a low threshold plus saturated cone-coloured blobs below the horizon, deduplicated, and
     only cones at least MIN_H px tall: smaller ones can't be judged reliably by eye, eval_det scores from 6 px, and
     finetune_det never treats the far band where they sit as background.
  (a person looks at every sheet and writes labels/rev11_det_review.json:
     {key: {"keep": [ids], "colour": {id: c}, "add": [[u, v, c] or [x0, y0, x1, y1, c], ...]}}
   an added point is snapped to the cone around it; colours 0 blue, 1 yellow, 2 orange)
  python label_rev11.py far       -> data/rev11_det/far.json + sheets in data/rev11_det/far_sheets/: the candidates under
     MIN_H px (far cones near the horizon) at 3x, reviewed the same way as "far_keep": [ids]
  python label_rev11.py apply     -> labels/rev11_det.json {key: [[x0, y0, x1, y1, colour], ...]} at 640x352 + check sheets
Frames: N_TRAIN from 5/12, 5/2 and 4/9 before 1500 s; N_TEST from 4/9 after 1500 s (held out, see finetune_det.TEST).
"""
import json, sys
from pathlib import Path
import cv2, numpy as np, torch
from cone_det import ConeDet, decode
from cone_pose import HUE

BATCH = int(__import__('os').environ.get('BATCH', 1))       # BATCH=2: 150 more training frames, proposed by the fine-tuned model
SRC, MODEL = Path('data/rev11_pose'), 'models/cone_det.pt' if BATCH == 1 else 'models/cone_det_rev11.pt'
WORK, OUT, REVIEW = (Path('data/rev11_det'), Path('labels/rev11_det.json'), Path('labels/rev11_det_review.json')) if BATCH == 1 else \
    (Path(f'data/rev11_det{BATCH}'), Path(f'labels/rev11_det{BATCH}.json'), Path(f'labels/rev11_det{BATCH}_review.json'))
N_TRAIN, N_TEST, TOP, CAR, MIN_H, FAR_ROWS = 120, 80, 80, (179, 448, 218), 6, (90, 180)       # TOP: no cone above this row; CAR as in live.py
TEST = lambda k: k.startswith('apr9_') and int(k[5:]) >= 1500
COL = [(255, 120, 0), (0, 220, 255), (0, 140, 255)]           # bgr for drawing


def frames():
    keys = sorted(json.load(open(SRC / 'labels.json'))); rng = np.random.default_rng(0)
    test, train = [k for k in keys if TEST(k)], [k for k in keys if not TEST(k)]
    first = sorted(rng.choice(train, N_TRAIN, replace=False)) + sorted(rng.choice(test, N_TEST, replace=False))
    if BATCH == 1: return first
    rest = [k for k in train if k not in first]
    return sorted(np.random.default_rng(BATCH).choice(rest, 150, replace=False))


def hue_mask(hsv, c):
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in HUE[c]: m |= cv2.inRange(hsv, (lo, 90, 60), (hi, 255, 255))
    return m


def on_car(b): u = (b[0] + b[2]) / 2; return CAR[0] < u < CAR[1] and b[3] > CAR[2]


def blobs(im, min_area=6):
    """Saturated cone-coloured blobs below TOP -> [x0, y0, x1, y1, c]; paint lines (long and thin) left out."""
    hsv, out = cv2.cvtColor(im, cv2.COLOR_RGB2HSV), []
    for c in range(3):
        m = hue_mask(hsv, c); m[:TOP] = 0
        n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
        for x, y, w, h, a in st[1:]:
            if a >= min_area and max(w, h) <= 4 * min(w, h) and h <= 80: out.append([x - 1, y - 1, x + w + 1, y + h + 1, c])
    return out


def inside(b, q, pad=.2):
    """Centre of box b inside box q grown by pad on each side."""
    u, v, w, h = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, q[2] - q[0], q[3] - q[1]
    return q[0] - pad * w <= u <= q[2] + pad * w and q[1] - pad * h <= v <= q[3] + pad * h


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def snap(im, u, v, c):
    """A cone of colour c at about (u, v) -> its box: the blob of that colour nearest the point, within 25 px."""
    x0, y0 = max(0, int(u) - 25), max(0, int(v) - 25)
    hsv = cv2.cvtColor(np.ascontiguousarray(im[y0:int(v) + 26, x0:int(u) + 26]), cv2.COLOR_RGB2HSV)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(hue_mask(hsv, c), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    if n < 2: return [u - 3, v - 3, u + 3, v + 3, c]
    ys, xs = np.nonzero(lab); d = np.hypot(xs + x0 - u, ys + y0 - v); k = lab[ys[d.argmin()], xs[d.argmin()]]
    x, y, w, h, _ = st[k]
    return [x0 + x - 1, y0 + y - 1, x0 + x + w + 1, y0 + y + h + 1, c]


def sheets(boxes, name, numbered):
    """8 frames a sheet, ground band at 1.5x with ticks every 50 px (in 640x352 pixels) for pointing at cones."""
    d = WORK / name; d.mkdir(parents=True, exist_ok=True); keys = sorted(boxes)
    for s in range(0, len(keys), 8):
        tiles = []
        for k in keys[s:s + 8]:
            im = cv2.resize(cv2.imread(str(SRC / f'{k}.jpg'))[TOP:], None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
            for g in range(50, 640, 50):
                cv2.line(im, (int(g * 1.5), 0), (int(g * 1.5), 6), (255, 255, 255), 1); cv2.putText(im, str(g), (int(g * 1.5) - 9, 16), 0, .35, (255, 255, 255), 1)
            for g in range(100, 352, 50):
                y = int((g - TOP) * 1.5); cv2.line(im, (0, y), (6, y), (255, 255, 255), 1); cv2.putText(im, str(g), (8, y + 4), 0, .35, (255, 255, 255), 1)
            for i, (x0, y0, x1, y1, c) in enumerate(boxes[k]):
                p0, p1 = (int(x0 * 1.5), int((y0 - TOP) * 1.5)), (int(x1 * 1.5), int((y1 - TOP) * 1.5))
                cv2.rectangle(im, p0, p1, COL[int(c)], 1)
                if numbered: cv2.putText(im, str(i), (p1[0] + 2, p0[1] + 10), 0, .5, (255, 0, 255), 2)
            cv2.putText(im, k, (430, 395), 0, .6, (255, 255, 255), 2); tiles.append(im)
        while len(tiles) % 2: tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack([tiles[i], np.full((tiles[0].shape[0], 6, 3), 255, np.uint8), tiles[i + 1]]) for i in range(0, len(tiles), 2)])
        cv2.imwrite(str(d / f'{s // 8:02d}.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


@torch.no_grad()
def propose():
    m = ConeDet(); m.load_state_dict(torch.load(MODEL, map_location='cpu'), strict=False); m.cuda().eval()
    out = {}
    for k in frames():
        im = cv2.imread(str(SRC / f'{k}.jpg'))[:, :, ::-1].copy()
        d = decode(*m(torch.tensor(im, dtype=torch.float32, device='cuda').permute(2, 0, 1)[None])[:3], thresh=0.15)[0].cpu().numpy()
        bl = sorted(blobs(im), key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
        cand = [list(r[[0, 1, 2, 3, 5]]) for r in d[np.argsort(-d[:, 4])]] + bl
        keep = []
        for b in cand:                                         # one candidate per cone: stripes split a cone into blobs
            if b[3] - b[1] >= MIN_H and not on_car(b) and all(iou(b, q) < .3 and not inside(b, q) and not inside(q, b) for q in keep): keep.append([round(float(v), 1) for v in b])
        out[k] = keep
    WORK.mkdir(exist_ok=True); json.dump(out, open(WORK / 'proposals.json', 'w'))
    sheets(out, 'sheets', True); print(len(out), 'frames,', sum(map(len, out.values())), 'proposals')


@torch.no_grad()
def far():
    """Candidates under MIN_H px, not on a cone already kept, shown at 3x on rows FAR_ROWS (two half-width strips a frame)."""
    m = ConeDet(); m.load_state_dict(torch.load(MODEL, map_location='cpu'), strict=False); m.cuda().eval()
    near, out = json.load(open(OUT)), {}
    for k in sorted(near):
        im = cv2.imread(str(SRC / f'{k}.jpg'))[:, :, ::-1].copy()
        d = decode(*m(torch.tensor(im, dtype=torch.float32, device='cuda').permute(2, 0, 1)[None])[:3], thresh=0.1 if BATCH == 1 else 0.45)[0].cpu().numpy()
        cand = [list(r[[0, 1, 2, 3, 5]]) for r in d[np.argsort(-d[:, 4])]] + blobs(im, min_area=2)
        keep = [b for b in near[k]]
        for b in cand:
            if b[3] - b[1] < MIN_H and FAR_ROWS[0] <= b[3] <= FAR_ROWS[1] and all(iou(b, q) < .3 and not inside(b, q) and not inside(q, b) for q in keep):
                keep.append([round(float(v), 1) for v in b])
        out[k] = keep[len(near[k]):]
    json.dump(out, open(WORK / 'far.json', 'w'))
    d = WORK / 'far_sheets'; d.mkdir(exist_ok=True); keys = [k for k in sorted(out) if out[k]]; S, (y0, y1) = 3, FAR_ROWS
    for s in range(0, len(keys), 6):
        rows = []
        for k in keys[s:s + 6]:
            im = cv2.imread(str(SRC / f'{k}.jpg'))[y0 - 6:y1 + 2]
            big = cv2.resize(im, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
            for x0, by0, x1, by1, c in near[k]:
                cv2.rectangle(big, (int(x0 * S), int((by0 - y0 + 6) * S)), (int(x1 * S), int((by1 - y0 + 6) * S)), (255, 255, 255), 1)
            for i, (x0, by0, x1, by1, c) in enumerate(out[k]):
                p0, p1 = (int(x0 * S) - 3, int((by0 - y0 + 6) * S) - 3), (int(x1 * S) + 3, int((by1 - y0 + 6) * S) + 3)
                cv2.rectangle(big, p0, p1, COL[int(c)], 1); cv2.putText(big, str(i), (p0[0], p1[1] + 14), 0, .5, (255, 0, 255), 2)
            for g in range(50, 640, 50): cv2.putText(big, str(g), (g * S - 9, 12), 0, .4, (255, 255, 255), 1)
            h = big.shape[1] // 2
            strip = np.hstack([big[:, :h], np.full((big.shape[0], 6, 3), 255, np.uint8), big[:, h:]])
            cv2.putText(strip, k, (8, strip.shape[0] - 8), 0, .6, (255, 255, 255), 2)
            rows += [strip, np.full((6, strip.shape[1], 3), 255, np.uint8)]
        cv2.imwrite(str(d / f'{s // 6:02d}.jpg'), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(len(keys), 'frames with', sum(map(len, out.values())), 'far candidates')


def apply():
    prop, rev, out = json.load(open(WORK / 'proposals.json')), json.load(open(REVIEW)), {}
    for k, boxes in prop.items():
        r = rev.get(k, {}); im = cv2.imread(str(SRC / f'{k}.jpg'))[:, :, ::-1].copy()
        keep = [b[:4] + [int(r.get('colour', {}).get(str(i), b[4]))] for i, b in enumerate(boxes) if i in r.get('keep', [])]
        keep += [snap(im, *a) if len(a) == 3 else a for a in r.get('add', [])]
        fa = json.load(open(WORK / 'far.json')).get(k, []) if (WORK / 'far.json').exists() else []
        keep += [b for i, b in enumerate(fa) if i in r.get('far_keep', [])]
        out[k] = [[round(float(v), 1) for v in b[:4]] + [int(b[4])] for b in keep]
    json.dump(out, open(OUT, 'w'), indent=0); sheets(out, 'check', False)
    print(len(out), 'frames,', sum(map(len, out.values())), 'cones ->', OUT)


if __name__ == '__main__': {'propose': propose, 'far': far, 'apply': apply}[sys.argv[1]]()
