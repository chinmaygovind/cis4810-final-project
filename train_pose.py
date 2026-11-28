"""Train ConeDet's pose head (upright / tip left / tip right / end on) with everything else frozen, so detection is unchanged.

Labels: labels/rev11_pose.json, cones hand-labelled from crops of our GoPro runs (images from prep_pose.py; most cones the
car passes on 5/12 are knocked over), plus upright cones from the MIT SAM 3 masks (cone_pose.pose). Later stretches of
5/12 and 4/9 are held out (split). Mirroring swaps tip left <-> tip right.
Run: python train_pose.py [epochs]   -> models/cone_det.pt, then prints held-out accuracy against the box-shape rule.
"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from cone_det import ConeDet, POSES, STRIDE, IN_W, IN_H
from cone_pose import pose as mask_pose

CKPT, HAND, MIT_N = 'models/cone_det.pt', 'labels/rev11_pose.json', 1500
SWAP = [0, 2, 1, 3]                                    # pose index after a mirror


def split(hand):
    """Held out: 5/12 after 30 min, 4/9 after 20 min (the upright cones are mostly in two stretches of 4/9)."""
    test = lambda o: (lambda run, t: (run == 'may12' and t >= 1800) or (run == 'apr9' and t >= 1200))(o['key'].split('_')[0], int(o['key'].split('_')[1]))
    return [o for o in hand if not test(o)], [o for o in hand if test(o)]


def mit_upright(n, seed=0):
    """Upright cones (>= 10 px tall at 640x352) read off MIT SAM 3 masks: rows (jpg path, box, 0)."""
    lab = json.load(open('data/mit_det/train.json')); rng = np.random.default_rng(seed); out = []
    for k in rng.permutation(sorted(lab)):
        f = Path(f'data/mit_derived/train/multicolor_ground_truth/{k}.npy')
        if not f.exists(): continue
        m = np.load(f); sx, sy = IN_W / m.shape[2], IN_H / m.shape[1]
        for ch in range(3):
            L, _ = ndimage.label(m[ch] > 0)
            for i, s in enumerate(ndimage.find_objects(L)):
                r = mask_pose(L[s] == i + 1, min_h=10 / sy)
                if r is not None and r[1] is not None and not r[0]:
                    out.append((f'data/mit_det/train/{k}.jpg', [s[1].start * sx, s[0].start * sy, s[1].stop * sx, s[0].stop * sy], 0))
        if len(out) >= n: return out[:n]
    return out


def batches(rows, bs, aug, rng):
    """rows (jpg, box, pose) grouped per image -> (images, [(b, iy, ix, pose)])."""
    by = {}
    for p, b, y in rows: by.setdefault(p, []).append((b, y))
    keys = list(by); rng.shuffle(keys) if aug else None
    for i in range(0, len(keys), bs):
        ims, tg = [], []
        for j, p in enumerate(keys[i:i + bs]):
            im = np.asarray(Image.open(p), np.float32); flip = aug and rng.random() < .5
            if flip: im = im[:, ::-1]
            if aug: im = (im * rng.uniform(.75, 1.25) + rng.uniform(-20, 20)).clip(0, 255)
            ims.append(torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1))
            for (x0, y0, x1, y1), y in by[p]:
                cx = (IN_W - (x0 + x1) / 2) if flip else (x0 + x1) / 2
                tg.append((j, min(int((y0 + y1) / 2 / STRIDE), IN_H // STRIDE - 1), min(int(cx / STRIDE), IN_W // STRIDE - 1), SWAP[y] if flip else y))
        yield torch.stack(ims), tg


def logits(m, im):
    with torch.no_grad(), torch.autocast('cuda', torch.float16):
        c1 = m.l1(m.stem(im)); c2 = m.l2(c1); c3 = m.l3(c2)
        p = m.lat[2](c3); p = m.lat[1](c2) + F.interpolate(p, scale_factor=2, mode='nearest')
        p = m.smooth(m.lat[0](c1) + F.interpolate(p, scale_factor=2, mode='nearest'))
    return m.pose(p.float())


def predict(m, rows):
    pred, y = [], []
    for im, tg in batches(rows, 16, False, None):
        q = logits(m, im.cuda())
        pred += [q[j, :, iy, ix].argmax().item() for j, iy, ix, _ in tg]; y += [t for *_, t in tg]
    return np.array(pred), np.array(y)


if __name__ == '__main__':
    epochs, rng = int(sys.argv[1]) if len(sys.argv) > 1 else 40, np.random.default_rng(0)
    hand = json.load(open(HAND)); tr, te = split(hand)
    row = lambda o: (f'data/rev11_pose/{o["key"]}.jpg', o['box'], o['pose'])
    train = [row(o) for o in tr] + mit_upright(MIT_N); test = [row(o) for o in te]
    m = ConeDet(); m.load_state_dict(torch.load(CKPT, map_location='cpu'), strict=False); m.cuda().eval()
    frozen = {k: v.clone() for k, v in m.state_dict().items() if not k.startswith('pose.')}
    for n, p in m.named_parameters(): p.requires_grad = n.startswith('pose.')
    cnt = np.bincount([y for _, _, y in train] + [SWAP[y] for _, _, y in train], minlength=len(POSES))
    w = torch.tensor(cnt.sum() / np.maximum(cnt, 1) / len(POSES), dtype=torch.float32, device='cuda')
    opt = torch.optim.AdamW(m.pose.parameters(), 2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        tot = 0
        for im, tg in batches(train, 16, True, rng):
            q = logits(m, im.cuda()); j, iy, ix, y = (torch.tensor(a, device='cuda') for a in zip(*tg))
            loss = F.cross_entropy(q[j, :, iy, ix], y, weight=w)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        sched.step()
        if (ep + 1) % 10 == 0: print(f'epoch {ep + 1} loss {tot:.2f}', flush=True)
    assert all(torch.equal(v, m.state_dict()[k]) for k, v in frozen.items())   # detection weights untouched
    torch.save(m.state_dict(), CKPT)
    pred, y = predict(m, test)
    boxes = np.array([o['box'] for o in te]); rule = np.where((boxes[:, 2] - boxes[:, 0]) / (boxes[:, 3] - boxes[:, 1]) >= .9, 1, 0)
    tip = lambda a: (a > 0).astype(int)
    print(f'held out: {len(y)} cones (5/12 after 30 min, 4/9 after 20 min), {tip(y).mean():.0%} knocked over')
    print(f'  upright vs knocked over: pose head {(tip(pred) == tip(y)).mean():.2f}, box shape rule {(rule == tip(y)).mean():.2f}, always "knocked over" {tip(y).mean():.2f}')
    print(f'  all 4 poses: {(pred == y).mean():.2f}')
    C = np.zeros((4, 4), int); np.add.at(C, (y, pred), 1); print('  confusion (row = label):', *POSES, sep='\n    '); print(C)
