"""Fine-tune ConeDet on REV 11 frames (label_rev11.py) mixed with the MIT set, so it learns our GoPro without forgetting MIT.

Starts from models/cone_det.pt and adds the augmentations our camera needs and train_det.py lacks: zoom out (far cones
smaller than any MIT cone), motion blur and a small hue shift. The teacher misses cones only a few pixels tall, so on
REV 11 frames the band above row FAR (where those sit) teaches only from labelled cones, never from empty background.
The 4/9 run from 1500 s on is held out (TEST).
Run: python finetune_det.py [epochs [repeat [ckpt]]]   -> models/cone_det_rev11.pt (then python train_pose.py, which refits the pose head)
     python finetune_det.py eval [_ _ ckpt]   -> old vs new on the held-out REV 11 frames and the MIT test set, at live.py's 0.4
"""
import json, sys, time
from pathlib import Path
import cv2, numpy as np, torch
from cone_det import ConeDet, targets, STRIDE
from train_det import MIT

SRC, INIT = Path('data/rev11_pose'), 'models/cone_det.pt'
CKPT = sys.argv[3] if len(sys.argv) > 3 else 'models/cone_det_rev11.pt'
LAB = [f for f in ('labels/rev11_det.json', 'labels/rev11_det2.json') if Path(f).exists()]
load_labels = lambda: {k: v for f in LAB for k, v in json.load(open(f)).items()}
FAR = int(__import__("os").environ.get("FAR", 140))    # rows above this hold most cones under 6 px tall; FAR=0 teaches background there too
TEST = lambda k: k.startswith('apr9_') and int(k[5:]) >= 1500


class REV11(torch.utils.data.Dataset):
    def __init__(self, keys, labels): self.keys, self.labels = keys, labels

    def __len__(self): return len(self.keys)

    def __getitem__(self, i):
        k = self.keys[i]
        im = cv2.imread(str(SRC / f'{k}.jpg'))[:, :, ::-1]
        b = np.array(self.labels[k], np.float32).reshape(-1, 5)
        if np.random.rand() < .5: im = im[:, ::-1]; b[:, [0, 2]] = 640 - b[:, [2, 0]]
        far, z = FAR, np.random.uniform(.6, 1.4)
        if abs(z - 1) > .05:                                 # zoom about a random point; out pads with grey
            cx, cy = np.random.uniform(0, 640), np.random.uniform(96, 260)
            M = np.float32([[z, 0, cx * (1 - z)], [0, z, cy * (1 - z)]])
            im = cv2.warpAffine(np.ascontiguousarray(im), M, (640, 352), borderValue=(114, 114, 114))
            b[:, :4] = b[:, :4] * z + np.tile(M[:, 2], 2); far = FAR * z + M[1, 2]
            b[:, [0, 2]] = b[:, [0, 2]].clip(0, 640); b[:, [1, 3]] = b[:, [1, 3]].clip(0, 352)
            b = b[(b[:, 2] - b[:, 0] > 1) & (b[:, 3] - b[:, 1] > 2)]
        if np.random.rand() < .3:
            n = np.random.randint(3, 8); kern = np.zeros((n, n), np.float32); kern[n // 2] = 1 / n
            im = cv2.filter2D(np.ascontiguousarray(im), -1, kern)
        hsv = cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2HSV); hsv[..., 0] = (hsv[..., 0].astype(int) + np.random.randint(-4, 5)) % 180
        im = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32)
        im = (im * np.random.uniform(.7, 1.3) + np.random.uniform(-25, 25)).clip(0, 255)
        hm, wh, off, mask = targets(torch.from_numpy(b))
        ign = torch.zeros_like(mask); ign[:max(0, int(far / STRIDE))] = 1
        return torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1), hm, wh, off, mask, ign


class MITIgn(MIT):
    def __getitem__(self, i): x = super().__getitem__(i); return *x, torch.zeros_like(x[-1])


def focal(pred, gt, ign):
    """cone_det.focal, with background in ign (H, W per image) left out."""
    p = pred.sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    l = -(pos * (1 - p) ** 2 * p.log() + (1 - pos) * (1 - ign[:, None]) * (1 - gt) ** 4 * p ** 2 * (1 - p).log())
    return l.sum() / pos.sum().clamp(min=1)


def evaluate():
    import eval_det as E
    labels = load_labels(); test = sorted(k for k in labels if TEST(k))
    rev = [(cv2.imread(str(SRC / f'{k}.jpg'))[:, :, ::-1].copy(), np.array(labels[k], float).reshape(-1, 5)) for k in test]
    mit = list(E.mit_test(step=4))
    for ck in (INIT, CKPT):
        m = E.load_new('cuda', ck)
        for name, data, min_h in (('REV 11 >= 6 px', rev, 6), ('REV 11 >= 3 px', rev, 3), ('MIT test', mit, 6)):
            E.MIN_H = min_h
            r = E.score([E.detect_new(m, im, 0.4) for im, _ in data], [g for _, g in data])
            print(f'{ck:26} {name:15} recall {r["recall"]:.3f} precision {r["precision"]:.3f} colour {r["colour_acc"]:.3f} ({r["cones"]} cones)')


if __name__ == '__main__' and sys.argv[1:2] == ['eval']: evaluate()
elif __name__ == '__main__':
    epochs, rep, dev = int(sys.argv[1]) if len(sys.argv) > 1 else 6, int(sys.argv[2]) if len(sys.argv) > 2 else 3, torch.device('cuda')
    labels = load_labels(); keys = sorted(k for k in labels if not TEST(k))
    ds = torch.utils.data.ConcatDataset([MITIgn('train', True)] + [REV11(keys, labels)] * rep)   # rep 3: REV 11 ~ 1/20 of each epoch
    dl = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True, num_workers=6, drop_last=True, persistent_workers=True)
    m = ConeDet(); m.load_state_dict(torch.load(INIT, map_location='cpu')); m.to(dev).train()
    params = [p for n, p in m.named_parameters() if not n.startswith('pose.')]
    opt = torch.optim.AdamW(params, 3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=epochs * len(dl), pct_start=.1)
    scaler = torch.amp.GradScaler()
    print(len(keys), 'REV 11 training frames', flush=True)
    for ep in range(epochs):
        t0, tot = time.time(), 0
        for im, hm, wh, off, mask, ign in dl:
            im, hm, wh, off, mask, ign = (x.to(dev, non_blocking=True) for x in (im, hm, wh, off, mask, ign))
            with torch.autocast('cuda', torch.float16):
                p_hm, p_wh, p_off = m(im)[:3]
            p_hm, p_wh, p_off = p_hm.float(), p_wh.float(), p_off.float()
            n = mask.sum().clamp(min=1)
            loss = focal(p_hm, hm, ign) + 0.1 * ((p_wh - wh).abs() * mask[:, None]).sum() / n + ((p_off - off).abs() * mask[:, None]).sum() / n
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        print(f'epoch {ep + 1}/{epochs} loss {tot / len(dl):.3f} {time.time() - t0:.0f}s', flush=True)
        torch.save(m.state_dict(), CKPT)
