"""Train ConeDet on data/mit_det (from prep_mit.py). Run: python train_det.py [epochs]"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
from cone_det import ConeDet, focal, targets

ROOT, CKPT = Path('data/mit_det'), 'models/cone_det.pt'
JEFF = '../driverless-perception/model_ckpt/binary/resnet18_unet/model-28000.pth'


class MIT(torch.utils.data.Dataset):
    def __init__(self, split, aug):
        self.split, self.aug = split, aug
        self.labels = json.load(open(ROOT / f'{split}.json')); self.keys = sorted(self.labels)

    def __len__(self): return len(self.keys)

    def __getitem__(self, i):
        k = self.keys[i]
        im = np.asarray(Image.open(ROOT / self.split / f'{k}.jpg'), np.float32)
        b = np.array(self.labels[k], np.float32).reshape(-1, 5)
        if self.aug:
            if np.random.rand() < .5:                                        # mirror (colours unchanged)
                im = im[:, ::-1]; b[:, [0, 2]] = im.shape[1] - b[:, [2, 0]]
            z = np.random.uniform(1, 1.6)                                    # zoom in: crop + resize back
            if z > 1.05:
                h, w = int(im.shape[0] / z), int(im.shape[1] / z)
                y0, x0 = np.random.randint(0, im.shape[0] - h + 1), np.random.randint(0, im.shape[1] - w + 1)
                im = np.asarray(Image.fromarray(im[y0:y0 + h, x0:x0 + w].astype(np.uint8)).resize((640, 352), Image.BILINEAR), np.float32)
                b[:, [0, 2]] = (b[:, [0, 2]] - x0) * 640 / w; b[:, [1, 3]] = (b[:, [1, 3]] - y0) * 352 / h
                b[:, [0, 2]] = b[:, [0, 2]].clip(0, 640); b[:, [1, 3]] = b[:, [1, 3]].clip(0, 352)
                b = b[(b[:, 2] - b[:, 0] > 2) & (b[:, 3] - b[:, 1] > 4)]
            im = (im * np.random.uniform(.7, 1.3) + np.random.uniform(-25, 25)).clip(0, 255)   # brightness / contrast, no hue
        hm, wh, off, mask = targets(torch.from_numpy(b))
        return torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1), hm, wh, off, mask


if __name__ == '__main__':
    epochs, dev = int(sys.argv[1]) if len(sys.argv) > 1 else 12, torch.device('cuda')
    Path('models').mkdir(exist_ok=True)
    dl = torch.utils.data.DataLoader(MIT('train', True), batch_size=16, shuffle=True, num_workers=8, drop_last=True, persistent_workers=True)
    m = ConeDet(); m.load_jeffrey_encoder(JEFF); m.to(dev).train()
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * len(dl), pct_start=.1)
    scaler = torch.amp.GradScaler()
    for ep in range(epochs):
        t0, tot = time.time(), 0
        for im, hm, wh, off, mask in dl:
            im, hm, wh, off, mask = (x.to(dev, non_blocking=True) for x in (im, hm, wh, off, mask))
            with torch.autocast('cuda', torch.float16):
                p_hm, p_wh, p_off = m(im)
            p_hm, p_wh, p_off = p_hm.float(), p_wh.float(), p_off.float()
            n = mask.sum().clamp(min=1)
            loss = focal(p_hm, hm) + 0.1 * ((p_wh - wh).abs() * mask[:, None]).sum() / n + ((p_off - off).abs() * mask[:, None]).sum() / n
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        print(f'epoch {ep + 1}/{epochs} loss {tot / len(dl):.3f} {time.time() - t0:.0f}s', flush=True)
        torch.save(m.state_dict(), CKPT)
