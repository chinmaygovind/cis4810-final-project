"""Direct cone detector: ResNet18 (Jeffrey's encoder, layers 1-3) + FPN-lite + CenterNet heads.

One forward pass gives, at 1/4 resolution, a centre heatmap per colour (0 blue, 1 yellow, 2 orange),
the box size, a sub-cell offset, and the cone's pose (POSES: upright, or knocked over with its tip pointing left / right in
the image, or lying end-on toward / away from the camera; trained in train_pose.py). No binary mask, no connected components, no colour rule.
Input is a raw 0-255 RGB float tensor (what Jeffrey's encoder was trained on).
"""
import torch, torch.nn as nn, torch.nn.functional as F, torchvision

IN_H, IN_W, STRIDE, NC = 352, 640, 4, 3
POSES = ('upright', 'tip left', 'tip right', 'end on')


class ConeDet(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        r = torchvision.models.resnet18()
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.l1, self.l2, self.l3 = r.layer1, r.layer2, r.layer3            # strides 4, 8, 16 (layer4 dropped)
        self.lat = nn.ModuleList([nn.Conv2d(c, ch, 1) for c in (64, 128, 256)])
        self.smooth = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU())
        head = lambda k: nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(), nn.Conv2d(ch, k, 1))
        self.hm, self.wh, self.off, self.pose = head(NC), head(2), head(2), head(len(POSES))
        self.hm[-1].bias.data.fill_(-2.19)                                   # prior p=0.1, standard CenterNet init

    def load_jeffrey_encoder(self, ckpt):
        sd = torch.load(ckpt, map_location='cpu', weights_only=False)
        sd = sd.get('encoder_state_dict', sd)
        sd = {k.split('backbone.', 1)[1]: v for k, v in sd.items() if 'backbone.' in k}
        r = torchvision.models.resnet18()
        assert all(k.startswith('fc.') for k in r.load_state_dict(sd, strict=False).missing_keys)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.l1, self.l2, self.l3 = r.layer1, r.layer2, r.layer3

    def forward(self, x):
        c1 = self.l1(self.stem(x)); c2 = self.l2(c1); c3 = self.l3(c2)
        p = self.lat[2](c3)
        p = self.lat[1](c2) + F.interpolate(p, scale_factor=2, mode='nearest')
        p = self.smooth(self.lat[0](c1) + F.interpolate(p, scale_factor=2, mode='nearest'))
        return self.hm(p), self.wh(p), self.off(p), self.pose(p)


@torch.no_grad()
def decode(hm, wh, off, pose=None, thresh=0.3, k=100):
    """Heatmap peaks -> list (per image) of (N, 6) [x0, y0, x1, y1, score, colour] in input pixels,
    or with `pose` (N, 8): + [P(knocked over), pose index into POSES]."""
    hm = hm.sigmoid()
    peaks = hm * (F.max_pool2d(hm, 3, 1, 1) == hm)
    B, C, H, W = hm.shape
    s, idx = peaks.view(B, -1).topk(k)
    c, yx = idx // (H * W), idx % (H * W)
    ys, xs = yx // W, yx % W
    out = []
    for b in range(B):
        m = s[b] > thresh
        y, x = ys[b][m], xs[b][m]
        w, h = wh[b, 0, y, x], wh[b, 1, y, x]
        cx, cy = (x + off[b, 0, y, x]) * STRIDE, (y + off[b, 1, y, x]) * STRIDE
        cols = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, s[b][m], c[b][m].float()]
        if pose is not None: q = pose[b, :, y, x].T.softmax(1); cols += [1 - q[:, 0], q.argmax(1).float()]
        out.append(torch.stack(cols, 1))
    return out


def focal(pred, gt):
    """CenterNet focal loss on gaussian-splatted targets."""
    p = pred.sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    l = -(pos * (1 - p) ** 2 * p.log() + (1 - pos) * (1 - gt) ** 4 * p ** 2 * (1 - p).log())
    return l.sum() / pos.sum().clamp(min=1)


def targets(boxes, H=IN_H // STRIDE, W=IN_W // STRIDE):
    """(N, 5) [x0, y0, x1, y1, colour] in input pixels -> heatmap (NC,H,W), wh (2,H,W), off (2,H,W), mask (H,W)."""
    hm, wh, off, mask = torch.zeros(NC, H, W), torch.zeros(2, H, W), torch.zeros(2, H, W), torch.zeros(H, W)
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    for x0, y0, x1, y1, c in boxes.tolist():
        cx, cy, w, h = (x0 + x1) / 2 / STRIDE, (y0 + y1) / 2 / STRIDE, x1 - x0, y1 - y0
        ix, iy = min(int(cx), W - 1), min(int(cy), H - 1)
        sig = max(w, h) / STRIDE / 6 + 0.5                                   # gaussian ~ object size
        hm[int(c)] = torch.maximum(hm[int(c)], torch.exp(-((xx - ix) ** 2 + (yy - iy) ** 2) / (2 * sig ** 2)))
        wh[:, iy, ix] = torch.tensor([w, h]); off[:, iy, ix] = torch.tensor([cx - ix, cy - iy]); mask[iy, ix] = 1
    return hm, wh, off, mask


if __name__ == '__main__':                                                   # self-check: targets -> decode round trip
    b = torch.tensor([[100., 200., 120., 240., 1], [400., 100., 430., 160., 0]])
    hm, wh, off, _ = targets(b)
    logit = torch.logit(hm.clamp(1e-4, 1 - 1e-4))[None]
    d = decode(logit, wh[None], off[None])[0]
    d = d[d[:, 5].argsort(descending=True)]
    assert torch.allclose(d[:, :4], b[:, :4], atol=1e-3) and d[:, 5].tolist() == [1, 0], d
    m = ConeDet(); y = m(torch.zeros(1, 3, IN_H, IN_W))
    assert y[0].shape == (1, NC, IN_H // STRIDE, IN_W // STRIDE) and y[3].shape[1] == len(POSES)
    assert decode(*y)[0].shape[1] == 8
    print('ok')
