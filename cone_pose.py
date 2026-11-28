"""Is a cone upright or knocked over, and which way does its tip point? Read off a mask of the cone (SAM 3 blob, or the
colour mask below), used to label the detector's pose head (train_pose.py).
The mask's long axis is the cone's axis; the base is the wider end, so the tip is the narrow one.
Upright = tip within 35 deg of straight up. A round, wide blob is a cone lying end-on (pointing at or away from the camera).
"""
import cv2, numpy as np

HUE = {0: [(95, 130)], 1: [(18, 36)], 2: [(0, 17), (168, 180)]}    # opencv hue ranges: blue, yellow, orange


def pose(m, min_h=8):
    """m: bool mask of one cone -> (tipped, angle) with angle the image direction base -> tip in radians (0 = right,
    pi/2 = up; None when lying end-on), or None when the blob is too small or too ambiguous to say."""
    ys, xs = np.nonzero(m)
    if len(ys) < 30 or np.ptp(ys) + 1 < min_h: return None
    x, y = xs - xs.mean(), -(ys - ys.mean())                    # y up
    C = np.cov(np.stack([x, y])); ev, V = np.linalg.eigh(C)
    elong = np.sqrt(ev[1] / max(ev[0], 1e-9))
    a = V[:, 1]                                                # long axis, sign unknown
    s = x * a[0] + y * a[1]; p = -x * a[1] + y * a[0]
    lo, hi = s < np.quantile(s, .25), s > np.quantile(s, .75)
    if p[lo].std() < p[hi].std(): a = -a                       # the wide end is the base; the tip is the other end
    ang = np.arctan2(a[1], a[0])
    if elong < 1.25: return (True, None) if (np.ptp(xs) + 1) > 1.1 * (np.ptp(ys) + 1) else None   # round blob: end-on if wide, else unsure
    up = abs(ang - np.pi / 2) < np.radians(35)
    return (not up, ang)


def colour_mask(im, box, colour, pad=.2):
    """im (H, W, 3) rgb uint8, box [x0, y0, x1, y1] in its pixels, colour 0/1/2 -> the cone's mask in the padded box crop
    (largest saturated blob of the cone's hue, stripes bridged by its convex hull), or None."""
    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0
    X0, Y0, X1, Y1 = int(max(0, x0 - pad * w)), int(max(0, y0 - pad * h)), int(min(im.shape[1], x1 + pad * w)), int(min(im.shape[0], y1 + pad * h))
    if X1 - X0 < 4 or Y1 - Y0 < 4: return None
    hsv = cv2.cvtColor(np.ascontiguousarray(im[Y0:Y1, X0:X1]), cv2.COLOR_RGB2HSV)
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in HUE[int(colour)]: m |= cv2.inRange(hsv, (lo, 90, 60), (hi, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2: return None
    k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    if st[k, cv2.CC_STAT_AREA] < 30: return None
    hull = cv2.convexHull(np.argwhere(lab == k)[:, ::-1].astype(np.int32))
    out = np.zeros_like(m); cv2.fillConvexPoly(out, hull, 1); return out.astype(bool)


if __name__ == '__main__':
    yy, xx = np.mgrid[:60, :60]
    upright = (yy > 10) & (yy < 50) & (np.abs(xx - 30) < (yy - 10) * .35 + 1)       # apex at top, base at bottom
    t, a = pose(upright); assert not t and abs(a - np.pi / 2) < .2, (t, a)
    left = upright.T                                                                  # apex at left
    t, a = pose(left); assert t and abs(abs(a) - np.pi) < .2, (t, a)
    right = left[:, ::-1]; t, a = pose(right); assert t and abs(a) < .2, (t, a)
    print('ok')
