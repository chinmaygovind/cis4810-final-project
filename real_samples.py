"""2D->3D on real FSAE images (FSOCO sample: 10 frames from four teams' cars, hand-labelled cone boxes).

    python3 real_samples.py [--dir data/fsoco_sample/fsoco_sample] [--hfov 90] [--no-show]
    python3 real_samples.py --dir data/fsoco_kaggle --n 8      # YOLO-format FSOCO subset: plot 8 random
                                                              # frames, score every frame

These images come with no camera calibration, so each frame calibrates itself from the cones:

* Size ranging: a small FSAE cone is 0.325 m tall (large orange 0.505 m), so range = f * H / box_height.
  This does not depend on the camera's pitch or height.
* Flat ground: a cone's base row v sits (v - v_horizon) / f below the horizon, and on flat ground that
  angle is camera_height / range. Combining the two, v_bottom = v_horizon + (camera_height / H) * box_height,
  a straight line. Fitting it over the frame's cones gives the horizon row (= the pitch) and the camera height,
  with no focal length needed.

Left: the image with the labelled boxes and the fitted horizon (dashed).
Right: top-down, car at the bottom. Hollow = range from cone size, filled = flat-ground range using the fitted
horizon, line = disagreement. Red x = flat ground with the horizon assumed at the image centre (camera level),
i.e. what you get with the wrong pitch. The focal length comes from an assumed horizontal FOV (default 90 deg),
so metric scale is approximate; the two methods share it, so their disagreement is still meaningful.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent
COL = {"blue_cone": "tab:blue", "yellow_cone": "gold", "orange_cone": "darkorange",
       "large_orange_cone": "orangered", "unknown_cone": "0.5"}
HEIGHT = {"large_orange_cone": 0.505}  # everything else is a small cone
SMALL = 0.325


YOLO_NAMES = {0: "yellow_cone", 1: "blue_cone", 2: "orange_cone", 3: "large_orange_cone", 4: "unknown_cone"}


def load_yolo(txt_path, W, H):
    """YOLO labels: class cx cy w h, normalised to the full image."""
    boxes = []
    for line in Path(txt_path).read_text().split("\n"):
        if line.strip():
            c, cx, cy, w, h = line.split()[:5]
            cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
            boxes.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, YOLO_NAMES.get(int(c), "unknown_cone")))
    return boxes


def load(json_path):
    boxes = []
    for o in json.load(open(json_path))["objects"]:
        if o["geometryType"] != "rectangle":
            continue
        (x0, y0), (x1, y1) = o["points"]["exterior"]
        boxes.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), o["classTitle"]))
    return boxes


def content_box(im):
    """FSOCO pads photos with black borders (sometimes with a team watermark). Return the photo's (c0, r0, c1, r1)."""
    g = im[..., :3].mean(-1) if im.ndim == 3 else im
    g = g / (255.0 if g.max() > 1 else 1.0)
    cols = np.flatnonzero((g > 0.015).mean(0) > 0.3)
    rows = np.flatnonzero((g > 0.015).mean(1) > 0.3)
    return cols[0], rows[0], cols[-1] + 1, rows[-1] + 1


def fit_horizon(bottom, hpx, H):
    """Robust line fit v_bottom = v_h + (cam_h / H) * h_px  ->  (v_h, cam_h, inlier mask)."""
    x = hpx / H  # pixels per metre of cone height
    keep = np.ones(len(x), bool)
    for _ in range(3):  # refit after dropping gross outliers (occluded or mislabelled boxes)
        cam_h, v_h = np.polyfit(x[keep], bottom[keep], 1)
        res = np.abs(bottom - (v_h + cam_h * x))
        keep = res <= max(3 * np.median(res[keep]), 3.0)
    return v_h, cam_h, keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data/fsoco_sample/fsoco_sample"))
    ap.add_argument("--hfov", type=float, default=90.0, help="assumed horizontal field of view (deg)")
    ap.add_argument("--min-box", type=float, default=12, help="ignore boxes shorter than this (px)")
    ap.add_argument("--n", type=int, default=0, help="plot only n random frames (0 = all); every frame is still scored")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    d = Path(args.dir)
    imgs = sorted((d / "images").iterdir())
    yolo = (d / "labels").is_dir()
    if args.n:  # score everything, but plot a random subset of frames that could be calibrated
        rng = np.random.default_rng(args.seed)
        imgs = list(rng.permutation(imgs))
    summary = []
    rows_plotted = 0
    nplot = args.n or len(imgs)
    fig, axes = plt.subplots(nplot, 2, figsize=(15, 4.2 * nplot), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1.7, 1]))
    for p in imgs:
        im = plt.imread(p)
        c0, r0, c1, r1 = content_box(im)
        f = (c1 - c0) / 2 / np.tan(np.deg2rad(args.hfov) / 2)
        cx, cy = (c0 + c1) / 2, (r0 + r1) / 2
        boxes = (load_yolo(d / "labels" / f"{p.stem}.txt", im.shape[1], im.shape[0]) if yolo
                 else load(d / "bounding_boxes" / f"{p.name}.json"))
        plot = rows_plotted < nplot
        axi, axt = axes[rows_plotted] if plot else plt.subplots(1, 2)[1]
        axi.imshow(im)
        axi.set_xlim(c0, c1), axi.set_ylim(r1, r0)
        for x0, y0, x1, y1, c in boxes:
            axi.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=COL.get(c, "w"), lw=1.2))

        # usable for geometry: tall enough, not cut off by the image border
        b = np.array([(x0, y0, x1, y1, HEIGHT.get(c, SMALL)) for x0, y0, x1, y1, c in boxes
                      if y1 - y0 >= args.min_box and x0 > c0 + 1 and x1 < c1 - 2 and y1 < r1 - 2]).reshape(-1, 5)
        cols = [c for x0, y0, x1, y1, c in boxes if y1 - y0 >= args.min_box and x0 > c0 + 1 and x1 < c1 - 2 and y1 < r1 - 2]
        title = f"{p.name}: {len(boxes)} labelled cones"
        if len(b) < 3:
            summary.append((p.name, np.nan, np.nan, np.nan, np.nan))
            if plot and not args.n:
                axi.set_title(title + " (too few usable cones to calibrate)", fontsize=9)
                axt.axis("off")
                rows_plotted += 1
            else:
                axi.cla(), axt.cla()
            if not plot:
                plt.close(axi.figure)
            continue

        u = (b[:, 0] + b[:, 2]) / 2
        bottom, hpx, H = b[:, 3], b[:, 3] - b[:, 1], b[:, 4]
        v_h, cam_h, ok = fit_horizon(bottom, hpx, H)
        pitch = np.rad2deg(np.arctan((cy - v_h) / f))  # +ve = camera tilted down
        axi.axhline(v_h, color="w", ls="--", lw=1)
        axi.axhline(v_h, color="k", ls=(0, (4, 4)), lw=1)
        axi.scatter(u[~ok], bottom[~ok], marker="x", c="red", s=30)

        r_size = f * H / hpx                                  # pitch-free
        r_flat = np.where(bottom > v_h, f * cam_h / np.maximum(bottom - v_h, 1e-6), np.nan)
        r_lvl = np.where(bottom > cy, f * cam_h / np.maximum(bottom - cy, 1e-6), np.nan)  # pitch assumed 0
        lat = lambda r: -(u - cx) / f * r                     # left = +y

        for rr in (5, 10, 15, 20, 25):
            t = np.linspace(-np.pi / 2, np.pi / 2, 100)
            axt.plot(rr * np.sin(t), rr * np.cos(t), color="0.88", lw=0.6, zorder=0)
            axt.text(0.3, rr + 0.2, f"{rr} m", fontsize=7, color="0.5")
        for i in range(len(b)):
            c = COL.get(cols[i], "0.5")
            axt.scatter(-lat(r_size)[i], r_size[i], s=60, facecolors="none", edgecolors=c, lw=1.3)
            if np.isfinite(r_flat[i]):
                axt.plot([-lat(r_size)[i], -lat(r_flat)[i]], [r_size[i], r_flat[i]], color="0.4", lw=0.8)
                axt.scatter(-lat(r_flat)[i], r_flat[i], s=20, c=c, edgecolors="k", lw=0.4, zorder=3)
            if np.isfinite(r_lvl[i]) and r_lvl[i] < 40:
                axt.scatter(-lat(r_lvl)[i], r_lvl[i], s=18, c="red", marker="x", lw=1)
        axt.add_patch(plt.Polygon([[0, 0.8], [-0.5, -0.6], [0.5, -0.6]], fc="k"))
        axt.set_xlim(-14, 14), axt.set_ylim(-1.5, 28), axt.set_aspect("equal")
        axt.set_xlabel("right (m)"), axt.set_ylabel("forward (m)")

        m = ok & np.isfinite(r_flat)
        err = np.abs(r_flat - r_size)[m]
        lvl = np.abs(r_lvl - r_size)[ok & np.isfinite(r_lvl)]
        summary.append((p.name, pitch, cam_h, np.median(err), np.median(lvl) if len(lvl) else np.nan))
        axi.set_title(f"{title}; fitted horizon -> pitch {pitch:+.1f} deg, camera height {cam_h:.2f} m"
                      f" ({int((~ok).sum())} outliers marked x)", fontsize=9)
        axt.set_title(f"flat-ground vs cone-size range: median gap {np.median(err):.2f} m "
                      f"(level-camera guess: {summary[-1][4]:.2f} m)", fontsize=9)
        axi.set_xticks([]), axi.set_yticks([])
        if plot:
            rows_plotted += 1
        else:
            plt.close(axi.figure)

    for axi, axt in axes[rows_plotted:]:
        axi.axis("off"), axt.axis("off")
    fig.tight_layout()
    out = ROOT / "results" / ("real_samples.png" if d.name == "fsoco_sample" else f"real_samples_{d.name}.png")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=80)
    print(f"{'image':<18}{'pitch':>8}{'cam h':>8}{'gap, fitted':>13}{'gap, level':>12}")
    if len(summary) <= 30:
        for n, pt, ch, e, el in summary:
            print(f"{n:<18}{pt:>+7.1f}°{ch:>7.2f}m{e:>12.2f}m{el:>11.2f}m")
    a = np.array([s[1:] for s in summary], float)
    ok = np.isfinite(a[:, 2])
    fit, lvl = a[ok, 2], a[ok, 3]
    print(f"\n{ok.sum()}/{len(a)} frames had >= 3 usable cones and were calibrated.")
    print(f"flat-ground vs cone-size gap, median over frames: fitted horizon {np.median(fit):.2f} m, "
          f"level camera {np.nanmedian(lvl):.2f} m")
    print(f"frames with median gap < 0.5 m: fitted {np.mean(fit < 0.5):.0%}, level {np.mean(lvl[np.isfinite(lvl)] < 0.5):.0%}")
    print(f"fitted camera height: median {np.median(a[ok, 1]):.2f} m (IQR {np.percentile(a[ok, 1], 25):.2f}-{np.percentile(a[ok, 1], 75):.2f} m)")
    print(f"wrote {out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
