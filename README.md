# CIS 5810 Final Project (Group 45): FSAE cone perception + localization

Chinmay Govind, Jeffrey Moon.

This repo currently holds the **geometry + SLAM half** of the pipeline, tested on a **simulated** track
(no real data has gone through it yet):

| File | What it is |
|---|---|
| `geometry.py` | Pinhole camera on the car; flat-ground back-projection of a cone's base pixel to (x, y) in the car frame |
| `sim.py` | Synthetic trackdrive: blue/yellow cone layout, a driven lap, noisy odometry, and noisy detections (pixel noise, unknown chassis pitch, misses, colour flips, phantom cones) |
| `ekf_slam.py` | EKF-SLAM over cone landmarks; colour-gated Mahalanobis nearest-neighbour association |
| `run.py` | Experiments; prints tables and writes `results/slam_map.png` |
| `samples.py` | Sample gallery: a few frames, each as a camera image plus a top-down plot of predicted vs true cone positions (`results/samples.png`) |
| `real_samples.py` | 2D->3D on **real** images (FSOCO sample, 10 frames): per-frame horizon/camera-height calibration from the cones, flat-ground vs cone-size range (`results/real_samples.png`) |
| `fetch_fsoco_kaggle.py` | Downloads 5 labelled images per team from the [Kaggle copy of FSOCO](https://www.kaggle.com/datasets/krupalshah123/fsoco-training-data) (the full set is 31.6 GB) |
| `viz.py` | Frame-by-frame visualizer: camera view + top-down map, showing what SLAM did with every detection |
| `test_pipeline.py` | `python3 test_pipeline.py`: projection round trip + noiseless SLAM sanity check |
| `cone_pose.py` | Upright or knocked over, and which way the tip points, read off a cone mask (used for the MIT upright labels) |
| `prep_pose.py` | REV 11 GoPro frames (1 per second) + the detector's boxes -> `data/rev11_pose/` for labelling the pose head |
| `train_pose.py` | Trains ConeDet's pose head (upright / tip left / tip right / end on) with the rest frozen; prints held-out accuracy |
| `labels/rev11_pose.json` | 512 hand-labelled cone poses from crops of the 5/12, 5/2 and 4/9 runs |

Needs only `numpy` and `matplotlib`. Run `python3 run.py [--max-range 10]` (~1 min).

## Visualizer

```
python3 viz.py                     # interactive window: slider, space = play/pause, left/right = step
python3 viz.py --window 0          # whole track instead of following the car
python3 viz.py --save results/slam.mp4 --every 2
```

Left is the camera view: hollow circles are the true cones, filled dots are the detections, and each
dot's outline shows what SLAM did with it (green matched, orange new landmark, grey ambiguous, light
grey beyond max range). Right is the top-down map: true cones, mapped landmarks with 2-sigma ellipses,
true / EKF / odometry-only paths, and green lines joining each detection to the landmark it matched.
A pre-rendered run (2 laps, 10 m max range) is in `results/slam.mp4`.

## Results so far (simulation, seed 0)

Camera: 1280x720, f = 900 px, 1.0 m high, pitched 5 deg down. Detections carry 1.5 px noise.

**Exp 1: flat-ground range error.** Median / 90th-percentile position error by true range:

| Range (m) | pitch known | pitch +-1 deg unmodelled |
|---|---|---|
| 0-5 | 0.02 / 0.04 | 0.15 / 0.43 |
| 5-10 | 0.05 / 0.16 | 0.53 / 1.68 |
| 10-15 | 0.17 / 0.44 | 1.65 / 4.90 |
| 15-20 | 0.33 / 0.84 | 3.48 / 11.9 |
| 20-25 | 0.56 / 1.34 | 5.69 / 22.4 |

Pixel noise alone is fine out to ~15 m. An unknown 1 deg pitch wobble is the dominant error, about 10x
worse, because range from a flat-ground ray scales as (r^2 + h^2)/h per radian of angle error.
This is the case for PnP on cone keypoints, or for estimating pitch per frame.

**Exp 2: EKF-SLAM, 2 laps, max detection range swept.** 84 true cones; odometry has 5% speed noise and a
yaw-rate bias. Each row is the mean +- std over 10 noise seeds (`python3 run.py --sweep 6 8 10 12 15 --seeds 10`, ~5 min):

| Max range | Cones mapped | False landmarks | Map RMSE (m) | Pose RMSE, EKF (m) | Final position error, EKF (m) |
|---|---|---|---|---|---|
| 6 m | 38.2 +- 7.6 | 115 +- 22 | 0.60 +- 0.04 | 2.87 +- 0.70 | 5.76 +- 2.25 |
| 8 m | 56.6 +- 16.4 | 84 +- 29 | 0.60 +- 0.04 | 1.44 +- 0.37 | 2.27 +- 1.85 |
| **10 m** | **59.8 +- 10.7** | **70 +- 35** | 0.58 +- 0.05 | **1.26 +- 0.51** | **1.03 +- 1.07** |
| 12 m | 46.6 +- 9.5 | 96 +- 41 | 0.59 +- 0.03 | 1.48 +- 0.56 | 1.43 +- 1.83 |
| 15 m | 53.7 +- 15.7 | 110 +- 39 | 0.59 +- 0.03 | 1.55 +- 0.51 | 1.58 +- 1.88 |

Odometry alone, for comparison: pose RMSE 5.97 +- 0.49 m, final position error 13.10 +- 1.19 m.

SLAM cuts the end-of-run drift from about 13 m to about 1 m, and a 10 m cut-off is the best setting on
every metric. It still maps only ~71% of the cones and adds ~70 false landmarks, and the spread between
seeds is large. Both come from the pitch-induced range errors in Exp 1: re-observations miss the
association gate and get added as new cones. (An earlier single-seed version of this table claimed a
~5 cm final error; that was one lucky noise draw.)

**Exp 3: real images (FSOCO sample).** `data/` is git-ignored; get the 10-frame sample with
`curl -L -o data/fsoco_sample.zip "https://drive.usercontent.google.com/download?id=1l2k7q0KG7ejqquepgJBMeJkwueVutf5t&export=download&confirm=t" && unzip data/fsoco_sample.zip -d data/fsoco_sample`.
There's no 3D ground truth, so flat-ground range is compared against range from the cone's pixel height
(pitch-free). Fitting each frame's horizon from its own cones (base row vs. box height is a line whose
intercept is the horizon and whose slope is camera height / cone height) brings the two within ~0.5 m on
7 of 10 frames; assuming a level camera instead is off by 0.2-12.6 m (median 4.8 m). Fitted camera heights
are 0.6-1.0 m on the onboard frames. Failures: ff_00006 is not an onboard view, ff_00267 has a rolled camera,
and frames where most cones are far (ff_00258) have few pixels per cone. This is the per-frame pitch
estimation iteration, working on real data.

On a bigger, more varied set (`fetch_fsoco_kaggle.py`: 95 frames, 5 from each of 19 teams;
`python3 real_samples.py --dir data/fsoco_kaggle --n 8`), 87 frames had at least 3 usable cones.
Median flat-ground vs cone-size gap per frame: **0.52 m with the fitted horizon vs 6.51 m assuming a
level camera**; 47% vs 6% of frames under 0.5 m. Fitted camera height: median 0.90 m (IQR 0.70-1.04 m). Focal length is assumed (90 deg HFOV), so metric scale is approximate.

## Knocked-over cones (REV 11)
Most cones the car passes close to on 5/12 are lying on their side (77 % of 512 hand-labelled close-up crops across three
runs; nearly all of them on 5/12). The detector still finds them, but the horizon fit assumes upright 0.325 m cones, and the
SAM 3 training set has almost none (~2 %). ConeDet now has a pose head: upright, tip left, tip right, or end on, read at each
detection's centre. Only that head is trained (`train_pose.py`), so boxes, colours and every detection number are unchanged.
On 191 held-out cones (5/12 after 30 min, 4/9 after 20 min): upright vs knocked over 0.98 (box-shape rule w/h >= 0.9: 0.76;
always "knocked over": 0.85); all four poses 0.94; end on is the weak class (2 of 8).
Dropping knocked-over cones does not rescue the cone-size horizon fit on 5/12 (camera height 1.79 m with every box, 1.95 m
upright only, vs 1.67 m from self-calibration): 95 % of the close cones are down, so only far, few-pixel cones are left.
The REV 11 maps keep using self-calibration, which only uses where cones touch the ground.

## Next iterations
1. Estimate per-frame pitch (e.g. from the known cone spacing/track width, or an IMU) and re-run Exp 1 and 2.
2. Keep new landmarks tentative until they're seen 2-3 times, so phantom detections never enter the state.
3. Swap the simulated detections for the segmentation model's output on real recordings, against a tape-measured layout.
