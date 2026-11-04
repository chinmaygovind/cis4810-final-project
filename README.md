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
| `viz.py` | Frame-by-frame visualizer: camera view + top-down map, showing what SLAM did with every detection |
| `test_pipeline.py` | `python3 test_pipeline.py`: projection round trip + noiseless SLAM sanity check |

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

**Exp 2: EKF-SLAM, 2 laps, max detection range swept** (84 true cones; odometry has 5% speed noise and a yaw-rate bias):

| Max range | Cones mapped | False landmarks | Map RMSE | Pose RMSE (EKF / odometry only) | Final position error (EKF / odometry only) |
|---|---|---|---|---|---|
| 6 m | 31 | 129 | 0.59 m | 3.18 / 5.95 m | 6.45 / 12.97 m |
| 8 m | 42 | 132 | 0.61 m | 1.87 / 5.95 m | 2.36 / 12.97 m |
| **10 m** | **46** | **48** | 0.61 m | **0.92** / 5.95 m | 0.05 / 12.97 m |
| 12 m | 49 | 52 | 0.62 m | 1.08 / 5.95 m | 0.03 / 12.97 m |
| 15 m | 41 | 72 | 0.58 m | 1.32 / 5.95 m | 0.04 / 12.97 m |

SLAM removes the odometry drift (13 m to ~5 cm after two laps), but at most ~58% of the cones end up mapped
and there are many false landmarks. That comes from the pitch-induced range errors in Exp 1:
re-observations miss the association gate and get added as new cones.

## Next iterations
1. Estimate per-frame pitch (e.g. from the known cone spacing/track width, or an IMU) and re-run Exp 1 and 2.
2. Keep new landmarks tentative until they're seen 2-3 times, so phantom detections never enter the state.
3. Swap the simulated detections for the segmentation model's output on real recordings, against a tape-measured layout.
