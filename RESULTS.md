# Results (CIS 5810 Group 45)

All numbers are reproducible from this repo. The command for each table is under its heading.
Errors are in metres unless marked otherwise.
APE = absolute position RMSE; RPE = position-drift RMSE per 10 m driven (translation only, `evo`).

## 1. Detection: ConeDet vs baseline (MIT test set)
`python eval_det.py`

| Model | Recall | Colour accuracy | Latency |
|---|---|---|---|
| Baseline (segmentation + blobs + colour rule) | 0.75 | 0.78 | 16 ms |
| **ConeDet** (ResNet-18 + FPN-lite + CenterNet) | **0.93** | **0.95** | **7 ms** |

## 2. 2D -> 3D: flat-ground ranging with a per-frame horizon fit
`python real_samples.py --dir data/fsoco_kaggle --n 8`

Real FSOCO frames: 87 usable frames from 19 teams. The error is the flat-ground vs cone-size range gap.

| Horizon | Median gap per frame | Frames under 0.5 m |
|---|---|---|
| Level camera assumed | 6.51 m | 6% |
| **Fitted per frame** | **0.52 m** | **47%** |

In simulation, an unmodelled 1 deg pitch error is about 10x worse than pixel noise past 5 m (README, Exp 1).

## 3. Cone maps on REV 11 (real car)
`python live.py may12`, `viz/make_data.py`, `rev11_map.py`

| Run | Metric | Before | After |
|---|---|---|---|
| June 9 skidpad | map median error | 0.51 | **0.45** |
| June 11 skidpad | map median error | 0.68 | **0.56** |
| 5/12 endurance | pass-to-cone disagreement | 0.48 | **0.29** (cone-based GPS correction) |

## 4. Trajectory error
`python eval_traj.py may12 apr9`

### 4a. Simulation: EKF-SLAM vs the true path
10 seeds, 2 laps, 10 m max range.

| Trajectory | APE | RPE per 10 m |
|---|---|---|
| Odometry only | 5.97 +- 0.49 | 0.13 +- 0.01 |
| **EKF-SLAM** | **1.26 +- 0.51** | 0.26 +- 0.05 |

EKF-SLAM cuts global error about 5x. It is twice as jumpy locally, because each landmark update snaps the pose (next iteration: smoothing).

### 4b. REV 11: localization vs GPS
GPS is the reference here, not ground truth.

| Run | Trajectory | APE vs GPS | RPE per 10 m | Notes |
|---|---|---|---|---|
| 5/12 | odometry only (speed + IMU yaw) | 18.80 | 0.61 | dead-reckoned per synced chapter |
| 5/12 | **cone-corrected GPS (ours)** | **1.18** | **0.04** | |
| 5/12 | ORB-SLAM3 monocular, biggest map | 59.53 | 37.46 | Sim(3)-aligned; covers 5.3 of 46.8 min; 51 maps |
| 4/9 | odometry only | 98.07 | 2.85 | |
| 4/9 | **cone-corrected GPS (ours)** | **0.53** | **0.05** | |

## 5. Why cone EKF-SLAM rather than ORB-SLAM: measured
ORB-SLAM3 monocular ran on the 5/12 GoPro footage:
- Input: 83,550 frames at 30 fps, undistorted with our self-calibration, car nose masked, 2000 ORB features. Setup is in `orbslam/`.
- Result: it **lost tracking and re-initialised 51 times**, with about 4,600 "fail to track local map" events.

Its biggest map:
- Spans 5.3 of the 46.8 synced minutes (11%), and only about 2 cm in ORB's own units while GPS shows 611 m of driving.
- A Sim(3) fit needs a 13,654x scale. Monocular scale has collapsed, and the trajectory is close to frozen.
- Even with that alignment, which flatters ORB, its error (59.5 m) is 3x worse than plain odometry and 50x worse than the cone correction.

Why the scene defeats it:
- The texture is mostly asphalt and sky.
- The camera moves fast, which blurs frames.
- The camera has a wide FOV and rolling shutter.
- Monocular SLAM has no metric scale.

Cones are what the planner needs anyway, and on flat ground they come with metric range.

Caveats:
- Loop closing was disabled. ORB-SLAM3 v1.0 aborts with a Sophus scale assert during a map merge on this run.
- Only one run was tried, with default ORB parameters.
- A stereo or visual-inertial ORB-SLAM3 would likely do better, but the car has a single camera and the GoPro IMU isn't synced.

## 6. Iterations since the midterm (for the report)
1. **`evo` trajectory evaluation** (`eval_traj.py`): sim and REV 11 APE/RPE, tables 4a and 4b.
2. **ORB-SLAM3 baseline** (`orbslam/`): visual SLAM measured on real footage, table 4b and section 5.
3. **Code cleanup and reproducibility**: `requirements.txt`, lazy baseline import, shared cone constants, README.

Still open:
- Smoothing the EKF pose updates.
- Fine-tuning ConeDet on REV 11 (it fires on only 20-30% of the frames where a cone is in view).
- Ranging past 6 m.
