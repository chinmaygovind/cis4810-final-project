"""python3 test_pipeline.py  -- fails if projection or the filter breaks."""
import numpy as np

from ekf_slam import EKFSLAM
from geometry import Camera
from sim import detect, drive, make_track


def test_projection_round_trip():
    cam = Camera()
    p = np.array([[10.0, 2.0, 0.0], [5.0, -1.0, 0.0], [20.0, 0.0, 0.0]])
    uv, _ = cam.project(p)
    assert np.allclose(cam.ground_point(uv), p[:, :2], atol=1e-9)


def test_slam_exact_inputs_recovers_track():
    """Perfect odometry and near-perfect detections: the filter should map every visible cone and not drift."""
    cam, rng = Camera(), np.random.default_rng(0)
    centre, cones, colours = make_track()
    poses, v, w = drive(centre, laps=1)
    ekf = EKFSLAM(poses[0])
    for k in range(len(poses)):
        if k:
            ekf.predict(v[k], w[k], 0.05)
        uv, col, _ = detect(poses[k], cones, colours, cam, rng, px_noise=0.01, pitch_noise=0.0,
                            n_false=0, p_colour_flip=0)
        ekf.update(cam.ground_point(uv), col)
    assert np.linalg.norm(ekf.mu[:2] - poses[-1, :2]) < 0.05
    assert len(cones) - 2 <= len(ekf.colour) <= len(cones)


if __name__ == "__main__":
    test_projection_round_trip()
    test_slam_exact_inputs_recovers_track()
    print("ok")
