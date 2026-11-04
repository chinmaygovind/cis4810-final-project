"""EKF-SLAM over cone landmarks.

State: [x, y, yaw, l1x, l1y, l2x, l2y, ...] in the world frame.
Measurements: a cone's ground position (x, y) in the car frame, from geometry.ground_point.
Data association: nearest landmark of the same colour by Mahalanobis distance.
"""
import numpy as np

from sim import wrap

GATE = 9.21      # chi-square, 2 dof, 99%: accept as a re-observation below this
NEW = 25.0       # above this for every landmark: it's a new cone. In between: ambiguous, dropped.


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def meas_cov(z, h=1.0, f=900.0, s_px=1.5, s_pitch=np.deg2rad(1.0)):
    """Covariance of a flat-ground measurement.

    Range comes from the pixel row's angle below the horizon, and dr/d(angle) = (r^2 + h^2) / h,
    so a row error (s_px / f rad) or an unknown chassis pitch (s_pitch rad) costs ~r^2 metres of
    range. Bearing only sees the pixel column noise.
    """
    r = np.hypot(*z)
    b = np.arctan2(z[1], z[0])
    sr = (r * r + h * h) / h * np.hypot(s_px / f, s_pitch)
    J = np.array([[np.cos(b), -r * np.sin(b)], [np.sin(b), r * np.cos(b)]])
    return J @ np.diag([sr ** 2, (s_px / f) ** 2]) @ J.T


class EKFSLAM:
    def __init__(self, pose0, Q=np.diag([0.4, 0.04]) ** 2):
        self.mu = np.array(pose0, float)
        self.P = np.eye(3) * 1e-6
        self.Q = Q                     # odometry (v, w) noise: 5% of 8 m/s, yaw-rate noise + bias
        self.colour = []               # per landmark
        self.hits = []                 # how many times each landmark was re-observed

    @property
    def landmarks(self):
        return self.mu[3:].reshape(-1, 2)

    def predict(self, v, w, dt):
        x, y, th = self.mu[:3]
        self.mu[:3] = [x + v * dt * np.cos(th), y + v * dt * np.sin(th), wrap(th + w * dt)]
        F = np.array([[1, 0, -v * dt * np.sin(th)], [0, 1, v * dt * np.cos(th)], [0, 0, 1]])
        V = np.array([[dt * np.cos(th), 0], [dt * np.sin(th), 0], [0, dt]])
        P = self.P
        P[:3, :] = F @ P[:3, :]
        P[:, :3] = P[:, :3] @ F.T
        P[:3, :3] += V @ self.Q @ V.T

    def _h(self, j):
        """Predicted car-frame position of landmark j, its Jacobian, and the state indices it touches.

        H only has nonzeros on the pose (3) and landmark j (2), so it's kept as 2x5.
        """
        p, th = self.mu[:2], self.mu[2]
        idx = np.r_[0:3, 3 + 2 * j: 5 + 2 * j]
        Rt = rot(th).T
        d = self.mu[idx[3:]] - p
        H = np.zeros((2, 5))
        H[:, :2] = -Rt
        H[:, 2] = np.array([[-np.sin(th), np.cos(th)], [-np.cos(th), -np.sin(th)]]) @ d
        H[:, 3:] = Rt
        return Rt @ d, H, idx

    def update(self, zs, cols, max_range=15.0):
        """zs: (K,2) car-frame cone positions, cols: (K,) colours. Cones beyond max_range are ignored.

        Returns what happened to each measurement: ("match", j), ("new", j), ("ambiguous", None) or ("skip", None).
        """
        out = []
        for z, c in zip(zs, cols):
            if not np.all(np.isfinite(z)) or np.hypot(*z) > max_range:
                out.append(("skip", None))
                continue
            Rm = meas_cov(z)
            best = np.inf
            for j in (j for j, cj in enumerate(self.colour) if cj == c):
                zh, H, idx = self._h(j)
                S = H @ self.P[np.ix_(idx, idx)] @ H.T + Rm
                nu = z - zh
                m = nu @ np.linalg.solve(S, nu)
                if m < best:
                    best, bj, bH, bidx, bS, bnu = m, j, H, idx, S, nu
            if best < GATE:
                K = self.P[:, bidx] @ bH.T @ np.linalg.inv(bS)
                self.mu += K @ bnu
                self.mu[2] = wrap(self.mu[2])
                self.P -= K @ bS @ K.T
                self.P = 0.5 * (self.P + self.P.T)
                self.hits[bj] += 1
                out.append(("match", bj))
            elif best > NEW:
                self._add(z, Rm, c)
                out.append(("new", len(self.colour) - 1))
            else:
                out.append(("ambiguous", None))
        return out

    def _add(self, z, Rm, c):
        th = self.mu[2]
        R = rot(th)
        l = self.mu[:2] + R @ z
        Gx = np.zeros((2, len(self.mu)))
        Gx[:, :2] = np.eye(2)
        Gx[:, 2] = np.array([[-np.sin(th), -np.cos(th)], [np.cos(th), -np.sin(th)]]) @ z
        Pl = Gx @ self.P @ Gx.T + R @ Rm @ R.T
        Plx = Gx @ self.P
        n = len(self.mu)
        P = np.zeros((n + 2, n + 2))
        P[:n, :n] = self.P
        P[n:, :n] = Plx
        P[:n, n:] = Plx.T
        P[n:, n:] = Pl
        self.P, self.mu = P, np.concatenate([self.mu, l])
        self.colour.append(c)
        self.hits.append(0)
