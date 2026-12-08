"""Turn ORB-SLAM3's output (arbitrary world frame, arbitrary scale) into a floor map in metres.

Frames:
  SLAM world   ORB-SLAM3's frame: its first keyframe's camera, unknown scale.
  camera       x right, y down, z forward (OpenCV convention).
  base         robot base centre on the floor: x forward, y left, z up.
  floor/map    the base frame at the reference moment (the start of the scale strafe).

Only numpy is needed here (cv2 is imported lazily for the PNG), so the tests run anywhere.
"""
import math

import numpy as np


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def T_base_cam(height, tilt_deg, offset_x, offset_y):
    """4x4 pose of the camera in the base frame, for a forward-facing camera pitched down by tilt_deg."""
    # level camera frame -> base: forward = z_cam, left = -x_cam, up = -y_cam
    R_base_level = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    # Pitching down rotates the camera about its x axis so that z (forward) tips toward +y (down).
    R_level_cam = rot_x(-math.radians(tilt_deg))
    T = np.eye(4)
    T[:3, :3] = R_base_level @ R_level_cam
    T[:3, 3] = (offset_x, offset_y, height)
    return T


def inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


class FloorFrame:
    """Converts SLAM poses and points to the floor frame defined by a reference SLAM pose."""

    def __init__(self, Twc_ref, scale, T_bc):
        self.ref_inv = inv(Twc_ref)
        self.s = float(scale)
        self.T_bc = T_bc
        self.T_cb = inv(T_bc)

    def _rel(self, Twc):
        T = self.ref_inv @ Twc          # current camera in the reference camera frame
        T[:3, 3] *= self.s              # SLAM units -> metres
        return T

    def camera_pose(self, Twc):
        """4x4 pose of the camera in the floor frame (metres): T_floor_cam."""
        return self.T_bc @ self._rel(Twc)

    def base_pose(self, Twc):
        """(x, y, yaw_rad) of the robot base in the floor frame."""
        Tb = self.T_bc @ self._rel(Twc) @ self.T_cb
        return Tb[0, 3], Tb[1, 3], yaw_of(Tb[:3, :3])

    def camera_tilt_deg(self, Twc):
        """Current camera pitch implied by SLAM, for sanity checks (should stay near the mount tilt)."""
        Tc = self.T_bc @ self._rel(Twc)
        z = Tc[:3, 2]                   # camera forward axis in the floor frame
        return math.degrees(math.atan2(-z[2], math.hypot(z[0], z[1])))

    def points(self, P_world):
        """Nx3 SLAM-world points -> Nx3 floor-frame points in metres (z = height above floor)."""
        P = np.asarray(P_world, dtype=float).reshape(-1, 3)
        Pc = (self.ref_inv[:3, :3] @ P.T + self.ref_inv[:3, 3:4]) * self.s
        return (self.T_bc[:3, :3] @ Pc + self.T_bc[:3, 3:4]).T


def strafe_scale(commanded_m, odom_factor, slam_distance):
    """Metres per SLAM unit from a straight strafe of known length."""
    if slam_distance < 1e-6:
        raise ValueError("SLAM measured no motion during the scale strafe")
    return commanded_m * odom_factor / slam_distance


# --- files ---------------------------------------------------------------------------


def read_ply(path):
    with open(path) as f:
        n = 0
        for line in f:
            if line.startswith("element vertex"):
                n = int(line.split()[2])
            if line.strip() == "end_header":
                break
        data = np.loadtxt(f, max_rows=n, ndmin=2) if n else np.zeros((0, 3))
    return data[:, :3]


def write_ply(path, P):
    P = np.asarray(P).reshape(-1, 3)
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(P)}\n")
        f.write("property float x\nproperty float y\nproperty float z\nend_header\n")
        np.savetxt(f, P, fmt="%.4f")


def topdown_png(path, points_floor, traj_xy, res, z_min, z_max):
    """Top-down map: dark cells hold map points between z_min and z_max; blue line is the robot path.
    Up in the image is +x (forward at the reference pose), left is +y."""
    import cv2

    P = np.asarray(points_floor).reshape(-1, 3)
    P = P[(P[:, 2] >= z_min) & (P[:, 2] <= z_max)]
    T = np.asarray(traj_xy).reshape(-1, 2)
    path_xy = np.vstack([T, [[0.0, 0.0]]])
    lo, hi = path_xy.min(axis=0), path_xy.max(axis=0)
    if len(P):  # size to the points too, ignoring the 1% furthest outliers
        lo = np.minimum(lo, np.percentile(P[:, :2], 1, axis=0))
        hi = np.maximum(hi, np.percentile(P[:, :2], 99, axis=0))
    lo, hi = lo - 0.3, hi + 0.3
    H = int((hi[0] - lo[0]) / res) + 1
    W = int((hi[1] - lo[1]) / res) + 1
    if H * W > 4000 * 4000:
        raise ValueError("map extent is huge; the scale or the points are probably wrong")

    def px(x, y):
        return int((hi[1] - y) / res), int((hi[0] - x) / res)  # (col, row)

    img = np.full((H, W, 3), 255, np.uint8)
    for x, y in P[:, :2]:
        c, r = px(x, y)
        if 0 <= r < H and 0 <= c < W:
            img[r, c] = (40, 40, 40)
    if len(T) > 1:
        cv2.polylines(img, [np.array([px(x, y) for x, y in T], np.int32)], False, (200, 80, 0), 2)
    c0, r0 = px(0, 0)
    cv2.circle(img, (c0, r0), 5, (0, 160, 0), -1)
    cv2.arrowedLine(img, (c0, r0), px(0.25, 0), (0, 160, 0), 2)
    bar = int(1.0 / res)
    cv2.line(img, (10, H - 15), (10 + bar, H - 15), (0, 0, 0), 2)
    cv2.putText(img, "1 m", (10, H - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.imwrite(path, img)
    return img.shape
