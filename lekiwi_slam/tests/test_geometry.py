"""Synthetic checks for app/geometry.py. Needs only numpy.

    python tests/test_geometry.py
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app"))
import geometry as G  # noqa: E402


def base_motion(dx, dy, dyaw_deg):
    T = np.eye(4)
    a = math.radians(dyaw_deg)
    T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    T[:2, 3] = (dx, dy)
    return T


def random_rigid(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    from slam_bridge import quat_to_R

    T = np.eye(4)
    T[:3, :3] = quat_to_R(*q)
    T[:3, 3] = rng.normal(size=3)
    return T


def slam_poses(T_bc, motions, scale, G_world):
    """What ORB-SLAM3 would report: camera poses in an arbitrary world frame, divided by scale."""
    out = []
    for Tb in motions:
        Tc = G.inv(T_bc) @ Tb @ T_bc  # camera motion relative to the reference camera, metres
        Tc[:3, 3] /= scale
        out.append(G_world @ Tc)
    return out


def test_camera_axes():
    T = G.T_base_cam(0.20, 30.0, 0.10, 0.0)
    fwd = T[:3, :3] @ [0, 0, 1]
    right = T[:3, :3] @ [1, 0, 0]
    assert fwd[0] > 0 and fwd[2] < 0, f"camera should look forward and down, got {fwd}"
    assert math.isclose(math.degrees(math.asin(-fwd[2])), 30.0, abs_tol=1e-9)
    assert np.allclose(right, [0, -1, 0]), f"camera x should point to the robot's right, got {right}"


def test_base_pose_recovery():
    rng = np.random.default_rng(0)
    T_bc = G.T_base_cam(0.18, 25.0, 0.12, -0.03)
    scale = 0.37
    Gw = random_rigid(rng)
    motions = [base_motion(0, 0, 0), base_motion(0.0, 0.4, 0), base_motion(1.2, -0.5, 35), base_motion(-0.3, 0.8, -120)]
    poses = slam_poses(T_bc, motions, scale, Gw)
    ff = G.FloorFrame(poses[0], scale, T_bc)
    for Tb, Twc in zip(motions, poses):
        x, y, yaw = ff.base_pose(Twc)
        assert np.allclose([x, y], Tb[:2, 3], atol=1e-9), (x, y, Tb[:2, 3])
        assert math.isclose(yaw, G.yaw_of(Tb[:3, :3]), abs_tol=1e-9)
        assert math.isclose(ff.camera_tilt_deg(Twc), 25.0, abs_tol=1e-9)


def test_camera_pose_in_floor_frame():
    rng = np.random.default_rng(3)
    T_bc = G.T_base_cam(0.055, -3.0, 0.0115, 0.0)
    scale = 0.42
    Gw = random_rigid(rng)
    motions = [base_motion(0, 0, 0), base_motion(0.3, -0.2, 20)]
    poses = slam_poses(T_bc, motions, scale, Gw)
    ff = G.FloorFrame(poses[0], scale, T_bc)
    for Tb, Twc in zip(motions, poses):
        assert np.allclose(ff.camera_pose(Twc), Tb @ T_bc, atol=1e-9)


def test_points_and_scale():
    rng = np.random.default_rng(1)
    T_bc = G.T_base_cam(0.18, 25.0, 0.12, 0.0)
    true_scale = 0.5
    Gw = random_rigid(rng)
    ref = slam_poses(T_bc, [base_motion(0, 0, 0)], true_scale, Gw)[0]
    after = slam_poses(T_bc, [base_motion(0, -0.4, 0)], true_scale, Gw)[0]
    s = G.strafe_scale(0.4, 1.0, np.linalg.norm(after[:3, 3] - ref[:3, 3]))
    assert math.isclose(s, true_scale, rel_tol=1e-9)

    # floor-frame points -> SLAM world -> back again
    P_floor = np.array([[1.0, 0.2, 0.0], [2.0, -0.5, 0.8], [0.5, 0.0, 0.05]])
    T_cb = G.inv(T_bc)
    Pc = (T_cb[:3, :3] @ P_floor.T + T_cb[:3, 3:4]) / true_scale
    Pw = (Gw[:3, :3] @ Pc + Gw[:3, 3:4]).T
    back = G.FloorFrame(ref, s, T_bc).points(Pw)
    assert np.allclose(back, P_floor, atol=1e-9), back


def test_ply_roundtrip(tmpdir=None):
    import tempfile

    P = np.array([[1.0, 2.0, 3.0], [-0.5, 0.25, 0.0]])
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.ply")
        G.write_ply(p, P)
        assert np.allclose(G.read_ply(p), P, atol=1e-4)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all geometry tests passed")
