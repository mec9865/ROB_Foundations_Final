"""Synthetic checks for app/object_locator.py (numpy + opencv, no YOLO, no ORB-SLAM3).

A bottle lies on the floor in front of the robot, with a wall behind it and floor points around it.
We fake what ORB-SLAM3 would report (tracked points on visible surfaces, in an arbitrary world frame
and scale, with noise) and what YOLOE would give (the bottle's outline), over frames from slightly
different robot positions, and check the recovered centre and direction.

    python tests/test_object_locator.py
"""
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app"))
import config as C  # noqa: E402
import geometry as G  # noqa: E402
import object_locator as L  # noqa: E402
from test_geometry import base_motion, random_rigid  # noqa: E402

K = np.array([[334.8, 0, 325.9], [0, 331.8, 265.0], [0, 0, 1.0]])          # your lekiwi_mono.yaml
DIST = np.array([0.0562, -0.1433, 0.0003, -0.0045, 0.0811])
T_BC = G.T_base_cam(0.055, -3.0, 0.0115, 0.0)                                 # your config.py mount


def bottle_surface(centre_xy, radius, length, axis_deg, n, rng):
    """Points on a lying cylinder (and its outward normals)."""
    a = math.radians(axis_deg)
    ax = np.array([math.cos(a), math.sin(a), 0.0])
    side = np.array([-math.sin(a), math.cos(a), 0.0])
    t = rng.uniform(-length / 2, length / 2, n)
    phi = rng.uniform(0, 2 * math.pi, n)
    normals = np.outer(np.cos(phi), side) + np.outer(np.sin(phi), [0, 0, 1.0])
    c = np.array([centre_xy[0], centre_xy[1], radius])
    return c + np.outer(t, ax) + radius * normals, normals


def project(P_floor, T_fc):
    T_cf = G.inv(T_fc)
    Pc = (T_cf[:3, :3] @ P_floor.T + T_cf[:3, 3:4]).T
    uv, _ = cv2.projectPoints(Pc, np.zeros(3), np.zeros(3), K, DIST)
    return uv.reshape(-1, 2), Pc[:, 2]


def run_scene(centre_xy, axis_deg, n_tracked=25, seed=0, frames=10, noise_m=0.003):
    rng = np.random.default_rng(seed)
    scale = 0.42
    Gw = random_rigid(rng)
    ff = G.FloorFrame(Gw, scale, T_BC)
    radius, length = 0.033, 0.21
    est = L.ObjectEstimate()
    for f in range(frames):
        Tb = base_motion(0.0, 0.05 * math.sin(f), 3.0 * math.cos(f))          # small wiggle
        T_fc = Tb @ T_BC
        cam = T_fc[:3, 3]
        # what YOLOE sees: the whole bottle's outline (with some edge error)
        dense, _ = bottle_surface(centre_xy, radius, length, axis_deg, 4000, rng)
        uv, _ = project(dense, T_fc)
        mask = np.zeros((480, 640), np.uint8)
        cv2.fillPoly(mask, [cv2.convexHull(np.round(uv).astype(np.int32))], 1)
        k = rng.integers(-2, 3)
        if k > 0:
            mask = cv2.dilate(mask, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
        elif k < 0:
            mask = cv2.erode(mask, np.ones((-2 * k + 1, -2 * k + 1), np.uint8))
        # what ORB-SLAM3 tracks: visible bottle points + wall + floor, with noise
        surf, normals = bottle_surface(centre_xy, radius, length, axis_deg, 400, rng)
        visible = np.einsum("ij,ij->i", normals, cam - surf) > 0
        surf = surf[visible][rng.choice(visible.sum(), min(n_tracked, int(visible.sum())), replace=False)]
        n_tracked_now = len(surf)
        wall = np.c_[np.full(80, 1.2), rng.uniform(-0.6, 0.6, 80), rng.uniform(0.0, 0.5, 80)]
        floor = np.c_[rng.uniform(0.1, 1.0, 120), rng.uniform(-0.5, 0.5, 120), np.zeros(120)]
        P = np.vstack([surf, wall, floor]) + rng.normal(0, noise_m, (n_tracked_now + 200, 3))
        T_cb = G.inv(T_BC)
        Pw = (Gw[:3, :3] @ ((T_cb[:3, :3] @ P.T + T_cb[:3, 3:4]) / scale) + Gw[:3, 3:4]).T   # -> SLAM world
        Tc = G.inv(T_BC) @ Tb @ T_BC
        Tc[:3, 3] /= scale
        Twc = Gw @ Tc
        det = L.Detection(mask.astype(bool), None, 0.9)
        s, cam_pos, axis = L.process_frame(det, Pw, Twc, ff, K, DIST)
        if s is not None:
            est.add(s, cam_pos, axis)
    return est.result(), radius


def angle_err(axis, true_deg):
    a = math.degrees(math.atan2(axis[1], axis[0]))
    return abs((a - true_deg + 90) % 180 - 90)


def test_lying_bottle_across_view():
    for seed, (cx, cy, ang) in enumerate([(0.30, 0.04, 30), (0.27, -0.06, 75), (0.35, 0.0, -20)]):
        r, radius = run_scene((cx, cy), ang, seed=seed)
        err = np.hypot(r["centre"][0] - cx, r["centre"][1] - cy)
        print(f"    bottle at ({cx*100:.0f},{cy*100:+.0f}) cm, axis {ang:+d} deg: centre error {err*1000:.1f} mm, "
              f"radius {r['radius']*100:.1f} cm (true 3.3), axis error {angle_err(r['axis'], ang):.1f} deg, "
              f"{r['n_points']} points")
        assert err < 0.015, err
        assert abs(r["radius"] - radius) < 0.012
        assert r["axis"] is not None and angle_err(r["axis"], ang) < 12


def test_many_angles_and_places():
    """What matters for a grasp that closes ACROSS the bottle is the error across its axis."""
    across, along = [], []
    for seed in range(14):
        rng = np.random.default_rng(100 + seed)
        cx, cy = rng.uniform(0.24, 0.40), rng.uniform(-0.10, 0.10)
        view = math.degrees(math.atan2(cy, cx))                  # direction the camera looks at it
        ang = view + rng.choice([-1, 1]) * rng.uniform(25, 90)   # not end-on (see test_end_on_is_flagged)
        r, _ = run_scene((cx, cy), ang, seed=200 + seed)
        a = math.radians(ang)
        d = r["centre"][:2] - [cx, cy]
        along.append(abs(d @ [math.cos(a), math.sin(a)]))
        across.append(abs(d @ [-math.sin(a), math.cos(a)]))
        assert r["axis"] is not None and angle_err(r["axis"], ang) < 8
    across, along = np.array(across) * 1000, np.array(along) * 1000
    print(f"    14 random bottles: error ACROSS the bottle median {np.median(across):.1f} mm, worst {across.max():.1f} mm;"
          f" along it median {np.median(along):.1f} mm, worst {along.max():.1f} mm")
    assert across.max() < 8 and along.max() < 25


def test_end_on_is_flagged():
    r, _ = run_scene((0.34, 0.0), 0, seed=207)
    assert r["end_on"], "a bottle pointing at the camera must be reported as end-on"


def test_background_rejected():
    """The outline covers wall points far behind the bottle; they must not pull the estimate back."""
    r, _ = run_scene((0.30, 0.0), 90, seed=7)
    assert r["surface"][0] < 0.40, f"surface point drifted toward the wall: {r['surface']}"


def test_few_points_uses_default_radius():
    r, _ = run_scene((0.30, 0.02), 45, n_tracked=4, frames=1, seed=3)
    assert r is not None and r["n_points"] < C.OBJ_MIN_POINTS
    assert r["radius"] == C.OBJ_RADIUS_DEFAULT_M


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all object locator tests passed")
