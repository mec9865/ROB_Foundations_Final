"""Control-logic check for app/pick_run.py: find -> approach -> find again, on a simulated robot.

The robot drives in a synthetic room with a bottle lying on the floor. A fake SLAM reports the camera
pose (arbitrary world frame and scale, like ORB-SLAM3) and the points tracked on the bottle and the
wall; a fake detector returns the bottle's outline. Checks that the robot ends up with the bottle at
REACH_TARGET and that the reported position in the base frame matches the truth.

    python tests/test_pick_logic.py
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
import pick_run as P  # noqa: E402
from test_geometry import random_rigid  # noqa: E402
from test_object_locator import DIST, K, T_BC, bottle_surface, project  # noqa: E402


class Clock:
    t = 0.0

    def monotonic(self):
        return self.t

    def time(self):
        return self.t

    def sleep(self, d):
        self.t += d


class FakePose:
    def __init__(self, Twc, tracked, state=2):
        self.Twc, self.tracked, self.state = Twc, tracked, state

    ok = property(lambda s: s.state == 2)
    state_name = property(lambda s: "OK" if s.state == 2 else "LOST")


class FakeSession:
    """Robot base moves with the commanded velocity; SLAM sees it in a random world frame/scale."""

    def __init__(self, clock, bottle, rng, dt=0.1, slip=0.95):
        self.clock, self.bottle, self.rng, self.dt, self.slip = clock, bottle, rng, dt, slip
        self.base = np.eye(4)                    # true base pose in the floor frame (start = reference)
        self.scale, self.Gw = 0.42, random_rigid(rng)
        self.source = type("S", (), {"frame": np.zeros((480, 640, 3), np.uint8)})()
        self.overlay, self.phase, self.scale_known = None, "", None
        self.last_pose = self._pose()

    def T_fc(self):
        return self.base @ T_BC

    def _pose(self):
        Tc = G.inv(T_BC) @ self.base @ T_BC
        Tc[:3, 3] /= self.scale
        Twc = self.Gw @ Tc
        cx, cy, ang, radius, length = self.bottle
        surf, normals = bottle_surface((cx, cy), radius, length, ang, 400, self.rng)
        cam = self.T_fc()[:3, 3]
        vis = np.einsum("ij,ij->i", normals, cam - surf) > 0
        surf = surf[vis][self.rng.choice(vis.sum(), min(15, int(vis.sum())), replace=False)]
        wall = np.c_[np.full(60, 1.5), self.rng.uniform(-0.8, 0.8, 60), self.rng.uniform(0, 0.6, 60)]
        Pf = np.vstack([surf, wall]) + self.rng.normal(0, 0.003, (len(surf) + 60, 3))
        T_cb = G.inv(T_BC)
        Pw = (self.Gw[:3, :3] @ ((T_cb[:3, :3] @ Pf.T + T_cb[:3, 3:4]) / self.scale) + self.Gw[:3, 3:4]).T
        return FakePose(Twc, Pw)

    def tick(self, vx=0.0, vy=0.0, wz_deg=0.0):
        yaw = math.atan2(self.base[1, 0], self.base[0, 0])
        d = self.slip * self.dt * np.array([vx * math.cos(yaw) - vy * math.sin(yaw), vx * math.sin(yaw) + vy * math.cos(yaw)])
        self.base[:2, 3] += d
        self.clock.t += self.dt
        self.last_pose = self._pose()
        return self.last_pose


class FakeDetector:
    def __init__(self, session):
        self.s, self.names, self.best_score = session, ["water bottle"], 0.9

    def detect(self, frame):
        cx, cy, ang, radius, length = self.s.bottle
        dense, _ = bottle_surface((cx, cy), radius, length, ang, 3000, self.s.rng)
        uv, z = project(dense, self.s.T_fc())
        uv = uv[z > 0.03]
        mask = np.zeros((480, 640), np.uint8)
        if len(uv) >= 3:
            cv2.fillPoly(mask, [cv2.convexHull(np.round(uv).astype(np.int32))], 1)
        return L.Detection(mask.astype(bool), None, 0.9) if mask.any() else None


def test_find_approach_find():
    for seed, bottle in enumerate([(0.60, 0.12, 60.0, 0.033, 0.21), (0.45, -0.15, -30.0, 0.033, 0.21),
                                   (0.55, 0.05, -60.0, 0.033, 0.21)]):
        rng = np.random.default_rng(seed)
        clock = Clock()
        P.time = clock                               # run the controller on simulated time
        s = FakeSession(clock, bottle, rng)
        floor = G.FloorFrame(s.last_pose.Twc, s.scale, T_BC)
        det = FakeDetector(s)
        res = P.find_object(s, det, floor, K, DIST)
        assert res is not None and not res["end_on"]
        P.approach(s, floor, res["centre"][:2])
        res = P.find_object(s, det, floor, K, DIST, timeout=40)
        c_b, a_b = P.to_base(res["centre"][:2], res["axis"], floor, s.last_pose)
        # truth in the robot's current base frame
        yaw = math.atan2(s.base[1, 0], s.base[0, 0])
        R = np.array([[math.cos(-yaw), -math.sin(-yaw)], [math.sin(-yaw), math.cos(-yaw)]])
        truth = R @ (np.array(bottle[:2]) - s.base[:2, 3])
        a = math.radians(bottle[2])
        d = c_b - truth
        along = abs(d @ [math.cos(a), math.sin(a)])
        across = abs(d @ [-math.sin(a), math.cos(a)])           # what decides if the jaws catch it
        reach = np.linalg.norm(truth - [C.REACH_TARGET_X_M, C.REACH_TARGET_Y_M])
        ang_err = abs((math.degrees(math.atan2(a_b[1], a_b[0])) - bottle[2] + 90) % 180 - 90)
        print(f"    bottle start ({bottle[0]*100:.0f},{bottle[1]*100:+.0f}) cm: drove {np.linalg.norm(s.base[:2, 3])*100:.0f} cm "
              f"in {clock.t:.0f} s; ended {reach*100:.1f} cm from the reach target; position error across the bottle "
              f"{across*1000:.1f} mm, along it {along*1000:.1f} mm, direction error {ang_err:.1f} deg")
        assert reach < 0.04, reach
        assert across < 0.008 and along < 0.025, (across, along)
        assert ang_err < 10


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all pick logic tests passed")
