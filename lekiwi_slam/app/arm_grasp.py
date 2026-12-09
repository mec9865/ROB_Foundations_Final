"""Arm side of pick_run.py: your FOR26 kinematics, an automatic top-down grasp for a lying object,
and safe stepping of the arm through LeKiwiIO.

IK frame (FOR26 Assignment 3): origin at the centre of the bottom base plate, x forward, y left, z up,
metres; joints in degrees (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll); the end
effector is the tip of the gripper's FIXED finger. Its x, y match the SLAM base frame (base centre);
its z is offset: the floor is at gripper_calib["floor_z_ik"].

Your forward_kinematics / inverse_kinematics are loaded from FOR26_DIR/ros_ws/src/arm_control/
arm_control/kinematics.py. If one is missing or fails a self-test, a reference version built from the
same arm model (lekiwi_sim/arm_model.py) is used, and this is printed at start-up.

The grasp needs one measurement of the gripper itself (pick_run.py --calibrate-gripper), valid for
every object: which way the moving jaw sits relative to the fixed finger (jaw_dir0, in the arm's zero
pose), and the floor height in the IK frame.
"""
import importlib.util
import json
import math
import os
import sys
import time
import types

import numpy as np

import config as C

ARM_KEYS = ["arm_shoulder_pan.pos", "arm_shoulder_lift.pos", "arm_elbow_flex.pos", "arm_wrist_flex.pos",
            "arm_wrist_roll.pos", "arm_gripper.pos"]


def _rot(v, a, t):
    return v * np.cos(t) + np.cross(a, v) * np.sin(t) + a * (a @ v) * (1 - np.cos(t))


# ============================================================ kinematics
class CourseKinematics:
    def __init__(self, for26_dir=None, verbose=True):
        root = for26_dir or C.FOR26_DIR
        spec = importlib.util.spec_from_file_location("lekiwi_sim.arm_model",
                                                      os.path.join(root, "lekiwi_sim", "arm_model.py"))
        am = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(am)
        self.am = am
        self.limits = np.asarray(am.JOINT_LIMITS_DEG, float)
        self.pan_x = float(am.JOINT_POINTS[0][0])
        self._fk, self._ik = self.ref_fk, self.ref_ik
        self.fk_source = self.ik_source = "reference"
        self._build_seed_table()
        try:
            pkg = types.ModuleType("lekiwi_sim")
            pkg.arm_model = am
            sys.modules.setdefault("lekiwi_sim", pkg)
            sys.modules["lekiwi_sim.arm_model"] = am
            path = os.path.join(root, "ros_ws", "src", "arm_control", "arm_control", "kinematics.py")
            spec = importlib.util.spec_from_file_location("your_kinematics", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        except Exception as e:  # noqa: BLE001
            if verbose:
                print(f"[arm] could not load your kinematics ({e}); using the reference model")
            return
        tests = [np.zeros(5), np.array([20, -30, 40, 30, 10.0]), np.array([-35, 45, -20, 60, -40.0])]
        try:
            outs = [np.asarray(mod.forward_kinematics(q)[0], float) for q in tests]
            if not (np.allclose(outs[0], outs[1]) and np.allclose(outs[1], outs[2])):
                self._fk = lambda q: tuple(np.asarray(x, float) for x in mod.forward_kinematics(q))
                self.fk_source = "yours"
        except Exception as e:  # noqa: BLE001
            if verbose:
                print(f"[arm] your forward_kinematics failed ({e}); using the reference one")
        try:
            q, err = mod.inverse_kinematics(np.array([0.28, 0.0, 0.10]), [0, 0, -1.0], np.array([0, 20, 20, 50, 0.0]))
            if err > 0.01 or np.allclose(np.asarray(q)[:4], [0, 20, 20, 50]):
                raise RuntimeError(f"test solve ended {err*1000:.0f} mm from its target")
            self._ik = lambda t, d, s: (np.asarray(mod.inverse_kinematics(t, d, s)[0], float)[:5],)
            self.ik_source = "yours"
        except Exception as e:  # noqa: BLE001
            if verbose:
                print(f"[arm] your inverse_kinematics looks unfinished or failed a test ({e}); using the reference one")
        if verbose:
            print(f"[arm] kinematics: forward = {self.fk_source}, inverse = {self.ik_source}")

    # --- reference model (same arm model as the course) ---------------------------------------
    def rotate_dir(self, q_deg, v0):
        """A direction fixed to the gripper (given in the zero pose) after the joints move to q."""
        q = np.radians(np.asarray(q_deg, float)[:5])
        v = np.asarray(v0, float).copy()
        for i in range(4, -1, -1):
            v = _rot(v, np.asarray(self.am.JOINT_AXES[i], float), q[i])
        return v

    def ref_fk(self, q_deg):
        q = np.radians(np.asarray(q_deg, float)[:5])
        p = np.asarray(self.am.HOME_FINGERTIP, float).copy()
        d = np.asarray(self.am.HOME_FINGER_DIRECTION, float).copy()
        for i in range(4, -1, -1):
            pt, ax = np.asarray(self.am.JOINT_POINTS[i], float), np.asarray(self.am.JOINT_AXES[i], float)
            p = pt + _rot(p - pt, ax, q[i])
            d = _rot(d, ax, q[i])
        return p, d

    def ref_ik(self, target, direction, start, iterations=300, direction_weight=0.1, damping=0.01):
        target = np.asarray(target, float)
        direction = np.asarray(direction, float) / np.linalg.norm(direction)
        q = np.asarray(start, float)[:5].copy()
        for _ in range(iterations):
            p, d = self.ref_fk(q)
            e = np.r_[target - p, direction_weight * (direction - d)]
            if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < 1e-3:
                break
            J = np.zeros((6, 4))
            for k in range(4):
                dq = np.zeros(5)
                dq[k] = 0.05
                p2, d2 = self.ref_fk(q + dq)
                J[:, k] = np.r_[p2 - p, direction_weight * (d2 - d)] / math.radians(0.05)
            step = np.clip(J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e), -0.15, 0.15)
            q[:4] = np.clip(q[:4] + np.degrees(step), self.limits[:4, 0], self.limits[:4, 1])
        return (q,)

    def _build_seed_table(self):
        am, L = self.am, self.limits
        g = np.stack(np.meshgrid(*[np.arange(L[i, 0], L[i, 1] + 1, 4.0) for i in (1, 2, 3)], indexing="ij"),
                     -1).reshape(-1, 3)
        p = np.tile(np.asarray(am.HOME_FINGERTIP, float), (len(g), 1))
        d = np.tile(np.asarray(am.HOME_FINGER_DIRECTION, float), (len(g), 1))

        def rotv(v, a, t):
            c, s = np.cos(t)[:, None], np.sin(t)[:, None]
            return v * c + np.cross(a, v) * s + a * ((v @ a)[:, None]) * (1 - c)
        for i, col in ((3, 2), (2, 1), (1, 0)):
            t = np.radians(g[:, col])
            pt, ax = np.asarray(am.JOINT_POINTS[i], float), np.asarray(am.JOINT_AXES[i], float)
            p = pt + rotv(p - pt, ax, t)
            d = rotv(d, ax, t)
        self._seed_q, self._seed_r, self._seed_z = g, p[:, 0] - self.pan_x, p[:, 2]
        self._seed_dir = np.c_[d[:, 0], d[:, 2]]

    def seed_for(self, target, direction, roll):
        x, y, z = target
        pan = -math.degrees(math.atan2(y, x - self.pan_x))
        r = math.hypot(x - self.pan_x, y)
        dv = np.asarray(direction, float) / np.linalg.norm(direction)
        fwd = dv[0] * math.cos(math.radians(-pan)) + dv[1] * math.sin(math.radians(-pan))
        want = np.array([fwd, dv[2]]) / max(math.hypot(fwd, dv[2]), 1e-9)
        dist = np.hypot(self._seed_r - r, self._seed_z - z)
        ang = np.degrees(np.arccos(np.clip(self._seed_dir @ want / np.maximum(
            np.linalg.norm(self._seed_dir, axis=1), 1e-9), -1, 1)))
        i = int(np.argmin(np.where(ang < 12, dist, dist + 1.0)))
        return np.r_[np.clip(pan, *self.limits[0]), self._seed_q[i], roll]

    # --- public ---------------------------------------------------------------------------
    def fk(self, q_deg):
        p, d = self._fk(q_deg)
        return np.asarray(p, float), np.asarray(d, float) / np.linalg.norm(d)

    def solve(self, target, direction, start, extra_starts=()):
        """Best IK over several starting poses: (joints5, position error m, direction error deg).
        The wrist roll stays at start[4]. Each candidate is refined with a STRONG direction weight
        (your IK may weight direction lightly, as the course ik_node does), and the scoring prefers a
        correct finger direction, so a tilted answer is only returned when nothing better exists."""
        start = np.asarray(start, float)
        target = np.asarray(target, float)
        dvec = np.asarray(direction, float) / np.linalg.norm(direction)
        best = None

        def consider(q):
            nonlocal best
            q = np.clip(q, self.limits[:, 0], self.limits[:, 1])
            p, d = self.fk(q)
            perr = float(np.linalg.norm(target - p))
            derr = float(np.degrees(np.arccos(np.clip(d @ dvec, -1, 1))))
            score = perr + 0.002 * derr + 0.0002 * float(np.abs(q - start[:5]).max())
            if best is None or score < best[0]:
                best = (score, q, perr, derr)

        for s in [start, self.seed_for(target, dvec, start[4]), *extra_starts]:
            s = np.asarray(s, float)[:5].copy()
            s[4] = start[4]
            q = np.clip(self._ik(target, dvec, s)[0], self.limits[:, 0], self.limits[:, 1])
            consider(q)
            consider(self.ref_ik(target, dvec, q, direction_weight=0.5)[0])      # hold the direction
            consider(self.ref_ik(target, dvec, q, direction_weight=0.01)[0])     # if impossible: position
        return best[1], best[2], best[3]


# ============================================================ gripper calibration file
def load_gripper_calib(path=None):
    path = path or C.GRIPPER_CALIB_FILE
    if not os.path.exists(path):
        raise SystemExit(f"No gripper calibration ({path}). Run once:  python app/pick_run.py --calibrate-gripper")
    with open(path) as f:
        g = json.load(f)
    g["jaw_dir0"] = np.asarray(g["jaw_dir0"], float)
    return g


def jaw_dir(kin, q, jaw_dir0):
    """Unit vector from the fixed finger toward the moving jaw, in the IK frame, at joints q."""
    v = kin.rotate_dir(q, jaw_dir0)
    return v / np.linalg.norm(v)


# ============================================================ automatic grasp (object lying down)
def plan_lying_grasp(kin, centre_xy, axis_xy, radius, floor_z, rest_q, jaw_dir0):
    """Top-down grasp with the jaws closing ACROSS the object's axis.
    Returns (plan dict, None) or (None, reason). plan['path'] = [(name, joints5), ...]
    in order: over (if reachable), above, in 1, in 2, grasp, lift."""
    down = np.array([0.0, 0.0, -1.0])
    c = np.asarray(centre_xy, float)
    a = np.asarray(axis_xy, float) / np.linalg.norm(axis_xy)
    across = np.array([-a[1], a[0]])
    tip_z = floor_z + C.GRASP_TIP_ABOVE_FLOOR_M
    reach = radius + C.GRASP_JAW_CLEARANCE_M
    start = np.r_[np.asarray(rest_q, float)[:4], rest_q[4]]

    # 1) rough solve with the current roll, 2) choose the roll that turns the jaws across the axis,
    # 3) re-solve with that roll; repeat once because the tip target depends on the jaw direction.
    j_h = across
    q = start
    roll_lo, roll_hi = kin.limits[4]
    for _ in range(3):
        tip = np.r_[c - reach * j_h, tip_z]
        q, perr, _ = kin.solve(tip, down, q)
        best = None
        for roll in np.arange(roll_lo, roll_hi + 0.1, 2.0):
            qq = q.copy()
            qq[4] = roll
            j = jaw_dir(kin, qq, jaw_dir0)
            jh = j[:2] / max(np.linalg.norm(j[:2]), 1e-9)
            score = abs(jh @ a) + 0.001 * abs(roll - q[4]) / 90.0      # across the axis; small roll change
            if best is None or score < best[0]:
                best = (score, roll, jh)
        q[4] = best[1]
        j_h = best[2]
    tip = np.r_[c - reach * j_h, tip_z]
    q_grasp, perr, derr = kin.solve(tip, down, q)
    max_tilt = getattr(C, "GRASP_MAX_TILT_DEG", 6.0)      # older config.py files lack it
    if perr > 0.006:
        return None, (f"the grasp point is out of the arm's reach ({perr*1000:.0f} mm short). "
                      "Drive closer (or move the object) and try again.")
    if derr > max_tilt:
        return None, (f"the arm can't reach the grasp point with the finger straight down (it would tilt "
                      f"{derr:.0f} deg). The object is too far/near: change REACH_TARGET_X_M in config.py "
                      "(try 0.25) and run again.")
    j = jaw_dir(kin, q_grasp, jaw_dir0)
    misalign = math.degrees(math.asin(min(1.0, abs((j[:2] / np.linalg.norm(j[:2])) @ a))))

    # Straight down: the highest "above" point the arm can reach with the finger still vertical.
    path = None
    for approach in (C.GRASP_APPROACH_M, 0.06, 0.05, 0.04, 0.03):
        pre = tip + np.array([0, 0, approach])
        trial, s, ok = [], q_grasp, True
        for name, target in [("above", pre), ("in 1", pre + (tip - pre) * 0.33), ("in 2", pre + (tip - pre) * 0.66)]:
            qq, pe, de = kin.solve(target, down, s, extra_starts=[q_grasp])
            if pe > 0.005 or de > max_tilt:
                ok = False
                break
            trial.append((name, qq))
        if ok:
            path = trial + [("grasp", q_grasp)]
            break
    if path is None:
        return None, ("can't come straight down onto the grasp point (the arm can't hold the finger vertical "
                      "above it). Change REACH_TARGET_X_M in config.py (try 0.25) and run again.")
    for lift_h in (C.GRASP_LIFT_M, 0.06, 0.04, 0.03):
        ql, pe, de = kin.solve(tip + np.array([0, 0, lift_h]), down, q_grasp)
        if pe <= 0.006 and de <= 2 * max_tilt:
            path.append(("lift", ql))
            break
    else:
        return None, "can't lift straight up from the grasp point. Change REACH_TARGET_X_M (try 0.25)."
    # "over": swing in HIGH first, then drop straight down (the swing from rest otherwise passes only a
    # few cm over the object). The finger may tilt a little up there; nothing is underneath it yet.
    above_tip = kin.fk(path[0][1])[0]
    for extra in (0.06, 0.04, 0.02):
        qo, pe, de = kin.solve(above_tip + np.array([0, 0, extra]), down, path[0][1])
        if pe <= 0.006 and de <= 25:
            path.insert(0, ("over", qo))
            break
    tilts = {name: math.degrees(math.acos(max(-1.0, min(1.0, -kin.fk(qq)[1][2])))) for name, qq in path}
    approach_m = float(np.linalg.norm(above_tip - tip))
    return dict(path=path, tip=tip, jaw_dir=j, roll=float(q_grasp[4]), misalign_deg=misalign,
                tilt_deg=derr, ik_error_m=perr, tilts=tilts, approach_m=approach_m), None


# ============================================================ moving the arm through LeKiwiIO
class ArmMover:
    """Steps the arm toward a target, never more than ARM_MAX_STEP_DEG ahead of where the joints really
    are. The base gets a zero command with every step (keeps LeKiwi's watchdogs happy)."""

    def __init__(self, robot, check=None):
        self.robot = robot
        self.check = check               # called every step; raise to abort (e.g. ESC pressed)
        self.cmd = self.read()
        self.last = None                 # (how the last move ended, seconds, joint error)
        self.log = []                    # (name, how, seconds) of the moves done through step()

    def step(self, name, target6, **kw):
        """move_to() that keeps a record; slow moves are reported with the joint that held it up."""
        meas = self.move_to(target6, **kw)
        how, dt, err = self.last
        self.log.append((name, how, dt))
        if dt > 2.0:
            names = ["pan", "lift", "elbow", "wrist flex", "roll", "gripper"]
            j = int(np.argmax(np.abs(err)))
            print(f"[arm] '{name}' took {dt:.1f} s ({how}; {names[j]} {err[j]:+.0f} deg from target)")
        return meas

    def read(self):
        obs = self.robot.observe()
        return np.array([float(obs[k]) for k in ARM_KEYS])

    def send(self, q6):
        self.cmd = np.asarray(q6, float)
        self.robot.arm_hold.update({k: float(v) for k, v in zip(ARM_KEYS, self.cmd)})
        self.robot.send(0.0, 0.0, 0.0)

    def move_to(self, target6, timeout=None, settle=True):
        """settle=True: finished within 2.5 deg; settle=False: pass through at 8 deg (waypoints).
        Either way it also finishes once the arm has stopped moving: gravity or a held bottle can keep a
        joint several degrees short of where it was sent, and waiting for it would only waste time."""
        target6 = np.asarray(target6, float)
        timeout = timeout if timeout is not None else (6.0 if settle else 3.0)
        step_lim = C.ARM_MAX_STEP_DEG
        t0 = time.monotonic()
        hist, prev = [], None
        while True:
            meas = self.read()
            now = time.monotonic()
            # never command more than 4 steps beyond the real joint: enough for a loaded joint to pull
            # through its sag, small enough that a blocked joint never gets a big jump
            cmd = np.clip(self.cmd + np.clip(target6 - self.cmd, -step_lim, step_lim),
                          meas - 4 * step_lim, meas + 4 * step_lim)
            self.send(cmd)
            if self.check is not None:
                self.check()
            done_cmd = np.allclose(cmd, target6, atol=0.01)
            stuck_cmd = prev is not None and np.abs(cmd - prev).max() < 0.05     # held back by the clip
            prev = cmd
            err = np.abs(meas[:5] - target6[:5]).max()
            hist = [(t, m) for t, m in hist if now - t < 0.4] + [(now, meas)]
            stopped = now - hist[0][0] > 0.3 and np.abs(meas[:5] - hist[0][1][:5]).max() < 0.4
            if done_cmd and err < (2.5 if settle else 8.0):
                self.last = ("reached", now - t0, meas - target6)
                return meas
            if stopped and (done_cmd or stuck_cmd) and now - t0 > 0.4:
                self.last = ("stopped short", now - t0, meas - target6)
                return meas
            if now - t0 > timeout:
                self.last = ("TIMED OUT", now - t0, meas - target6)
                return meas
            time.sleep(1.0 / C.ARM_RATE_HZ)


def run_grasp(mover, plan, rest6):
    """open -> above -> down -> close -> lift. Returns the gripper reading after closing."""
    q = dict(plan["path"])
    g_open, g_closed = C.GRIPPER_OPEN, C.GRIPPER_CLOSED
    mover.step("open", np.r_[np.asarray(rest6)[:5], g_open], timeout=2)
    for name in ("over", "above", "in 1", "in 2"):
        if name in q:
            mover.step(name, np.r_[q[name], g_open], settle=False)
    mover.step("grasp", np.r_[q["grasp"], g_open])
    mover.step("close", np.r_[q["grasp"], g_closed], timeout=2)
    time.sleep(0.4)
    g = mover.read()[5]
    mover.step("lift", np.r_[q["lift"], g_closed], settle=False)
    return g


def put_back(mover, plan, rest6):
    """From rest (holding it): over -> straight down -> open -> straight up -> rest."""
    q = dict(plan["path"])
    g_open, g_closed = C.GRIPPER_OPEN, C.GRIPPER_CLOSED
    t0 = time.monotonic()
    for name in ("over", "above", "in 1", "in 2"):
        if name in q:
            mover.step("down: " + name, np.r_[q[name], g_closed], settle=False)
    mover.step("down: on the floor", np.r_[q["grasp"], g_closed])
    mover.step("release", np.r_[q["grasp"], g_open], timeout=1.0)
    t_rel = time.monotonic() - t0
    mover.step("up: above", np.r_[q["above"], g_open], settle=False)
    if "over" in q:
        mover.step("up: over", np.r_[q["over"], g_open], settle=False)
    mover.step("rest", np.r_[np.asarray(rest6)[:5], g_open])
    print(f"[arm] put down and released in {t_rel:.1f} s, back at rest after {time.monotonic() - t0:.1f} s")
