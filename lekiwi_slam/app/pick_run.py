#!/usr/bin/env python3
"""Type an object's name: LeKiwi finds it (YOLOE + ORB-SLAM3), drives up to it and picks it up.
No hand-taught positions: YOLOE outlines the object, the points ORB-SLAM3 tracks inside that outline
give its 3D position in metres (scale from the start-up strafe), and the grasp is computed from the
object's position, size and direction. Made for objects LYING on the floor (e.g. a bottle on its side).

  python app/pick_run.py --calibrate-gripper        ONCE: floor height + which side the moving jaw is on
  python app/pick_run.py                             start-up strafe + scale, then type a word and pick
  python app/pick_run.py --word "water bottle"       skip the question
  python app/pick_run.py --no-arm                    find + approach + plan the grasp, the arm stays still
  python app/pick_run.py --touch 25 0                arm only: fingertip to 25 cm ahead, 0 left - check it with a ruler
  python app/pick_run.py --no-search                 don't turn around looking for it (only straight ahead)
  python app/pick_run.py --no-approach               don't drive; the object must already be in reach

Keys in the camera window: x or Esc stops (base stops, arm holds where it is).
Needs: the camera mount in config.py, the ORB-SLAM3 build with the 'trackstream' option (rebuild
mono_pipe after updating orbslam/mono_pipe.cc), and FOR26 in FOR26_DIR for the arm's kinematics.
"""
import argparse
import json
import math
import os
import re
import sys
import threading
import time

import cv2
import numpy as np

import arm_grasp as A
import objects as O
import config as C
import geometry as G
import object_locator as L
from camera_source import open_source
from map_run import EndOfStream, FinishRequested, Session, startup
from map_view import MapView
from slam_bridge import SlamBridge


class Abort(Exception):
    pass


# ============================================================ session that keeps the frame + draws overlays
class _Stash:
    """Camera source wrapper that remembers the last frame, so YOLOE sees exactly what SLAM tracked."""

    def __init__(self, src):
        self.src, self.frame = src, None

    def read(self):
        frame, ts = self.src.read()
        self.frame = frame
        return frame, ts

    def close(self):
        self.src.close()


class PickSession(Session):
    overlay = None   # function(img) -> img, drawn on the camera feed before the SLAM header

    def _draw(self, frame, pose, vx, vy, wz):
        if self.overlay is not None and frame is not None:
            frame = self.overlay(frame.copy())
        super()._draw(frame, pose, vx, vy, wz)


def _text(img, lines, y0=72, color=(0, 255, 255)):
    for i, t in enumerate(lines):
        y = y0 + 22 * i
        cv2.putText(img, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(img, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
    return img


# ============================================================ find the object
class AsyncDetector:
    """Runs YOLOE on a worker thread so the drive loop keeps its rate: LeKiwi's watchdog stops the base
    after 0.5 s without a command, and YOLOE on the CPU can take that long by itself. One frame at a time;
    each result comes back with the pose (and turn angle) of the frame it was run on.
    threaded=False (tests): runs in the caller; `latency` polls later the result appears."""

    def __init__(self, det, threaded=True, latency=0):
        self.det, self.threaded, self.latency = det, threaded, latency
        self._job, self._out, self._stop, self._wait = None, None, False, 0
        self._cv = threading.Condition()
        if threaded:
            self._th = threading.Thread(target=self._run, daemon=True)
            self._th.start()

    def submit(self, frame, info, **opts):
        """Start detecting on this frame unless the previous one is still running.
        opts go to det.detect (conf=, near_u=)."""
        if frame is None:
            return
        with self._cv:
            if self._job is not None or self._out is not None:
                return
            self._job = (frame.copy(), info, opts)
            if self.threaded:
                self._cv.notify()
            else:
                self._out, self._job, self._wait = (self.det.detect(frame, **opts), info), None, self.latency

    def _run(self):
        while True:
            with self._cv:
                while self._job is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                frame, info, opts = self._job
            try:
                d = self.det.detect(frame, **opts)
            except Exception as e:                       # keep driving; report it
                print(f"[pick] YOLOE failed on a frame: {e}")
                d = None
            with self._cv:
                self._out, self._job = (d, info), None

    def poll(self):
        """(detection or None, info) once per finished frame, else None."""
        with self._cv:
            if self._wait > 0:
                self._wait -= 1
                return None
            out, self._out = self._out, None
            return out

    def close(self):
        with self._cv:
            self._stop = True
            self._cv.notify()


def _cfg(name, default):
    """Settings added after the first release: older config.py files don't have them."""
    return getattr(C, name, default)


def _wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def find_object(session, det, floor, K, dist, timeout=150.0, sway=True, search=None):
    """Find the object and measure it. Returns ObjectEstimate.result(), or None.

    search (default: same as sway): if the object isn't in view, turn in steps and look at each step.
      While turning the robot also moves sideways, so it circles a point just behind itself. That
      moves the camera sideways as it turns: monocular SLAM can't map new areas from a pure spin.
      When the object shows up, turn to face it.
      If SLAM tracking slips while turning, go back the way it came and search the other way.
    sway: when facing it, stand still and step a little left/right (new viewpoints = more points)
      until enough tracked points lie on the object."""
    if search is None:
        search = sway
    step = _cfg("SEARCH_STEP_DEG", 35.0)
    rate = _cfg("SEARCH_TURN_DEG_S", 12.0)
    orbit = _cfg("SEARCH_ORBIT_R_M", 0.15)
    pause_s = _cfg("SEARCH_PAUSE_S", 1.2)
    cover = _cfg("SEARCH_COVER_DEG", 300.0)      # headings covered; + the 87 deg camera view = all round
    cx, fx = K[0, 2], K[0, 0]

    est = L.ObjectEstimate()
    t0 = time.monotonic()
    S = dict(det=None, mode="look" if search else "measure", mode_t=t0, dir=1.0, turned=0.0, seg0=0.0,
             lo=0.0, hi=0.0, seen=0, last_seen=-1e9, best=0.0, flipped=False, back=(0.0, 0.0),
             centred=0, yaw=None, note="", floor_k=[], err=None, err_turned=0.0, fresh=False, rot_check=0.0, last_wz=0.0, meas0=None,
             floor_pitch=[], sidestepped=False)
    if not hasattr(session, "turn_sign"):
        session.turn_sign = 1.0           # -1 if the base turns the wrong way (found out below)
        session.turn_gain = 1.0           # < 1 if the base turns faster than asked (measured below)
    ad = AsyncDetector(det, threaded=not getattr(det, "sync", False), latency=getattr(det, "latency", 0))

    def go(mode):
        S["mode"], S["mode_t"] = mode, time.monotonic()
        S["centred"], S["fresh"] = 0, False

    def overlay(img):
        d = S["det"]
        if d is not None:
            cnts, _ = cv2.findContours(d.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, (0, 220, 0), 2)
        r = est.result() if est.frames else None
        m = S["mode"]
        what = {"look": "looking", "turn": "searching - turning", "pause": "searching - looking",
                "center": "seen it - turning to face it", "measure": "measuring",
                "recover": "SLAM slipping - going back",
                "sidestep": "lost it - stepping sideways"}.get(m, m)
        lines = [f"looking for '{', '.join(det.names)}'  (best score {det.best_score:.2f}, "
                 f"threshold {det.conf:.2f})",
                 f"{what}   turned {S['turned']:+.0f} deg, covered {S['hi'] - S['lo']:.0f}/{cover:.0f}",
                 f"frames with points on it: {est.frames}/{C.OBJ_MIN_FRAMES}   distinct points: "
                 f"{est.n_distinct()}/{C.OBJ_MIN_POINTS}"]
        if r is not None:
            lines.append(f"centre x={r['centre'][0]*100:.1f} y={r['centre'][1]*100:.1f} cm (floor frame), "
                         f"radius {r['radius']*100:.1f} cm" + ("" if r["axis"] is not None else ", direction ?"))
        return _text(img, lines)

    def finish(result, why=""):
        session.tick(0, 0, 0)
        session.last_find = dict(best_score=float(S["best"]), searched_deg=float(S["hi"] - S["lo"]),
                                 n_points=int(est.n_distinct()), frames=int(est.frames), why=why)
        if result is not None:
            result["floor_k"] = float(np.median(S["floor_k"])) if len(S["floor_k"]) >= 5 else None
            result["floor_pitch"] = float(np.median(S["floor_pitch"])) if len(S["floor_pitch"]) >= 5 else None
        if result is None:
            if S["best"] < det.conf:
                why = why or "never saw it"
                print(f"[pick] {why}: best YOLO score {S['best']:.2f}, threshold {det.conf:.2f} "
                      f"(searched {S['hi'] - S['lo']:.0f} deg of turning)")
            else:
                print(f"[pick] {why or 'saw it, but SLAM tracked too few points on it'} "
                      f"({est.n_distinct()}/{C.OBJ_MIN_POINTS} points, {est.frames}/{C.OBJ_MIN_FRAMES} frames)")
        return result

    session.overlay = overlay
    session.phase = "find"
    pose = session.tick(0, 0, 0)
    try:
        while time.monotonic() - t0 < timeout:
            now = time.monotonic()
            m, tm = S["mode"], now - S["mode_t"]
            vy = wz = 0.0

            # ---------------------------------------------------------------- what to do this tick
            if m == "look":                       # first: stand and look where it already faces
                if S["seen"] >= 2:
                    go("center")
                elif tm > 2.5 and (S["fresh"] or tm > 6.0):
                    S["seg0"] = S["turned"]
                    S["meas0"] = (S["turned"], time.monotonic()) if S["rot_check"] is None else None
                    go("turn")
            elif m == "turn":
                if S["seen"] >= 1:
                    go("center")
                elif abs(S["turned"] - S["seg0"]) >= step:
                    m0 = S["meas0"]                    # (turned, time) once the direction was confirmed
                    dt_m = now - m0[1] if m0 else 0.0
                    measured = abs(S["turned"] - m0[0]) / dt_m if dt_m > 0 else 0.0     # deg/s, from SLAM
                    if dt_m > 0.6 and not 0.75 * rate < measured < 1.3 * rate:
                        g = float(np.clip(session.turn_gain * rate / measured, 0.2, 2.0))
                        print(f"[pick] the base turned at {measured:.0f} deg/s when asked for {rate:.0f} - "
                              f"adjusting turn commands x{g / session.turn_gain:.2f}")
                        session.turn_gain = g
                    go("pause")
                else:
                    wz = S["dir"] * rate
            elif m == "pause":                    # still: sharp images for YOLO
                if S["seen"] >= 2:
                    go("center")
                elif tm > pause_s and (S["fresh"] or tm > 6.0):   # YOLO looked at a still frame
                    if S["hi"] - S["lo"] >= cover:
                        return finish(None, "searched all the way round and never saw it")
                    S["seg0"] = S["turned"]
                    S["meas0"] = (S["turned"], time.monotonic()) if S["rot_check"] is None else None
                    go("turn")
            elif m == "center":
                if S["err"] is None or now - S["last_seen"] > 2.5:
                    if now - S["last_seen"] > 2.5:
                        go("pause")               # lost it (or it was a false hit): keep searching
                else:
                    # the outline is from a frame taken a moment ago: correct for the turning since then
                    err = S["err"] + (S["turned"] - S["err_turned"])      # + = object right of centre
                    if abs(err) < 5.0:
                        if S["fresh"]:
                            S["centred"] += 1
                            S["fresh"] = False
                        if S["centred"] >= 2:
                            go("measure")
                    else:
                        S["centred"] = 0
                        wz = -float(np.clip(0.8 * err, -rate, rate))
                        if abs(wz) < 3.0:
                            wz = math.copysign(3.0, wz)       # below this the base doesn't move
            elif m == "measure":
                if search and now - S["last_seen"] > 4.0 and not S["sidestepped"]:
                    print("[pick] lost sight of it - stepping sideways to see it from another angle")
                    S["sidestepped"] = True
                    go("sidestep")
                elif search and now - S["last_seen"] > 6.0:
                    print("[pick] lost sight of it - searching again")
                    est = L.ObjectEstimate()
                    go("pause")
                elif tm > 20.0 and est.n_distinct() == 0 and now - S["last_seen"] < 3.0:
                    return finish(None, "YOLO sees it but SLAM has no points on it at all - if the start-up "
                                  "printed a scale warning, the map is bad: run again")
                elif (tm > _cfg("MEASURE_MAX_S", 25.0) and est.frames >= 4
                      and est.n_distinct() >= _cfg("OBJ_MIN_POINTS_LATE", 4) and vy == 0.0):
                    print(f"[pick] only {est.n_distinct()} points on it after {tm:.0f} s - using them "
                          "(less certain; a label or tape on it gives SLAM more to track)")
                    return finish(est.result())
                elif sway and tm > 1.5 and not est.ready():   # sway: still, left, still, right ...
                    w = C.WIGGLE_S * (2.0 if tm > 12.0 else 1.0)  # still short of points: bigger steps
                    phase = (tm - 1.5) % (4 * w)
                    vy = C.WIGGLE_SPEED_MPS if phase < w else (
                        -C.WIGGLE_SPEED_MPS if 2 * w <= phase < 3 * w else 0.0)
            elif m == "sidestep":                 # ~20 cm to the left, facing the same way, then look again
                if S["seen"] >= 1 and tm > 1.0:
                    go("center")
                elif tm < _cfg("SIDESTEP_M", 0.20) / 0.06:
                    vy = 0.06
                else:
                    S["last_seen"] = now          # give "look" its full time before searching
                    go("look")
            elif m == "recover":                  # retrace the last turn until SLAM is happy again
                if pose.ok:
                    if S["flipped"]:
                        return finish(None, "SLAM can't track either way round here")
                    S["dir"], S["flipped"] = -S["dir"], True
                    print("[pick] tracking back - searching the other way round")
                    go("pause")
                elif tm < 4.0:
                    vy, wz = -S["back"][0], -S["back"][1]

            if m in ("turn", "center", "recover") and wz:
                vy = orbit * math.radians(wz)     # circle a point behind the robot: camera moves sideways

            # ---------------------------------------------------------------- move, look, measure
            pose = session.tick(0.0, vy, session.turn_sign * session.turn_gain * wz)
            if pose.state == 4:
                raise RuntimeError("SLAM tracking LOST while looking - the map restarted. Run again.")
            if pose.ok:
                yaw = math.degrees(floor.base_pose(pose.Twc)[2])
                if S["yaw"] is not None:
                    dyaw = _wrap180(yaw - S["yaw"])
                    S["turned"] += dyaw
                    S["lo"], S["hi"] = min(S["lo"], S["turned"]), max(S["hi"], S["turned"])
                    w_prev = S["last_wz"]                     # the command that made this turn
                    if abs(w_prev) >= 3.0 and S["rot_check"] is not None:   # does it turn the way it's told?
                        S["rot_check"] += dyaw * math.copysign(1.0, w_prev)
                        if S["rot_check"] > 10:
                            S["rot_check"] = None             # yes
                            if S["mode"] == "turn":
                                S["meas0"] = (S["turned"], time.monotonic())
                        elif S["rot_check"] < -10:
                            session.turn_sign = -session.turn_sign
                            S["rot_check"] = 0.0
                            print("[pick] the base turned the OPPOSITE way to the command - correcting for it. "
                                  "To fix it for good: BASE_SIGN_THETA = -1 in config.py")
                S["yaw"] = yaw
                if wz:
                    S["back"] = (vy, wz)
            elif S["mode"] in ("turn", "center", "pause") and search:
                print(f"[pick] SLAM {pose.state_name} while turning - stopping and going back")
                go("recover")
            S["last_wz"] = wz

            if pose.ok and pose.tracked is not None and len(pose.tracked) and S["mode"] != "recover":
                Tfc = floor.camera_pose(pose.Twc)            # floor check: scale + camera tilt, no wheels
                fc = L.floor_check(floor.points(pose.tracked), Tfc[:3, 3], C.CAM_HEIGHT_M, Tfc[:2, 2])
                if fc is not None:
                    S["floor_k"].append(fc[0])
                    S["floor_pitch"].append(fc[1])
            if pose.ok:
                opts = {}
                if S["err"] is not None and now - S["last_seen"] < 8.0:
                    # seen it recently: keep following it with a lower threshold, near where it should be
                    # now (an end-on bottle scores far lower than a side-on one)
                    e = S["err"] + (S["turned"] - S["err_turned"])
                    if abs(e) < 50:
                        opts = dict(conf=max(0.05, _cfg("YOLO_FOLLOW_FACTOR", 0.5) * det.conf),
                                    near_u=cx + fx * math.tan(math.radians(e)))
                ad.submit(session.source.frame, (pose, S["turned"], time.monotonic()), **opts)
            out = ad.poll()
            if out is not None:
                d, (dpose, d_turned, d_t) = out
                S["det"] = d
                S["best"] = max(S["best"], det.best_score)
                S["fresh"] = S["fresh"] or d_t >= S["mode_t"]
                if d is not None:
                    S["seen"] += 1
                    S["last_seen"] = d_t
                    u = float(np.nonzero(d.mask)[1].mean())
                    S["err"], S["err_turned"] = math.degrees(math.atan((u - cx) / fx)), d_turned
                    if dpose.tracked is not None:
                        surf, cam, axis = L.process_frame(d, dpose.tracked, dpose.Twc, floor, K, dist)
                        if surf is not None:
                            est.add(surf, cam, axis)
                else:
                    S["seen"] = 0
            if est.ready() and vy == 0.0 and wz == 0.0 and S["mode"] == "measure":
                return finish(est.result())
        return finish(est.result() if est.ready() else None, "ran out of time")
    finally:
        ad.close()
        session.overlay = None


def show_prompt(session, lines):
    """Put a message on the camera window (the question itself is asked in the terminal)."""
    frame = session.source.frame
    if frame is None:
        return
    img = frame.copy()
    cv2.rectangle(img, (0, img.shape[0] - 30 - 26 * len(lines)), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (10, img.shape[0] - 18 - 26 * (len(lines) - 1 - i)), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 255, 255), 2)
    cv2.imshow("lekiwi map_run", img)
    cv2.waitKey(1)


# ============================================================ corrections fitted from the tests
# tools/calibrate_from_tests.py fits these from your measured test data; pick_run applies them.
PERCEPTION_CORR = None    # measured -> true: p_true = s * R(theta) @ p + t   (camera side)
ARM_CORR = None           # sent -> reached: p_reached = s * R(theta) @ p + t, height + dz0 + dz1 * (x - 0.25)


def _corr_file(name):
    return os.path.join(C.REPO_DIR, name)


def load_corrections(enabled=True):
    global PERCEPTION_CORR, ARM_CORR
    PERCEPTION_CORR = ARM_CORR = None
    if not enabled:
        return
    for name in ("perception_correction.json", "arm_correction.json"):
        try:
            with open(_corr_file(name)) as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        if name.startswith("perception"):
            PERCEPTION_CORR = d
        else:
            ARM_CORR = d
        print(f"[pick] using {name}: {d.get('summary', '')}")


def _rot(theta_deg):
    c, s = math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg))
    return np.array([[c, -s], [s, c]])


def to_base(point_xy, vec_xy, floor, pose, raw=False):
    """Floor-frame point / direction -> the robot's CURRENT base frame (= the arm's IK frame in x, y),
    with the fitted perception correction applied unless raw=True."""
    bx, by, yaw = floor.base_pose(pose.Twc)
    c, s = math.cos(-yaw), math.sin(-yaw)
    R = np.array([[c, -s], [s, c]])
    p = R @ (np.asarray(point_xy, float) - [bx, by])
    v = None if vec_xy is None else R @ np.asarray(vec_xy, float)
    if PERCEPTION_CORR is not None and not raw:
        Rc = _rot(PERCEPTION_CORR["theta_deg"])
        p = PERCEPTION_CORR["scale"] * Rc @ p + np.asarray(PERCEPTION_CORR["t_m"], float)
        v = None if v is None else Rc @ v
    return p, v


def arm_command(xy, vec=None):
    """Where to SEND the arm so it really reaches xy (inverse of the fitted arm correction)."""
    xy = np.asarray(xy, float)
    if ARM_CORR is None:
        return xy, vec
    Rc = _rot(ARM_CORR["theta_deg"])
    cmd = Rc.T @ (xy - np.asarray(ARM_CORR["t_m"], float)) / ARM_CORR["scale"]
    return cmd, (None if vec is None else Rc.T @ np.asarray(vec, float))


def arm_floor_z(floor_z, x_m):
    """Floor height to plan with, so the fingertip really ends up the planned height above the floor."""
    if ARM_CORR is None:
        return floor_z
    dz = ARM_CORR.get("dz0_m", 0.0) + ARM_CORR.get("dz1", 0.0) * (x_m - 0.25)
    return floor_z - dz


# ============================================================ drive up to it
def approach(session, floor, centre_floor_xy, timeout=40.0, trim=None, reach_x=None, surface_floor_xy=None):
    """Holonomic drive (no turning: find_object already turned to face it) until the object sits at
    REACH_TARGET in the base frame (reach_x: this object's own distance, from app/objects.py).
    trim: the saved aim correction (measured + trim = where it really is).
    surface_floor_xy: the object's measured FRONT surface. Driving stops when that comes within
    APPROACH_MIN_GAP_M of the camera, even short of the target, so a big object (box, bag) is never pushed."""
    gap = _cfg("APPROACH_MIN_GAP_M", 0.05)
    target = np.array([C.REACH_TARGET_X_M if reach_x is None else reach_x, C.REACH_TARGET_Y_M])
    if trim is not None:
        target = target - trim
    session.phase = "approach"
    good, t0 = 0, time.monotonic()
    pose = session.tick(0, 0, 0)
    first, _ = to_base(centre_floor_xy, None, floor, pose)
    if np.linalg.norm(first) > 2.0:
        raise RuntimeError(f"the object seems {np.linalg.norm(first):.1f} m away - too far to trust; move closer")
    while time.monotonic() - t0 < timeout:
        if not pose.ok:
            session.tick(0, 0, 0)
            raise RuntimeError(f"SLAM tracking {pose.state_name} while driving - stopped")
        c_b, _ = to_base(centre_floor_xy, None, floor, pose)
        e = c_b - target
        if surface_floor_xy is not None and e[0] > -C.REACH_TOL_M:
            s_b, _ = to_base(surface_floor_xy, None, floor, pose)
            if s_b[0] - C.CAM_OFFSET_X_M < gap:              # front of the object nearly at the camera
                session.tick(0, 0, 0)
                print(f"[pick] stopped driving: the object's front is {(s_b[0] - C.CAM_OFFSET_X_M)*100:.0f} cm "
                      f"from the camera (its middle is {c_b[0]*100:.0f} cm out, aimed for {target[0]*100:.0f})")
                return
        if np.linalg.norm(e) < C.REACH_TOL_M:
            good += 1
            if good >= 3:
                session.tick(0, 0, 0)
                return
        else:
            good = 0
        v = 0.8 * e
        n = np.linalg.norm(v)
        if n > C.APPROACH_SPEED_MPS:
            v *= C.APPROACH_SPEED_MPS / n
        pose = session.tick(float(v[0]), float(v[1]), 0.0)
    session.tick(0, 0, 0)
    print(f"[pick] stopped driving after {timeout:.0f} s without settling at the spot - carrying on from here")


# ============================================================ one-time gripper calibration
def calibrate_gripper():
    from robot_io import LeKiwiIO

    kin = A.CourseKinematics()
    robot = LeKiwiIO()
    robot.connect()
    if not robot.direct:
        raise SystemExit("--calibrate-gripper needs the USB (LEKIWI_PORT) setup to switch the arm's motors off.")
    mover = A.ArmMover(robot)
    try:
        input("\nThe arm will go LIMP. Hold it, then press ENTER... ")
        robot.robot.bus.disable_torque(robot.robot.arm_motors)
        zs = []
        for i in range(2):
            input(f"\n{i + 1}/2: touch the FLOOR with the tip of the FIXED finger (the one that does not move). "
                  "Hold still, press ENTER... ")
            p, _ = kin.fk(mover.read())
            zs.append(float(p[2]))
            print(f"   fingertip z = {p[2] * 100:.1f} cm")
        while True:
            input("\nNow hold the gripper pointing STRAIGHT DOWN a few cm above the floor, jaws a little open. "
                  "ENTER... ")
            q = mover.read()
            p, d = kin.fk(q)
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, -d[2]))))
            if tilt < 20:
                break
            print(f"   the finger is {tilt:.0f} deg from vertical - point it straighter down and try again")
        side = ""
        while side not in ("f", "b", "l", "r"):
            side = input("Looking down from above: on which side of the FIXED finger is the MOVING jaw?\n"
                         "  f = further from the robot, b = toward the robot, l = robot's left, r = robot's right > "
                         ).strip().lower()[:1]
        w = {"f": [1.0, 0, 0], "b": [-1.0, 0, 0], "l": [0, 1.0, 0], "r": [0, -1.0, 0]}[side]
        w = np.asarray(w) - (np.asarray(w) @ d) * d
        w /= np.linalg.norm(w)
        R = np.column_stack([kin.rotate_dir(q, e) for e in np.eye(3)])
        jaw0 = R.T @ w
        check = A.jaw_dir(kin, q, jaw0)
        assert np.allclose(check, w, atol=1e-6), (check, w)
        data = dict(floor_z_ik=float(np.mean(zs)), jaw_dir0=jaw0.tolist(),
                    kinematics=dict(fk=kin.fk_source, ik=kin.ik_source), measured=time.strftime("%Y-%m-%d %H:%M"))
        with open(C.GRIPPER_CALIB_FILE, "w") as f:
            json.dump(data, f, indent=2)
        print(f"\nSaved {C.GRIPPER_CALIB_FILE}: floor at z = {np.mean(zs) * 100:.1f} cm in the IK frame "
              f"(touches differ by {abs(zs[0] - zs[1]) * 1000:.0f} mm), moving jaw on the '{side}' side.")
    finally:
        input("\nSupport the arm - the motors switch OFF next. ENTER... ")
        robot.disconnect()



def startup_problem(scale, info, pose):
    """Reason the start-up map can't be trusted, or None. A monocular start sometimes 'succeeds' on a bad
    guess: the strafe then shows up as turning, and the scale comes out absurd."""
    if info.get("method") != "strafe":
        return None
    rot = info.get("rotation_during_strafe_deg", 0.0)
    if rot > _cfg("STARTUP_MAX_ROT_DEG", 8.0):
        return f"it saw {rot:.0f} deg of turning during a straight sideways strafe"
    lo, hi = _cfg("STARTUP_SCALE_RANGE", (0.03, 5.0))
    if not lo <= scale <= hi:
        return f"scale {scale:.3g} m per SLAM unit is impossible (expect roughly 0.1-2)"
    if pose is not None and pose.n_points < _cfg("STARTUP_MIN_POINTS", 150):
        return f"only {pose.n_points} tracked points"
    return None


# ============================================================ aim checks: arm alone, and arm + camera
def _trim_file():
    return _cfg("GRASP_TRIM_FILE", os.path.join(C.REPO_DIR, "grasp_trim.json"))


def load_trim():
    """Aim correction (x forward, y left, metres) added to every measured object position."""
    try:
        with open(_trim_file()) as f:
            return np.array(json.load(f)["trim_xy_m"], float)
    except (OSError, KeyError, ValueError):
        return np.zeros(2)


def save_trim(trim):
    with open(_trim_file(), "w") as f:
        json.dump(dict(trim_xy_m=[float(trim[0]), float(trim[1])], saved=time.strftime("%Y-%m-%d %H:%M")), f,
                  indent=2)


def point_down_at(kin, mover, xyz, start5, hold_gripper):
    """Fingertip straight down at xyz (IK frame), via a point 6 cm higher. Returns the IK error in m."""
    down = np.array([0.0, 0.0, -1.0])
    hi, _, _ = kin.solve(np.r_[xyz[:2], xyz[2] + 0.06], down, np.asarray(start5, float))
    q, perr, _ = kin.solve(np.asarray(xyz, float), down, hi)
    mover.move_to(np.r_[hi, hold_gripper], settle=False)
    mover.move_to(np.r_[q, hold_gripper])
    return perr, hi


def parse_numbers(text):
    """Numbers from what was typed, forgiving about the form: '25 -10', '25,-10', 'x=25 y=-10 cm', and the
    long minus signs that come along when a value is copied from a web page or a chat (−10, –10)."""
    t = text.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-").replace(",", " ")
    return [float(v.replace(" ", "")) for v in re.findall(r"[-+]?\s*(?:\d+(?:\.\d+)?|\.\d+)", t)]


def ask_numbers(prompt, n):
    """Ask until n numbers are typed. Returns the list, or None if ENTER was pressed alone."""
    while True:
        text = input(prompt)
        if not text.strip():
            return None
        v = parse_numbers(text)
        if len(v) == n:
            return v
        print(f"      need {n} number{'s' if n > 1 else ''} separated by spaces, e.g. "
              + {1: "'5'", 2: "'25 -10'", 3: "'52 -8 60'"}[n] + " - try again")


TOUCH_GRID_CM = [(20, 0), (25, 0), (30, 0), (25, 10), (25, -10), (30, 10), (30, -10)]


def touch_test(points_cm):
    """Arm only, no camera: put the fingertip 1 cm above the floor at each (x, y) in the IK frame and ask
    where it really is (ruler). Results are added to runs/arm_touch.csv for the evaluation report."""
    import csv
    from robot_io import LeKiwiIO

    gcal = A.load_gripper_calib()
    kin = A.CourseKinematics()
    robot = LeKiwiIO()
    robot.connect()
    os.makedirs(C.RUNS_DIR, exist_ok=True)
    path = os.path.join(C.RUNS_DIR, "arm_touch.csv")
    header = ["time", "target_x_cm", "target_y_cm", "measured_x_cm", "measured_y_cm", "err_x_cm", "err_y_cm",
              "err_cm", "ik_err_mm", "measured_height_cm"]
    if os.path.exists(path):                       # older file without the height column: add it
        with open(path) as f:
            old_rows = list(csv.reader(f))
        if old_rows and "measured_height_cm" not in old_rows[0]:
            with open(path, "w", newline="") as f:
                csv.writer(f).writerows([header] + [r + [""] for r in old_rows[1:]])
    new = not os.path.exists(path)
    try:
        rest6 = np.array([robot.arm_hold[k] for k in A.ARM_KEYS])
        mover = A.ArmMover(robot)
        with open(path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(header)
            for x_cm, y_cm in points_cm:
                target = np.array([x_cm / 100, y_cm / 100, gcal["floor_z_ik"] + 0.01])
                print(f"\n[touch] next: fingertip to x={x_cm:.1f} y={y_cm:.1f} cm, 1 cm above the floor. "
                      "Clear the floor there.")
                if input("ENTER to move, s = skip this point, q = stop > ").strip().lower() in ("s", "q"):
                    continue
                perr, hi = point_down_at(kin, mover, target, rest6[:5], C.GRIPPER_CLOSED)
                print(f"[touch] there (IK says within {perr * 1000:.0f} mm). Measure on the floor from the point right "
                      "under the arm's turning joint:\n"
                      f"        target {x_cm:.1f} cm straight ahead, {y_cm:.1f} cm to the robot's left "
                      "(negative = right)")
                print("        and its height: the fingertip should be 1 cm above the floor (0 = touching it)")
                ans = ask_numbers("[touch] where is it really? 'x y height' in cm, e.g. '24.5 -10.3 0.5' "
                                  "(ENTER = exactly on target) > ", 3)
                mx, my, mz = ans if ans else (x_cm, y_cm, 1.0)
                ex, ey = mx - x_cm, my - y_cm
                w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), x_cm, y_cm, mx, my, round(ex, 2), round(ey, 2),
                            round(math.hypot(ex, ey), 2), round(perr * 1000, 1), mz])
                f.flush()
                print(f"[touch] error {math.hypot(ex, ey):.1f} cm (x {ex:+.1f}, y {ey:+.1f}), height {mz:.1f} cm "
                      f"(wanted 1.0) - saved to {path}")
                if mz <= 0.2:
                    print("[touch] it's on the floor, so it's at least 1 cm lower than the model thinks. "
                          "Grasps aim 1.5 cm up, so they may scrape.\n        If several points do this, run "
                          "--calibrate-gripper again (it re-measures the floor).")
                mover.move_to(np.r_[hi, C.GRIPPER_CLOSED], settle=False)
        mover.move_to(rest6)
    finally:
        robot.disconnect()


# ============================================================ scale from the floor (no wheels)
def floor_scale_fix(session, floor, T_ref, scale, T_bc, seconds=4.0):
    """The start-up strafe measures the scale with the wheels, and slipping wheels make every distance
    wrong. The camera's real height above the floor (CAM_HEIGHT_M) is a second, wheel-free ruler: SLAM's
    floor points should come out exactly that far below the camera. Stand still a few seconds, measure
    how far off that is, and rescale. Needs some texture on the floor; otherwise the scale is kept."""
    ks, t0 = [], time.monotonic()
    pose = session.tick(0, 0, 0)
    while time.monotonic() - t0 < seconds:
        if pose.ok and pose.tracked is not None and len(pose.tracked):
            Tfc = floor.camera_pose(pose.Twc)
            fc = L.floor_check(floor.points(pose.tracked), Tfc[:3, 3], C.CAM_HEIGHT_M, Tfc[:2, 2])
            if fc is not None:
                ks.append(fc[0])
        pose = session.tick(0, 0, 0)
    if len(ks) < 5:
        print("[startup] floor scale check: not enough points on the floor - keeping the wheel scale "
              "(a few pieces of tape or paper on the floor in front of the robot fix this)")
        return scale, floor
    k = float(np.median(ks))
    if not 0.4 < k < 2.5:
        print(f"[startup] floor scale check says distances are x{k:.2f} - too far off to trust; keeping the wheel "
              "scale. Check CAM_HEIGHT_M in config.py.")
        return scale, floor
    if abs(k - 1) < 0.03:
        print(f"[startup] floor scale check: distances within {100 * abs(k - 1):.0f}% - scale is fine")
        return scale, floor
    new = scale / k
    print(f"[startup] floor scale check: the wheel scale made distances {100 * (k - 1):+.0f}% off -> corrected "
          f"({scale:.4f} -> {new:.4f} m per SLAM unit)")
    return new, G.FloorFrame(T_ref, new, T_bc)


# ============================================================ teaching a grasp by hand
def teach_grasp(robot, kin, gcal, name, centre_cmd, floor_z, park_x, holding, rest6):
    """The person holds the limp arm in the grasp pose around the object; it is saved relative to where the
    camera measured the object, so later picks repeat it wherever the object is."""
    mover = A.ArmMover(robot)
    mover.move_to(np.r_[np.asarray(rest6)[:5], C.GRIPPER_OPEN], timeout=3)
    print(f"\n[teach] Teaching how to grab the {name}. Don't move the object or the robot from now on.")
    input("[teach] The arm will go LIMP. Hold it, then press ENTER... ")
    robot.robot.bus.disable_torque(robot.robot.arm_motors)
    try:
        input("[teach] Put the gripper where it should grab, exactly as it should hold it: the fixed finger and\n"
              "        the open jaw on either side of the part to grip. You can squeeze the jaw shut to check.\n"
              "        Hold still, ENTER... ")
        q6 = mover.read()
    finally:
        input("[teach] Hold the arm - the motors come back ON next, holding where it is. ENTER... ")
        cur = mover.read()
        robot.arm_hold.update({k: float(v) for k, v in zip(A.ARM_KEYS, cur)})
        robot.send(0, 0, 0)
        robot.robot.bus.enable_torque(robot.robot.arm_motors)
    data, path = O.teach_from_pose(name, kin, q6[:5], gcal["jaw_dir0"], centre_cmd, floor_z, park_x, holding)
    tip, f = kin.fk(q6[:5])
    print(f"[teach] saved {path}:\n"
          f"        fingertip {data['offset_towards_m']*100:+.1f} cm beyond / {data['offset_left_m']*100:+.1f} cm left "
          f"of the measured middle, {data['tip_above_floor_m']*100:.1f} cm above the floor, finger "
          f"{math.degrees(math.acos(max(-1.0, min(1.0, -f[2])))):.0f} deg from straight down")
    mover = A.ArmMover(robot)
    mover.move_to(np.r_[q6[:5], C.GRIPPER_OPEN], timeout=1.5)        # let go of it
    back, _, _ = kin.solve(tip - 0.06 * f, f, q6[:5])                 # straight back out along the finger
    mover.move_to(np.r_[back, C.GRIPPER_OPEN], settle=False)
    mover.move_to(np.r_[np.asarray(rest6)[:5], C.GRIPPER_OPEN])
    return data


# ============================================================ evaluation helpers
def object_label(word):
    """The object's name for the report: the first name in the prompt ('tissue box, box' -> 'tissue box')."""
    return word.split(",")[0].strip().lower()


def ask_truth():
    """Ground truth typed by the person: [x, y, angle or None]. None if skipped."""
    print("[eval] The robot is standing still. Measure the object's MIDDLE now (the centre of the floor area it\n"
          "       covers), from the point on the floor right under the arm's turning joint:\n"
          "       x = cm straight ahead,  y = cm to the robot's LEFT (right = negative).\n"
          "       Optional angle = which way its LONG side points: 0 = straight away from the robot, 90 = across,\n"
          "       far end turned toward the robot's left (+) or right (-). Leave it out for round/square things.")
    while True:
        text = input("[eval] type 'x y' or 'x y angle', e.g. '52 -8' or '52 -8 60'  (ENTER = skip) > ")
        if not text.strip():
            return None
        v = parse_numbers(text)
        if len(v) in (2, 3):
            return v + [None] * (3 - len(v))
        print("      need 2 or 3 numbers separated by spaces - try again")


def truth_errors(est_xy, est_axis, truth):
    """Measurement errors against the typed truth. Across = perpendicular to the bottle (what the jaws need),
    along = along it (doesn't matter much for a grasp)."""
    tx, ty, ta = (list(truth) + [None])[:3]
    t = np.array([tx, ty]) / 100
    d = np.asarray(est_xy, float) - t
    out = dict(true_x_cm=tx, true_y_cm=ty, true_angle_deg=ta, true_range_cm=float(np.linalg.norm(t) * 100),
               err_x_cm=float(d[0] * 100), err_y_cm=float(d[1] * 100), err_dist_cm=float(np.linalg.norm(d) * 100),
               err_across_cm=None, err_along_cm=None, err_angle_deg=None)
    if ta is None:
        return out
    a = math.radians(ta)
    out.update(err_across_cm=float(d @ [-math.sin(a), math.cos(a)] * 100),
               err_along_cm=float(d @ [math.cos(a), math.sin(a)] * 100))
    if est_axis is not None:
        ea = math.degrees(math.atan2(est_axis[1], est_axis[0]))
        out["err_angle_deg"] = float((ea - ta + 90) % 180 - 90)
    return out


class Recorder:
    """Writes every frame shown in the robot's window to an .mp4 (for the website / slides)."""

    def __init__(self, path, fps=15):
        self.path, self.fps, self.w, self.size, self.n = path, fps, None, None, 0

    def write(self, img):
        if img is None or img.ndim != 3:
            return
        if self.w is None:
            self.size = (img.shape[1], img.shape[0])
            self.w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size)
        if (img.shape[1], img.shape[0]) != self.size:
            img = cv2.resize(img, self.size)
        self.w.write(img)
        self.n += 1

    def close(self):
        if self.w is not None:
            self.w.release()
            print(f"[pick] video: {self.path} ({self.n / self.fps:.0f} s)")


# ============================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate-gripper", action="store_true", help="one-time gripper measurement, then exit")
    ap.add_argument("--word", default=None, help="what to pick (asked if not given)")
    ap.add_argument("--no-arm", action="store_true", help="find, approach and plan, but never move the arm")
    ap.add_argument("--no-search", action="store_true", help="don't turn to look for it; only look straight ahead")
    ap.add_argument("--no-approach", action="store_true", help="never drive toward the object")
    ap.add_argument("--no-map-view", action="store_true")
    ap.add_argument("--touch", nargs=2, type=float, metavar=("X_CM", "Y_CM"),
                    help="arm-only aim check: fingertip to x, y cm (from the arm's base) and stop; measure it")
    ap.add_argument("--no-reapproach", action="store_true",
                    help="drive up once only (as before), even if the close-up says it's off")
    ap.add_argument("--reset-trim", action="store_true", help="forget the saved aim correction")
    ap.add_argument("--touch-grid", action="store_true", help="arm-only check at 7 points, logged for the report")
    ap.add_argument("--eval", action="store_true",
                    help="evaluation trial: asks for the measured truth, records the aim check instead of applying it")
    ap.add_argument("--record", action="store_true", help="save the robot's window as runs/<run>/view.mp4")
    ap.add_argument("--teach", action="store_true",
                    help="after measuring the object, hold the limp arm in the pose that grabs it; saved as this "
                         "object's grasp (app/grasps/<object>.json) and repeated around the object from then on")
    ap.add_argument("--untaught", action="store_true", help="ignore taught grasps (use the built-in ones)")
    ap.add_argument("--no-floor-scale", action="store_true",
                    help="keep the wheel-measured scale (skip the floor-based correction after start-up)")
    ap.add_argument("--practice", action="store_true",
                    help="practice run: everything works as usual but it is saved under runs/practice-*, "
                         "which the report and the calibration never read")
    ap.add_argument("--no-correction", action="store_true",
                    help="ignore perception_correction.json / arm_correction.json (raw, uncorrected behaviour)")
    args = ap.parse_args()

    if args.calibrate_gripper:
        return calibrate_gripper()
    if args.touch:
        return touch_test([tuple(args.touch)])
    if args.touch_grid:
        return touch_test(TOUCH_GRID_CM)
    if args.reset_trim and os.path.exists(_trim_file()):
        os.remove(_trim_file())
        print("[pick] aim correction cleared")

    load_corrections(enabled=not args.no_correction)
    C.validate(robot=True)
    if not C.mount_known():
        raise SystemExit("Set CAM_HEIGHT_M / CAM_TILT_DEG / CAM_OFFSET_X_M in config.py: positions need the mount.")
    gcal = None if args.no_arm and not os.path.exists(C.GRIPPER_CALIB_FILE) else A.load_gripper_calib()
    kin = A.CourseKinematics()
    K, dist = L.load_intrinsics(C.SLAM_SETTINGS)
    print("[pick] loading YOLOE...")
    det = L.Detector()
    word = args.word or input("What should I pick up? > ").strip() or "water bottle"
    det.set_target(word)

    run_dir = os.path.join(C.RUNS_DIR, ("practice-" if args.practice else "pick-") + time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    if args.practice:
        print("\n*** PRACTICE RUN - saved under runs/practice-*, never used by the report or the calibration ***\n")
    from robot_io import LeKiwiIO

    robot = slam = source = session = rec = None
    log = []

    def save_log():
        with open(os.path.join(run_dir, "picks.json"), "w") as f:
            json.dump(log, f, indent=2)

    if args.record:
        rec = Recorder(os.path.join(run_dir, "view.mp4"))
        _imshow = cv2.imshow

        def imshow(name, img):
            rec.write(img)
            _imshow(name, img)
        cv2.imshow = imshow
    try:
        robot = LeKiwiIO()
        robot.connect()
        rest6 = np.array([robot.arm_hold[k] for k in A.ARM_KEYS])
        map_every = 0 if args.no_map_view else C.MAP_VIEW_EVERY
        slam = SlamBridge(C.MONO_PIPE, C.VOCAB, C.SLAM_SETTINGS, run_dir, map_every=map_every, track_points=True)
        source = _Stash(open_source(C.FRONT_CAMERA, slam.width, slam.height, robot=robot))
        for slam_try in range(1, 4):
            session = PickSession(source, slam, robot, run_dir, map_view=MapView() if map_every else None)
            scale, T_ref, info = startup(session)
            bad = startup_problem(scale, info, session.last_pose)
            if bad is None:
                break
            print(f"\n[startup] SLAM's start went wrong: {bad}.\n"
                  "          Everything measured from this map would be nonsense, so SLAM restarts (~20 s).\n"
                  "          Point the camera at something textured 0.5-2 m away (furniture, boxes, a "
                  "poster), not a blank wall, not mostly floor, not something very far.")
            if slam_try == 3:
                raise RuntimeError("SLAM started badly 3 times - fix the view (see above) and run again")
            session.close()
            slam.close()
            sub = os.path.join(run_dir, f"slam-retry{slam_try}")
            os.makedirs(sub, exist_ok=True)
            slam = SlamBridge(C.MONO_PIPE, C.VOCAB, C.SLAM_SETTINGS, sub, map_every=map_every, track_points=True)
        session.scale = scale
        startup_info = dict(scale=float(scale), rotation_deg=info.get("rotation_during_strafe_deg"),
                            tracked_points=int(session.last_pose.n_points) if session.last_pose else None,
                            slam_restarts=slam_try - 1)
        opts = dict(eval=args.eval, no_search=args.no_search, no_approach=args.no_approach,
                    no_reapproach=args.no_reapproach, no_arm=args.no_arm, cam_offset_x=C.CAM_OFFSET_X_M,
                    cam_tilt=C.CAM_TILT_DEG, yolo_conf=C.YOLO_CONF,
                    perception_correction=PERCEPTION_CORR is not None, arm_correction=ARM_CORR is not None)
        T_bc = G.T_base_cam(C.CAM_HEIGHT_M, C.CAM_TILT_DEG, C.CAM_OFFSET_X_M, C.CAM_OFFSET_Y_M)
        floor = G.FloorFrame(T_ref, scale, T_bc)
        if not args.no_floor_scale:
            scale, floor = floor_scale_fix(session, floor, T_ref, scale, T_bc)
            session.scale = scale
            startup_info["scale_after_floor_fix"] = float(scale)

        def esc():
            if (cv2.waitKey(1) & 0xFF) in (27, ord("x")):
                raise Abort()

        while True:
            trial = dict(trial=len(log) + 1, word=word, object=object_label(word), run=os.path.basename(run_dir),
                         time=time.strftime("%Y-%m-%d %H:%M:%S"), startup=startup_info, options=opts,
                         outcome="not found")
            t_trial = time.monotonic()
            profile = O.profile_for(trial["object"], use_taught=not args.untaught)
            trial["grasp"] = profile["grasp"]
            print(f"\n[pick] looking for '{word}' (grasp: {profile['grasp']}) - keep the arm and people out of "
                  "the camera's view")
            res = find_object(session, det, floor, K, dist, search=not args.no_search)
            if res is not None and res["end_on"] and not args.no_approach and profile["grasp"] == "lying":
                print(f"[pick] can't tell which way it lies yet (outline agreement {res['axis_agree']:.2f}, points "
                      f"{res['points_length']*100:.0f} x {res['points_width']*100:.0f} cm) - stepping "
                      f"{_cfg('ENDON_STEP_M', 0.25)*100:.0f} cm sideways to look from another angle")
                pose, _, _ = session.move_for(0, 0.06, 0, _cfg("ENDON_STEP_M", 0.25) / 0.06,
                                              stop_when=lambda p: not p.ok)
                if pose.ok:
                    res = find_object(session, det, floor, K, dist, search=not args.no_search)
                else:
                    print(f"[pick] SLAM {pose.state_name} while stepping sideways")
            trial["t_find_s"] = round(time.monotonic() - t_trial, 1)
            trial["find"] = getattr(session, "last_find", None)
            if res is None:
                print("[pick] not found. Try more light, a label on it, a few words (\"water bottle, bottle\") "
                      "or a lower YOLO_CONF in config.py.")
            elif res["end_on"] and not args.no_arm and profile["grasp"] == "lying":
                trial["outcome"] = "end-on (no direction)"
                print("[pick] can't tell which way it lies, so no grasp. What it measured:\n"
                      f"        outline direction in {res['axis_frames']}/{res['frames']} frames, agreement "
                      f"{res['axis_agree']:.2f} (needs 0.5)\n"
                      f"        tracked points on it spread {res['points_length']*100:.0f} cm x "
                      f"{res['points_width']*100:.0f} cm (needs >= 10 cm long, 2x longer than wide)\n"
                      "      If it really points at the camera, turn it sideways. If it's sideways already: "
                      "more light, a label or tape on it, and check CAM_HEIGHT_M / CAM_TILT_DEG in config.py.")
            else:
                ax1 = None if res["end_on"] else res["axis"]
                c1, a1 = to_base(res["centre"][:2], ax1, floor, session.last_pose)
                c1r, a1r = to_base(res["centre"][:2], ax1, floor, session.last_pose, raw=True)
                trial["first"] = dict(x_cm=float(c1[0] * 100), y_cm=float(c1[1] * 100),
                                      angle_deg=float(math.degrees(math.atan2(a1[1], a1[0]))) if a1 is not None
                                      else None, radius_cm=float(res["radius"] * 100), n_points=int(res["n_points"]),
                                      frames=int(res["frames"]), axis_source=res.get("axis_source"),
                                      axis_agree=float(res.get("axis_agree", 0.0)), floor_k=res.get("floor_k"),
                                      floor_pitch=res.get("floor_pitch"), raw_x_cm=float(c1r[0] * 100),
                                      raw_y_cm=float(c1r[1] * 100),
                                      raw_angle_deg=float(math.degrees(math.atan2(a1r[1], a1r[0])))
                                      if a1r is not None else None)
                print(f"[pick] measured from here: middle x={c1[0]*100:.1f} y={c1[1]*100:.1f} cm, lying at "
                      + (f"{trial['first']['angle_deg']:.0f} deg" if a1 is not None else "? deg"))
                if args.eval:
                    show_prompt(session, ["EVAL: measure the object now - answer in the TERMINAL"])
                    truth = ask_truth()
                    if truth is not None:
                        trial["first_truth"] = truth_errors(c1, a1, truth)
                        e = trial["first_truth"]
                        print(f"[eval] error {e['err_dist_cm']:.1f} cm"
                              + (f" (across it {e['err_across_cm']:+.1f}, along {e['err_along_cm']:+.1f})"
                                 if e["err_across_cm"] is not None else "")
                              + (f", angle {e['err_angle_deg']:+.0f} deg" if e["err_angle_deg"] is not None else ""))
                t_app = time.monotonic()
                if not args.no_approach:
                    target = np.array([profile["reach_x_m"], C.REACH_TARGET_Y_M])
                    n_tries = 1 if args.no_reapproach else 3
                    for attempt in range(n_tries):
                        approach(session, floor, res["centre"][:2], trim=load_trim(), reach_x=profile["reach_x_m"],
                                 surface_floor_xy=res["surface"][:2])
                        print("[pick] in reach - measuring again from up close (15 s at most, no swaying)")
                        res2 = find_object(session, det, floor, K, dist, timeout=15, sway=False)
                        if res2 is not None and not res2["end_on"]:
                            res = res2
                            print("[pick] using the close-up measurement")
                        else:
                            print(f"[pick] close-up measurement failed (YOLO best score {det.best_score:.2f}); "
                                  "using the earlier one - the robot's own motion is tracked by SLAM")
                            break
                        c_now, _ = to_base(res["centre"][:2], None, floor, session.last_pose)
                        off = float(np.linalg.norm(c_now + load_trim() - target))
                        if off <= _cfg("REAPPROACH_TOL_M", 0.025):
                            break
                        if attempt < n_tries - 1:
                            print(f"[pick] up close it is {off*100:.1f} cm from the best spot for the arm "
                                  f"(x={c_now[0]*100:.1f} y={c_now[1]*100:.1f} cm) - driving again")
                trial["t_approach_s"] = round(time.monotonic() - t_app, 1)
                k = res.get("floor_k")
                if k is not None:
                    print(f"[pick] floor check: SLAM puts the camera {k * C.CAM_HEIGHT_M * 100:.1f} cm above the "
                          f"floor (real {C.CAM_HEIGHT_M * 100:.1f}) -> distances {100 * (k - 1):+.0f}%"
                          + ("   <- scale looks off" if abs(k - 1) > 0.08 else ""))
                tp = res.get("floor_pitch")
                if tp is not None:
                    print(f"[pick] floor check: the floor looks tilted {tp:+.1f} deg straight ahead"
                          + (f"   <- CAM_TILT_DEG looks off: try CAM_TILT_DEG = {C.CAM_TILT_DEG + tp:.1f}"
                             if abs(tp) > 1.5 else " (camera tilt OK)"))
                if k is None and tp is None:
                    print("[pick] floor check: not enough points on the floor (plain floor) - no scale/tilt check")
                c_b, a_b = to_base(res["centre"][:2], None if res["end_on"] else res["axis"], floor,
                                   session.last_pose)
                print(f"[pick] '{word}': centre x={c_b[0]*100:.1f} y={c_b[1]*100:.1f} cm from the base centre, "
                      f"radius {res['radius']*100:.1f} cm, {res['n_points']} points over {res['frames']} frames, "
                      + (f"direction {math.degrees(math.atan2(a_b[1], a_b[0])):.0f} deg" if a_b is not None
                         else "direction unknown"))
                entry = trial
                entry.update(centre_base=c_b.tolist(), axis_base=a_b.tolist() if a_b is not None else None,
                             radius=res["radius"], n_points=res["n_points"], frames=res["frames"],
                             floor_k=res.get("floor_k"), floor_pitch=res.get("floor_pitch"),
                             scale=getattr(session, "scale", None), outcome="measured")
                trim = load_trim()
                if args.teach and gcal is not None and not args.no_arm:
                    c_t, _ = arm_command(c_b + trim)
                    teach_grasp(robot, kin, gcal, trial["object"], c_t, arm_floor_z(gcal["floor_z_ik"], c_b[0]),
                                c_b[0], profile.get("holding", "ask"), rest6)
                    profile = O.profile_for(trial["object"])
                    trial["grasp"] = profile["grasp"]
                    trial["taught_now"] = True
                    print("[teach] now let it try the taught grasp on its own (ENTER), or skip (anything else).")
                lying = profile["grasp"] == "lying"
                if gcal is not None and a_b is None and lying:
                    print("[pick] no direction for this object, so no grasp plan (measuring only)")
                while gcal is not None and (a_b is not None or not lying):
                    c_plan = c_b + trim
                    if np.any(trim):
                        print(f"[pick] aim correction {trim[0]*100:+.1f} cm forward, {trim[1]*100:+.1f} cm left "
                              f"-> aiming at x={c_plan[0]*100:.1f} y={c_plan[1]*100:.1f} cm")
                    print("[pick] planning the grasp (a few seconds)...")
                    show_prompt(session, ["Planning the grasp... watch the TERMINAL"])
                    t_plan = time.monotonic()
                    c_cmd, a_cmd = arm_command(c_plan, a_b)
                    fz = arm_floor_z(gcal["floor_z_ik"], c_plan[0])
                    if ARM_CORR is not None:
                        print(f"[pick] arm correction: sending it to x={c_cmd[0]*100:.1f} y={c_cmd[1]*100:.1f} cm, "
                              f"floor {100 * (fz - gcal['floor_z_ik']):+.1f} cm, to really reach the target")
                    if lying:
                        plan, why = A.plan_lying_grasp(kin, c_cmd, a_cmd / np.linalg.norm(a_cmd), res["radius"], fz,
                                                       rest6, gcal["jaw_dir0"])
                    else:
                        s_b, _ = to_base(res["surface"][:2], None, floor, session.last_pose)
                        s_cmd, _ = arm_command(s_b + trim)
                        plan, why = O.plan_for(profile, kin, dict(
                            centre=c_cmd, surface=s_cmd, radius=res["radius"],
                            axis=None if a_cmd is None else a_cmd / np.linalg.norm(a_cmd)), fz, rest6, gcal["jaw_dir0"])
                    entry["t_plan_s"] = round(time.monotonic() - t_plan, 1)
                    if plan is None:
                        entry["outcome"] = "no grasp plan"
                        entry["no_plan_reason"] = why
                        print(f"[pick] no grasp: {why}")
                        show_prompt(session, ["No grasp - reason in the TERMINAL"])
                        break
                    print(f"[pick] grasp: fingertip at x={plan['tip'][0]*100:.1f} y={plan['tip'][1]*100:.1f} "
                          f"z={plan['tip'][2]*100:.1f} cm (IK frame), wrist roll {plan['roll']:.0f} deg, jaws "
                          f"{plan['misalign_deg']:.0f} deg off the planned closing direction")
                    if lying:
                        print("[pick] finger tilt from vertical: " + ", ".join(
                            f"{n} {t:.0f} deg" for n, t in plan["tilts"].items())
                              + f"; straight down from {plan['approach_m']*100:.0f} cm above")
                    else:
                        print(f"[pick] {profile['grasp']}: {plan['describe']}; finger off its planned direction: "
                              + ", ".join(f"{n} {t:.0f} deg" for n, t in plan["tilts"].items())
                              + f"; final approach {plan['approach_m']*100:.0f} cm")
                    entry["plan"] = dict(tip=plan["tip"].tolist(), roll=plan["roll"], trim=trim.tolist())
                    if args.no_arm:
                        entry["outcome"] = "measured (no arm)"
                        print("[pick] --no-arm: not moving the arm")
                        break
                    show_prompt(session, ["Grasp planned. Answer in the TERMINAL:",
                                          "ENTER = pick up, p = point at it first, other = skip"])
                    ans = input("ENTER = pick it up, p = point at the middle of it first (aim check), "
                                "anything else = skip > ").strip().lower()
                    mover = A.ArmMover(robot, check=esc)
                    if ans == "p":
                        try:
                            q = dict(plan["path"])
                            if "over" in q:
                                mover.move_to(np.r_[q["over"], C.GRIPPER_CLOSED], settle=False)
                            if lying:
                                top = fz + 2 * res["radius"] + 0.03
                                _, hi = point_down_at(kin, mover, np.r_[c_cmd, top], q["above"], C.GRIPPER_OPEN)
                            else:
                                mover.move_to(np.r_[q["above"], C.GRIPPER_OPEN], settle=True)
                                hi = q["above"]
                                print("[pick] the arm is at the START of its final approach - it would now move "
                                      f"{plan['approach_m']*100:.0f} cm straight in and close.")
                            print("[pick] the fingertip is 3 cm above where it thinks the MIDDLE of the bottle is, "
                                  "jaws open and turned the way they will close.\n"
                                  "      Stand behind the robot and look straight down. The jaws should close ACROSS "
                                  "the bottle;\n      if they're turned along it, the direction is wrong (say so). "
                                  "How far off is the fingertip?")
                            ansd = ask_numbers("      type 'FORWARD LEFT' in cm, e.g. '3 -1' = 3 cm too far forward "
                                               "and 1 cm too far right. ENTER = spot on > ", 2) or []
                            mover.move_to(np.r_[hi, C.GRIPPER_OPEN], settle=False)
                            if "over" in q:
                                mover.move_to(np.r_[q["over"], C.GRIPPER_OPEN], settle=False)
                            mover.move_to(rest6)
                            off = np.array(ansd) / 100 if len(ansd) == 2 else np.zeros(2)
                            entry.setdefault("aim_checks_cm", []).append([float(off[0] * 100), float(off[1] * 100)])
                            if args.eval:
                                print(f"[eval] aim error recorded: {np.linalg.norm(off)*100:.1f} cm (not applied in "
                                      "--eval, so the numbers stay honest). ENTER next = pick it up.")
                                continue
                            if len(ansd) == 2:
                                trim = trim - off
                                save_trim(trim)
                                print(f"[pick] saved aim correction: {trim[0]*100:+.1f} cm forward, "
                                      f"{trim[1]*100:+.1f} cm left ({_trim_file()}); planning again")
                                continue
                        except Abort:
                            print("[pick] stopped (Esc). The arm holds where it is.")
                            mover.send(mover.read())
                            break
                        except ValueError:
                            print("[pick] didn't understand that - no correction saved")
                        continue
                    if ans == "":
                        try:
                            t_g = time.monotonic()
                            g = A.run_grasp(mover, plan, rest6)
                            entry["t_grasp_s"] = round(time.monotonic() - t_g, 1)
                            entry["gripper_reading"] = float(g)
                            if profile.get("holding") == "ask":
                                print(f"[pick] gripper reads {g:.1f} (too thin a grip to tell from that)")
                                show_prompt(session, ["Did it lift it? Answer in the TERMINAL"])
                                a2 = ""
                                while a2 not in ("y", "n", "t"):
                                    a2 = input(f"[pick] did it lift the {trial['object']}? y = yes, n = no"
                                               + (", t = only the tissue came out" if profile["grasp"] ==
                                                  "tissue_pinch" else "") + " > ").strip().lower()[:1]
                                holding = a2 == "y"
                                entry["outcome"] = {"y": "picked up", "n": "missed",
                                                    "t": "tissue pulled out"}[a2]
                            else:
                                holding = g > C.GRIPPER_CLOSED + C.GRIPPER_HOLD_MARGIN
                                print(f"[pick] gripper reads {g:.1f} -> {'HOLDING it!' if holding else 'empty: missed'}")
                                entry["outcome"] = "picked up" if holding else "missed"
                            entry["holding"] = bool(holding)
                            mover.move_to(np.r_[rest6[:5], C.GRIPPER_CLOSED])
                            if input("ENTER = put it back down, k = keep holding > ").strip().lower() != "k":
                                t_p = time.monotonic()
                                A.put_back(mover, plan, rest6)
                                entry["t_putdown_s"] = round(time.monotonic() - t_p, 1)
                        except Abort:
                            entry["outcome"] = "stopped (Esc)"
                            print("[pick] stopped (Esc). The arm holds where it is.")
                            mover.send(mover.read())
                    else:
                        entry["outcome"] = "skipped"
                    break
            trial["t_total_s"] = round(time.monotonic() - t_trial, 1)
            if args.eval:
                note = input(f"[eval] trial {trial['trial']}: {trial['outcome']}. A note for the report "
                             "(e.g. 'missed short', 'knocked it'), ENTER = none > ").strip()
                if note:
                    trial["note"] = note
            log.append(trial)
            save_log()
            show_prompt(session, ["Answer in the TERMINAL: next object?"])
            nxt = input("\nNext object (ENTER = same, q = quit) > ").strip()
            if nxt.lower() == "q":
                break
            if nxt:
                word = nxt
                det.set_target(word)
    except (KeyboardInterrupt, FinishRequested):
        print("\n[pick] finishing")
    except EndOfStream:
        print("[pick] end of video")
    finally:
        if robot is not None:
            robot.disconnect()
        if slam is not None:
            slam.close()
        if source is not None:
            source.close()
        if session is not None:
            session.close()
        if rec is not None:
            rec.close()
        cv2.destroyAllWindows()
        save_log()
        print(f"[pick] log: {run_dir}/picks.json")


if __name__ == "__main__":
    sys.exit(main())
