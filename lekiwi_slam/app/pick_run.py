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
import sys
import threading
import time

import cv2
import numpy as np

import arm_grasp as A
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


def to_base(point_xy, vec_xy, floor, pose):
    """Floor-frame point / direction -> the robot's CURRENT base frame (= the arm's IK frame in x, y)."""
    bx, by, yaw = floor.base_pose(pose.Twc)
    c, s = math.cos(-yaw), math.sin(-yaw)
    R = np.array([[c, -s], [s, c]])
    p = R @ (np.asarray(point_xy, float) - [bx, by])
    v = None if vec_xy is None else R @ np.asarray(vec_xy, float)
    return p, v


# ============================================================ drive up to it
def approach(session, floor, centre_floor_xy, timeout=40.0, trim=None):
    """Holonomic drive (no turning: find_object already turned to face it) until the object sits at
    REACH_TARGET in the base frame. trim: the saved aim correction (measured + trim = where it really is)."""
    target = np.array([C.REACH_TARGET_X_M, C.REACH_TARGET_Y_M])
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
    raise RuntimeError("did not reach the object in time")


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


def touch_test(x_cm, y_cm):
    """Arm only, no camera: put the fingertip 1 cm above the floor at (x, y) in the IK frame, so the arm's
    own accuracy can be checked with a ruler."""
    from robot_io import LeKiwiIO

    gcal = A.load_gripper_calib()
    kin = A.CourseKinematics()
    robot = LeKiwiIO()
    robot.connect()
    try:
        rest6 = np.array([robot.arm_hold[k] for k in A.ARM_KEYS])
        mover = A.ArmMover(robot)
        target = np.array([x_cm / 100, y_cm / 100, gcal["floor_z_ik"] + 0.01])
        print(f"[touch] fingertip to x={x_cm:.1f} y={y_cm:.1f} cm, 1 cm above the floor. Clear the floor there.")
        input("ENTER to move > ")
        perr, hi = point_down_at(kin, mover, target, rest6[:5], C.GRIPPER_CLOSED)
        print(f"[touch] there (IK says within {perr * 1000:.0f} mm). Now measure on the floor, from the point right "
              "under the arm's turning joint (centre of its base plate):\n"
              f"        should be {x_cm:.1f} cm straight ahead and {y_cm:.1f} cm to the robot's left (negative = right)")
        input("ENTER = back to rest > ")
        mover.move_to(np.r_[hi, C.GRIPPER_CLOSED], settle=False)
        mover.move_to(rest6)
    finally:
        robot.disconnect()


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
    args = ap.parse_args()

    if args.calibrate_gripper:
        return calibrate_gripper()
    if args.touch:
        return touch_test(*args.touch)
    if args.reset_trim and os.path.exists(_trim_file()):
        os.remove(_trim_file())
        print("[pick] aim correction cleared")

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

    run_dir = os.path.join(C.RUNS_DIR, "pick-" + time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    from robot_io import LeKiwiIO

    robot = slam = source = session = None
    log = []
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
        floor = G.FloorFrame(T_ref, scale, G.T_base_cam(C.CAM_HEIGHT_M, C.CAM_TILT_DEG, C.CAM_OFFSET_X_M,
                                                         C.CAM_OFFSET_Y_M))

        def esc():
            if (cv2.waitKey(1) & 0xFF) in (27, ord("x")):
                raise Abort()

        while True:
            print(f"\n[pick] looking for '{word}' - keep the arm and people out of the camera's view")
            res = find_object(session, det, floor, K, dist, search=not args.no_search)
            if res is not None and res["end_on"] and not args.no_approach:
                print(f"[pick] can't tell which way it lies yet (outline agreement {res['axis_agree']:.2f}, points "
                      f"{res['points_length']*100:.0f} x {res['points_width']*100:.0f} cm) - stepping "
                      f"{_cfg('ENDON_STEP_M', 0.25)*100:.0f} cm sideways to look from another angle")
                pose, _, _ = session.move_for(0, 0.06, 0, _cfg("ENDON_STEP_M", 0.25) / 0.06,
                                              stop_when=lambda p: not p.ok)
                if pose.ok:
                    res = find_object(session, det, floor, K, dist, search=not args.no_search)
                else:
                    print(f"[pick] SLAM {pose.state_name} while stepping sideways")
            if res is None:
                print("[pick] not found. Try more light, a label on it, a few words (\"water bottle, bottle\") "
                      "or a lower YOLO_CONF in config.py.")
            elif res["end_on"]:
                print("[pick] can't tell which way it lies, so no grasp. What it measured:\n"
                      f"        outline direction in {res['axis_frames']}/{res['frames']} frames, agreement "
                      f"{res['axis_agree']:.2f} (needs 0.5)\n"
                      f"        tracked points on it spread {res['points_length']*100:.0f} cm x "
                      f"{res['points_width']*100:.0f} cm (needs >= 10 cm long, 2x longer than wide)\n"
                      "      If it really points at the camera, turn it sideways. If it's sideways already: "
                      "more light, a label or tape on it, and check CAM_HEIGHT_M / CAM_TILT_DEG in config.py.")
            else:
                if not args.no_approach:
                    target = np.array([C.REACH_TARGET_X_M, C.REACH_TARGET_Y_M])
                    n_tries = 1 if args.no_reapproach else 3
                    for attempt in range(n_tries):
                        approach(session, floor, res["centre"][:2], trim=load_trim())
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
                c_b, a_b = to_base(res["centre"][:2], res["axis"], floor, session.last_pose)
                print(f"[pick] '{word}': centre x={c_b[0]*100:.1f} y={c_b[1]*100:.1f} cm from the base centre, "
                      f"radius {res['radius']*100:.1f} cm, {res['n_points']} points over {res['frames']} frames, "
                      f"direction {math.degrees(math.atan2(a_b[1], a_b[0])):.0f} deg")
                entry = dict(word=word, centre_base=c_b.tolist(), axis_base=a_b.tolist(), radius=res["radius"],
                             n_points=res["n_points"], frames=res["frames"], floor_k=res.get("floor_k"),
                             floor_pitch=res.get("floor_pitch"), scale=getattr(session, "scale", None))
                trim = load_trim()
                while gcal is not None:
                    c_plan = c_b + trim
                    if np.any(trim):
                        print(f"[pick] aim correction {trim[0]*100:+.1f} cm forward, {trim[1]*100:+.1f} cm left "
                              f"-> aiming at x={c_plan[0]*100:.1f} y={c_plan[1]*100:.1f} cm")
                    print("[pick] planning the grasp (a few seconds)...")
                    show_prompt(session, ["Planning the grasp... watch the TERMINAL"])
                    plan, why = A.plan_lying_grasp(kin, c_plan, a_b, res["radius"], gcal["floor_z_ik"], rest6,
                                                   gcal["jaw_dir0"])
                    if plan is None:
                        print(f"[pick] no grasp: {why}")
                        show_prompt(session, ["No grasp - reason in the TERMINAL"])
                        break
                    print(f"[pick] grasp: fingertip at x={plan['tip'][0]*100:.1f} y={plan['tip'][1]*100:.1f} "
                          f"z={plan['tip'][2]*100:.1f} cm (IK frame), wrist roll {plan['roll']:.0f} deg, jaws "
                          f"{plan['misalign_deg']:.0f} deg off square to the bottle")
                    print("[pick] finger tilt from vertical: " + ", ".join(
                        f"{n} {t:.0f} deg" for n, t in plan["tilts"].items())
                          + f"; straight down from {plan['approach_m']*100:.0f} cm above")
                    entry["plan"] = dict(tip=plan["tip"].tolist(), roll=plan["roll"], trim=trim.tolist())
                    if args.no_arm:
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
                            top = gcal["floor_z_ik"] + 2 * res["radius"] + 0.03
                            _, hi = point_down_at(kin, mover, np.r_[c_plan, top], q["above"], C.GRIPPER_OPEN)
                            print("[pick] the fingertip is 3 cm above where it thinks the MIDDLE of the bottle is, "
                                  "jaws open and turned the way they will close.\n"
                                  "      Stand behind the robot and look straight down. The jaws should close ACROSS "
                                  "the bottle;\n      if they're turned along it, the direction is wrong (say so). "
                                  "How far off is the fingertip?")
                            ansd = input("      type 'FORWARD LEFT' in cm, e.g. '3 -1' = 3 cm too far forward and "
                                         "1 cm too far right. ENTER = spot on > ").split()
                            mover.move_to(np.r_[hi, C.GRIPPER_OPEN], settle=False)
                            if "over" in q:
                                mover.move_to(np.r_[q["over"], C.GRIPPER_OPEN], settle=False)
                            mover.move_to(rest6)
                            if len(ansd) == 2:
                                off = np.array([float(ansd[0]), float(ansd[1])]) / 100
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
                            g = A.run_grasp(mover, plan, rest6)
                            holding = g > C.GRIPPER_CLOSED + C.GRIPPER_HOLD_MARGIN
                            print(f"[pick] gripper reads {g:.1f} -> {'HOLDING it!' if holding else 'empty: missed'}")
                            entry["holding"] = bool(holding)
                            mover.move_to(np.r_[rest6[:5], C.GRIPPER_CLOSED])
                            if input("ENTER = put it back down, k = keep holding > ").strip().lower() != "k":
                                A.put_back(mover, plan, rest6)
                        except Abort:
                            print("[pick] stopped (Esc). The arm holds where it is.")
                            mover.send(mover.read())
                    break
                log.append(entry)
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
        cv2.destroyAllWindows()
        with open(os.path.join(run_dir, "picks.json"), "w") as f:
            json.dump(log, f, indent=2)
        print(f"[pick] log: {run_dir}/picks.json")


if __name__ == "__main__":
    sys.exit(main())
