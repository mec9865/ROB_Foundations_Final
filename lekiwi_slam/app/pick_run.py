#!/usr/bin/env python3
"""Type an object's name: LeKiwi finds it (YOLOE + ORB-SLAM3), drives up to it and picks it up.
No hand-taught positions: YOLOE outlines the object, the points ORB-SLAM3 tracks inside that outline
give its 3D position in metres (scale from the start-up strafe), and the grasp is computed from the
object's position, size and direction. Made for objects LYING on the floor (e.g. a bottle on its side).

  python app/pick_run.py --calibrate-gripper        ONCE: floor height + which side the moving jaw is on
  python app/pick_run.py                             start-up strafe + scale, then type a word and pick
  python app/pick_run.py --word "water bottle"       skip the question
  python app/pick_run.py --no-arm                    find + approach + plan the grasp, the arm stays still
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
def find_object(session, det, floor, K, dist, timeout=90.0, sway=True):
    """Stand (and, with sway, move sideways a little for new viewpoints) until enough tracked points
    lie on the object. Returns ObjectEstimate.result() or None on timeout."""
    est = L.ObjectEstimate()
    state = {"det": None}

    def overlay(img):
        d = state["det"]
        if d is not None:
            cnts, _ = cv2.findContours(d.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, (0, 220, 0), 2)
        r = est.result() if est.frames else None
        lines = [f"looking for '{', '.join(det.names)}'  (best score {det.best_score:.2f})",
                 f"frames with points on it: {est.frames}/{C.OBJ_MIN_FRAMES}   distinct points: "
                 f"{est.n_distinct()}/{C.OBJ_MIN_POINTS}"]
        if r is not None:
            lines.append(f"centre x={r['centre'][0]*100:.1f} y={r['centre'][1]*100:.1f} cm (floor frame), "
                         f"radius {r['radius']*100:.1f} cm" + ("" if r["axis"] is not None else ", direction ?"))
        return _text(img, lines)

    session.overlay = overlay
    session.phase = "find"
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < timeout:
            t = time.monotonic() - t0
            vy = 0.0
            if sway and t > 3.0 and not est.ready():      # sway: still, left, still, right ...
                phase = (t - 3.0) % (4 * C.WIGGLE_S)
                vy = C.WIGGLE_SPEED_MPS if phase < C.WIGGLE_S else (
                    -C.WIGGLE_SPEED_MPS if 2 * C.WIGGLE_S <= phase < 3 * C.WIGGLE_S else 0.0)
            pose = session.tick(0.0, vy, 0.0)
            d = det.detect(session.source.frame)
            state["det"] = d
            if d is not None and pose.ok and pose.tracked is not None:
                surf, cam, axis = L.process_frame(d, pose.tracked, pose.Twc, floor, K, dist)
                if surf is not None:
                    est.add(surf, cam, axis)
            if pose.state == 4:
                raise RuntimeError("SLAM tracking LOST while looking - the map restarted. Run again.")
            if est.ready() and vy == 0.0:
                session.tick(0, 0, 0)
                return est.result()
        session.tick(0, 0, 0)
        return est.result() if est.ready() else None
    finally:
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
def approach(session, floor, centre_floor_xy, timeout=40.0):
    """Holonomic drive (no turning: monocular SLAM dislikes pure rotation) until the object sits at
    REACH_TARGET in the base frame."""
    target = np.array([C.REACH_TARGET_X_M, C.REACH_TARGET_Y_M])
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


# ============================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate-gripper", action="store_true", help="one-time gripper measurement, then exit")
    ap.add_argument("--word", default=None, help="what to pick (asked if not given)")
    ap.add_argument("--no-arm", action="store_true", help="find, approach and plan, but never move the arm")
    ap.add_argument("--no-approach", action="store_true", help="never drive toward the object")
    ap.add_argument("--no-map-view", action="store_true")
    args = ap.parse_args()

    if args.calibrate_gripper:
        return calibrate_gripper()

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
        session = PickSession(source, slam, robot, run_dir, map_view=MapView() if map_every else None)
        scale, T_ref, info = startup(session)
        session.scale = scale
        floor = G.FloorFrame(T_ref, scale, G.T_base_cam(C.CAM_HEIGHT_M, C.CAM_TILT_DEG, C.CAM_OFFSET_X_M,
                                                         C.CAM_OFFSET_Y_M))

        def esc():
            if (cv2.waitKey(1) & 0xFF) in (27, ord("x")):
                raise Abort()

        while True:
            print(f"\n[pick] looking for '{word}' - keep the arm and people out of the camera's view")
            res = find_object(session, det, floor, K, dist)
            if res is None:
                print("[pick] not found with enough tracked points. Try more light, a textured label, or another word.")
            elif res["end_on"]:
                print("[pick] it seems to point straight at the camera (can't tell its direction). "
                      "Turn it sideways and try again.")
            else:
                if not args.no_approach:
                    approach(session, floor, res["centre"][:2])
                    print("[pick] in reach - measuring again from up close (15 s at most, no swaying)")
                    res2 = find_object(session, det, floor, K, dist, timeout=15, sway=False)
                    if res2 is not None and not res2["end_on"]:
                        res = res2
                        print("[pick] using the close-up measurement")
                    else:
                        print(f"[pick] close-up measurement failed (YOLO best score {det.best_score:.2f}); "
                              "using the first measurement - the robot's own motion is tracked by SLAM")
                c_b, a_b = to_base(res["centre"][:2], res["axis"], floor, session.last_pose)
                print(f"[pick] '{word}': centre x={c_b[0]*100:.1f} y={c_b[1]*100:.1f} cm from the base centre, "
                      f"radius {res['radius']*100:.1f} cm, {res['n_points']} points over {res['frames']} frames, "
                      f"direction {math.degrees(math.atan2(a_b[1], a_b[0])):.0f} deg")
                entry = dict(word=word, centre_base=c_b.tolist(), axis_base=a_b.tolist(), radius=res["radius"],
                             n_points=res["n_points"], frames=res["frames"])
                if gcal is not None:
                    print("[pick] planning the grasp (a few seconds)...")
                    show_prompt(session, ["Planning the grasp... watch the TERMINAL"])
                    plan, why = A.plan_lying_grasp(kin, c_b, a_b, res["radius"], gcal["floor_z_ik"], rest6,
                                                   gcal["jaw_dir0"])
                    if plan is None:
                        print(f"[pick] no grasp: {why}")
                        show_prompt(session, ["No grasp - reason in the TERMINAL"])
                    else:
                        print(f"[pick] grasp: fingertip at x={plan['tip'][0]*100:.1f} y={plan['tip'][1]*100:.1f} "
                              f"z={plan['tip'][2]*100:.1f} cm (IK frame), wrist roll {plan['roll']:.0f} deg, jaws "
                              f"{plan['misalign_deg']:.0f} deg off square to the bottle, tilt {plan['tilt_deg']:.0f} deg")
                        entry["plan"] = dict(tip=plan["tip"].tolist(), roll=plan["roll"])
                        show_prompt(session, ["Grasp planned. Answer in the TERMINAL:",
                                              "ENTER = pick it up, anything else = skip"])
                        if args.no_arm:
                            print("[pick] --no-arm: not moving the arm")
                        if not args.no_arm and input("ENTER = pick it up, anything else = skip > ").strip() == "":
                            mover = A.ArmMover(robot, check=esc)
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
