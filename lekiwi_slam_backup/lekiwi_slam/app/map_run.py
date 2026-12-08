#!/usr/bin/env python3
"""Build a map with ORB-SLAM3 from the LeKiwi front camera.

  python app/map_run.py                      # robot: start-up strafe + scale, then drive with the keyboard
  python app/map_run.py --skip-startup       # robot, no automatic strafe (use SCALE_OVERRIDE or no metric map)
  python app/map_run.py --no-robot           # front camera only, move it by hand
  python app/map_run.py --source usb:1       # another camera on this laptop, by hand (no robot)
  python app/map_run.py --source run1.mkv    # offline, recorded video

The camera comes from FRONT_CAMERA in config.py: "usb:N" (plugged into this computer) or "lekiwi"
(through lekiwi_host on a Pi). The motors are reached over USB (LEKIWI_PORT, the course setup) or
through lekiwi_host (LEKIWI_IP). The robot is used whenever the source is the front camera,
unless --no-robot is given.

The window shows the camera feed with a live map panel beside it (top view of the map points,
your path and the camera; press v for a side view). --viewer also opens ORB-SLAM3's own 3D viewer.

Keys in the camera window (robot mode):
  w/s forward/back   a/d strafe left/right   q/e turn left/right   space stop   x or Esc finish
  v  switch the map panel between top and side view (any mode)
Ctrl-C in the terminal also stops the robot and saves.

Outputs in runs/<timestamp>/: poses.csv, map_points.ply (SLAM units), KeyFrameTrajectory.txt,
orbslam.log, summary.json and, when the scale and camera mount are known,
map_points_floor.ply (metres, floor frame) and map_topdown.png.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import cv2
import numpy as np

import config as C
import geometry as G
from camera_source import open_source
from map_view import MapView
from slam_bridge import LOST, OK, SlamBridge, quat_to_R


class EndOfStream(Exception):
    pass


class FinishRequested(Exception):
    pass


class Session:
    """One loop step = read a frame, track it, send the base command, log, draw."""

    def __init__(self, source, slam, robot, run_dir, map_view=None):
        self.source, self.slam, self.robot = source, slam, robot
        self.map_view = map_view       # map_view.MapView or None: live map panel beside the camera
        self.scale = None              # metres per SLAM unit once known (labels the map panel)
        self.paths = [[]]              # camera positions while tracking OK, one list per OK stretch
        self.phase = "start"
        self.last_pose = None
        self.key = -1
        self._csv_file = open(os.path.join(run_dir, "poses.csv"), "w", newline="")
        self.csv = csv.writer(self._csv_file)
        self.csv.writerow(["t", "phase", "seq", "state", "n_points", "tx", "ty", "tz", "qw", "qx", "qy", "qz",
                           "cmd_vx", "cmd_vy", "cmd_wz_deg"])

    def tick(self, vx=0.0, vy=0.0, wz_deg=0.0):
        frame, ts = self.source.read()
        if frame is None:
            raise EndOfStream()
        pose = self.slam.step(frame, ts)
        if self.robot is not None:
            self.robot.send(vx, vy, wz_deg)
        self.last_pose = pose
        if pose.ok:
            self.paths[-1].append(pose.t.copy())
        elif self.paths[-1]:
            self.paths.append([])          # tracking dropped: start a new path segment
        self.csv.writerow([f"{ts:.4f}", self.phase, pose.seq, pose.state, pose.n_points,
                           *(f"{v:.6f}" for v in pose.t), *(f"{v:.6f}" for v in pose.quat),
                           f"{vx:.3f}", f"{vy:.3f}", f"{wz_deg:.2f}"])
        self._draw(frame, pose, vx, vy, wz_deg)
        if self.key in (ord("x"), 27):
            raise FinishRequested()
        if self.key == ord("v") and self.map_view is not None:
            self.map_view.next_view()
        return pose

    def _draw(self, frame, pose, vx, vy, wz):
        img = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        color = (0, 180, 0) if pose.ok else ((0, 165, 255) if pose.state != LOST else (0, 0, 255))
        cv2.rectangle(img, (0, 0), (img.shape[1], 52), (0, 0, 0), -1)
        cv2.putText(img, f"{self.phase}  SLAM {pose.state_name}  pts {pose.n_points}", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(img, f"cmd vx {vx:+.2f} vy {vy:+.2f} wz {wz:+.0f}   [wasd qe, space stop, x finish]", (8, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        if self.map_view is not None:
            panel = self.map_view.render(getattr(self.slam, "map_points", None), self.paths, pose.Twc,
                                         pose.ok, size=img.shape[0], scale=self.scale)
            img = np.hstack([img, panel])
        cv2.imshow("lekiwi map_run", img)
        self.key = cv2.waitKey(1) & 0xFF

    def move_for(self, vx, vy, wz, duration, stop_when=None):
        """Drive at a fixed velocity for `duration` s, or until stop_when(pose) is true.
        Returns (pose, seconds the command was active, stopped_early)."""
        t_start = time.monotonic()
        pose, early = None, False
        while time.monotonic() - t_start < duration:
            pose = self.tick(vx, vy, wz)
            if stop_when is not None and stop_when(pose):
                early = True
                break
        pose = self.tick(0, 0, 0)          # the stop command
        return pose, time.monotonic() - t_start, early

    def hold(self, seconds):
        t_end = time.monotonic() + seconds
        pose = self.tick()
        while time.monotonic() < t_end:
            pose = self.tick()
        return pose

    def close(self):
        self._csv_file.close()


def startup(session):
    """Strafe until monocular SLAM initializes, then strafe a known distance to measure the scale.
    Returns (scale_m_per_unit or None, reference Twc, info dict)."""
    v = C.INIT_STRAFE_SPEED_MPS
    print("\n=== Start-up ===")
    print(f"The robot will strafe up to {C.INIT_MAX_DIST_M:.1f} m LEFT, then {C.SCALE_STRAFE_DIST_M:.1f} m RIGHT.")
    print("Clear that space, point the camera at a well-lit, cluttered scene (no blank walls).")
    input("Press Enter to start (Ctrl-C to abort)... ")

    direction = +1
    for attempt in range(1, C.INIT_ATTEMPTS + 1):
        side = "left" if direction > 0 else "right"
        session.phase = f"init {attempt}/{C.INIT_ATTEMPTS}"
        session.hold(0.5)
        print(f"[startup] attempt {attempt}: strafing {side} until SLAM initializes")
        _, _, initialized = session.move_for(0, direction * v, 0, C.INIT_MAX_DIST_M / v, stop_when=lambda p: p.ok)
        pose = session.hold(C.SETTLE_S)
        if not initialized or not pose.ok:
            print(f"[startup] no initialization (state {pose.state_name}); trying the other way")
            direction = -direction
            continue
        print(f"[startup] SLAM initialized, {pose.n_points} tracked points")

        if C.SCALE_OVERRIDE:
            print(f"[startup] using SCALE_OVERRIDE = {C.SCALE_OVERRIDE}")
            return C.SCALE_OVERRIDE, pose.Twc, {"method": "override"}

        session.phase = "scale strafe"
        T_ref = pose.Twc.copy()
        p0 = pose.t.copy()
        _, active_s, lost = session.move_for(0, -direction * v, 0, C.SCALE_STRAFE_DIST_M / v,
                                             stop_when=lambda p: not p.ok)
        pose = session.hold(C.SETTLE_S)
        if lost or not pose.ok:
            print(f"[startup] tracking dropped during the scale strafe ({pose.state_name}); retrying")
            direction = -direction
            continue

        commanded = v * active_s
        slam_dist = float(np.linalg.norm(pose.t - p0))
        try:
            scale = G.strafe_scale(commanded, C.ODOM_FACTOR_Y, slam_dist)
        except ValueError as e:
            print(f"[startup] {e}; retrying")
            continue
        rel = np.linalg.inv(T_ref) @ pose.Twc
        rot_deg = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(rel[:3, :3]) - 1) / 2))))
        info = {"method": "strafe", "commanded_m": commanded, "odom_factor_y": C.ODOM_FACTOR_Y,
                "slam_units": slam_dist, "rotation_during_strafe_deg": rot_deg}
        print(f"[startup] scale = {scale:.4f} m per SLAM unit "
              f"({commanded * C.ODOM_FACTOR_Y:.3f} m / {slam_dist:.4f} units)")
        if rot_deg > 5:
            print(f"[startup] warning: SLAM saw {rot_deg:.1f} deg of rotation during a pure strafe. "
                  "The scale may be off; check BASE_SIGN_* and the calibration.")
        return scale, T_ref, info

    raise RuntimeError(
        "SLAM did not initialize. Check: calibration values in the yaml, a textured well-lit scene, "
        "focus fixed, and that the camera isn't seeing mostly floor. See runs/*/orbslam.log."
    )


def teleop(session, robot):
    session.phase = "mapping"
    print("\n=== Mapping === drive with w/a/s/d (move), q/e (turn) in the camera window; x to finish.")
    print("Tips: move slowly, turn while moving rather than spinning in place, return to the start to close the loop.")
    keymap = {
        ord("w"): (C.TELEOP_SPEED_MPS, 0, 0), ord("s"): (-C.TELEOP_SPEED_MPS, 0, 0),
        ord("a"): (0, C.TELEOP_SPEED_MPS, 0), ord("d"): (0, -C.TELEOP_SPEED_MPS, 0),
        ord("q"): (0, 0, C.TELEOP_TURN_DEG_S), ord("e"): (0, 0, -C.TELEOP_TURN_DEG_S),
    }
    cmd, cmd_until, was_ok = (0, 0, 0), 0.0, False
    while True:
        now = time.monotonic()
        active = cmd if (robot is not None and now < cmd_until) else (0, 0, 0)
        pose = session.tick(*active)
        k = session.key
        if k in keymap:
            cmd, cmd_until = keymap[k], time.monotonic() + C.TELEOP_HOLD_S
        elif k == ord(" "):
            cmd_until = 0.0
        if was_ok and not pose.ok:  # tracking dropped: stop and let the driver back up to known ground
            cmd_until = 0.0
            print(f"[mapping] tracking {pose.state_name}: stopped. Back up slowly toward a mapped area.")
        was_ok = pose.ok


def postprocess(run_dir, scale, T_ref, startup_info, n_saved):
    summary = {"scale_m_per_slam_unit": scale, "startup": startup_info, "map_points_saved": n_saved,
               "mount": {"height_m": C.CAM_HEIGHT_M, "tilt_deg": C.CAM_TILT_DEG,
                         "offset_x_m": C.CAM_OFFSET_X_M, "offset_y_m": C.CAM_OFFSET_Y_M}}
    ply = os.path.join(run_dir, "map_points.ply")
    if scale and T_ref is not None and C.mount_known() and os.path.exists(ply):
        T_bc = G.T_base_cam(C.CAM_HEIGHT_M, C.CAM_TILT_DEG, C.CAM_OFFSET_X_M, C.CAM_OFFSET_Y_M)
        ff = G.FloorFrame(T_ref, scale, T_bc)
        P = ff.points(G.read_ply(ply))
        G.write_ply(os.path.join(run_dir, "map_points_floor.ply"), P)
        traj = []
        with open(os.path.join(run_dir, "poses.csv")) as f:
            for row in csv.DictReader(f):
                if int(row["state"]) == OK:
                    T = np.eye(4)
                    T[:3, :3] = quat_to_R(*(float(row[k]) for k in ("qw", "qx", "qy", "qz")))
                    T[:3, 3] = [float(row[k]) for k in ("tx", "ty", "tz")]
                    traj.append(ff.base_pose(T))
        traj = np.array(traj).reshape(-1, 3)
        np.savetxt(os.path.join(run_dir, "trajectory_floor.csv"), traj, delimiter=",",
                   header="x_m,y_m,yaw_rad", comments="", fmt="%.4f")
        shape = G.topdown_png(os.path.join(run_dir, "map_topdown.png"), P, traj[:, :2],
                              C.MAP_RES_M, C.MAP_Z_MIN_M, C.MAP_Z_MAX_M)
        if len(P):
            floorish = P[P[:, 2] < np.percentile(P[:, 2], 10)]
            summary["lowest_10pct_points_median_height_m"] = float(np.median(floorish[:, 2]))
        summary["floor_map"] = {"points": int(len(P)), "png_size": list(shape)}
        print(f"[map] floor-frame map: {len(P)} points -> map_points_floor.ply, map_topdown.png")
    else:
        print("[map] floor-frame map skipped (needs the scale, a reference pose and the camera mount values)")
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


def plan_run(source_arg, no_robot, front_camera):
    """Which camera to read and whether to drive the robot. Returns (source_spec, use_robot)."""
    spec = source_arg or front_camera
    use_robot = not no_robot and spec in ("lekiwi", front_camera)
    if spec == "lekiwi" and not use_robot:
        raise SystemExit("--no-robot needs a camera on this laptop: the 'lekiwi' source comes through the robot. "
                         "Use --source usb:0 (or set FRONT_CAMERA in config.py).")
    return spec, use_robot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=None,
                    help=f"lekiwi | usb:0 | udp:5000 | path/to/video (default: FRONT_CAMERA = {C.FRONT_CAMERA!r})")
    ap.add_argument("--no-robot", action="store_true", help="don't connect to the robot; move the camera by hand")
    ap.add_argument("--skip-startup", action="store_true", help="no automatic strafe / scale measurement")
    ap.add_argument("--viewer", action="store_true", help="also open ORB-SLAM3's own Pangolin 3D viewer")
    ap.add_argument("--no-viewer", action="store_true", help="never open the Pangolin viewer (overrides SLAM_VIEWER)")
    ap.add_argument("--no-map-view", action="store_true", help="hide the live map panel beside the camera feed")
    args = ap.parse_args()

    source_spec, use_robot = plan_run(args.source, args.no_robot, C.FRONT_CAMERA)
    C.validate(robot=use_robot)
    run_dir = os.path.join(C.RUNS_DIR, time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    print(f"[run] output: {run_dir}")
    print(f"[run] camera: {source_spec}   robot: {'yes, ' + str(C.robot_target()) if use_robot else 'no (move by hand)'}")

    robot = slam = source = session = None
    scale, T_ref, info, n_saved = C.SCALE_OVERRIDE, None, {}, None
    try:
        if use_robot:
            from robot_io import LeKiwiIO
            robot = LeKiwiIO(camera=(source_spec == "lekiwi"))
            robot.connect()
        map_every = C.MAP_VIEW_EVERY if (C.MAP_VIEW and not args.no_map_view) else 0
        slam = SlamBridge(C.MONO_PIPE, C.VOCAB, C.SLAM_SETTINGS, run_dir,
                          viewer=(C.SLAM_VIEWER or args.viewer) and not args.no_viewer, map_every=map_every)
        source = open_source(source_spec, slam.width, slam.height, robot=robot)
        session = Session(source, slam, robot, run_dir, map_view=MapView() if map_every else None)
        session.scale = scale
        if use_robot and not args.skip_startup:
            scale, T_ref, info = startup(session)
            session.scale = scale
        teleop(session, robot)
    except (KeyboardInterrupt, FinishRequested):
        print("\n[run] finishing")
    except EndOfStream:
        print("[run] end of video")
    finally:
        if robot is not None:
            robot.disconnect()
        if slam is not None:
            n_saved = slam.close()
            print(f"[slam] saved {n_saved} map points" if n_saved is not None else "[slam] map not saved")
        if source is not None:
            source.close()
        if session is not None:
            session.close()
        cv2.destroyAllWindows()
        try:
            postprocess(run_dir, scale, T_ref, info, n_saved)
        except Exception as e:  # never lose the raw outputs because of post-processing
            print(f"[map] post-processing failed: {e}")
        print(f"[run] done: {run_dir}")


if __name__ == "__main__":
    sys.exit(main())
