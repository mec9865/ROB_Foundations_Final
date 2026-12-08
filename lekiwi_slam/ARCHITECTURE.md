# Architecture

## Goal and scope
This project builds a map of a room using the single RGB front camera on a LeKiwi omni robot, with ORB-SLAM3 in monocular mode. The map is in metres. In scope:

- Starting up monocular SLAM.
- Measuring the map scale.
- Mapping while a person drives with the keyboard.
- Exporting the map.

Added on top (`app/pick_run.py`): type an object's name, find it with YOLOE, measure its 3D position from the points ORB-SLAM3 tracks on it, drive up to it and pick it up with the arm (objects lying on the floor). It uses the same SLAM pose stream and `FloorFrame`. Autonomous navigation beyond driving up to the object is still out of scope.

## Machines
```
┌──────────── LeKiwi ────────────┐          Wi-Fi           ┌──────────────────── Linux laptop ─────────────────────┐
│ Raspberry Pi                   │                          │ app/map_run.py (Python)                               │
│  lerobot lekiwi_host           │ ── camera JPEG frames ─► │   robot_io.LeKiwiIO  (LeRobot LeKiwiClient)           │
│   - front + wrist cameras      │      (ZMQ, LeRobot)      │   camera_source      (frames: lekiwi/usb/udp/file)    │
│   - wheel + arm motors         │ ◄── base vel / arm pos ─ │   slam_bridge.SlamBridge ── stdin: frames ──┐         │
└────────────────────────────────┘                          │        ▲                                    ▼         │
                                                            │        └── stdout: POSE + MAP ── mono_pipe (C++)      │
                                                            │                                   └ ORB-SLAM3 lib     │
                                                            │   geometry (scale, floor frame, PLY, top-down PNG)    │
                                                            └───────────────────────────────────────────────────────┘
```
The Windows laptop is not used. ORB-SLAM3 only supports Linux.

## Components

| File | Language | Responsibility |
|---|---|---|
| `orbslam/mono_pipe.cc` | C++ | Links ORB-SLAM3. Reads timestamped grayscale frames on stdin and writes one `POSE` line per frame on stdout, plus a `MAP` line of all map points every N frames when asked (`mapstream=N`). On exit, saves `map_points.ply` and `KeyFrameTrajectory.txt`. |
| `orbslam/mono_live.cc` | C++ | A standalone test: ORB-SLAM3 plus a viewer, reading from a USB camera, a UDP stream or a file. It doesn't use Python. |
| `orbslam/lekiwi_export.h` | C++ | Collects map points seen while tracking and writes them as PLY. ORB-SLAM3 has no public export for this. |
| `orbslam/lekiwi_mono.yaml` | YAML | Camera calibration and ORB-SLAM3 settings. Both C++ and Python read it. |
| `orbslam/setup_orbslam3.sh` | bash | Builds Pangolin and ORB-SLAM3, applies the Ubuntu 22.04/GCC fixes, and adds our two programs to ORB-SLAM3's CMake. |
| `app/config.py` | Python | Every setting and robot measurement. Nothing else hard-codes values. |
| `app/robot_io.py` | Python | Wraps LeRobot's `LeKiwiClient`: front frame in, `x.vel`/`y.vel`/`theta.vel` out. The arm is held at the position read when connecting. With `FRONT_CAMERA = "usb:N"` the camera is on the laptop instead, and this only drives the motors. With `LEKIWI_PORT` set (the FOR26 course setup), it drives LeRobot's `LeKiwi` directly over USB serial with no `lekiwi_host`, and runs its own wheel watchdog (`BASE_WATCHDOG_S`). |
| `app/camera_source.py` | Python | One `read() -> (bgr, ts)` interface for the LeKiwi camera, a USB camera, a UDP stream or a video file. |
| `app/slam_bridge.py` | Python | Starts `mono_pipe` and implements the pipe protocol. It turns POSE lines into `SlamPose` (4×4 `Twc`, tracking state), and MAP lines into `map_points`. |
| `app/map_view.py` | Python | The live map panel beside the camera feed in `map_run.py`: map points, path and camera, top or side view (`v`). OpenCV only, so it needs no Pangolin/Qt window. |
| `app/pick_run.py` | Python | Object picking: the same start-up as `map_run.py`, then find (YOLOE + tracked points), approach (holonomic, no turning), automatic grasp, lift. `--calibrate-gripper` measures the gripper once. |
| `app/object_locator.py` | Python | YOLOE detection with a typed prompt; keeps the tracked points inside the object's outline, drops background behind it (nearest group by distance), pools frames into a centre, radius and direction (floor frame). |
| `app/arm_grasp.py` | Python | FOR26 kinematics (yours, or a reference built from the same arm model), the automatic top-down grasp (wrist roll chosen so the jaws close across the object) and safe arm stepping through `LeKiwiIO`. |
| `app/geometry.py` | Python, numpy only | Camera-mount transform, `FloorFrame` (SLAM → metric floor frame), the scale formula, PLY input/output, and the top-down image. |
| `app/map_run.py` | Python | The main program: connect, run the start-up state machine, drive by keyboard, save and post-process. |
| `app/preflight.py` | Python | A readiness check: build, libraries, calibration, packages, display, config, network to the Pi, and an ORB-SLAM3 smoke test. |
| `package.py`, `install.sh` | Python, bash | Windows → Linux transfer. `package.py` builds a `.tar.gz` with LF line endings and executable bits. `install.sh` builds everything on the Linux laptop and runs the tests and preflight. |
| `app/check_camera.py`, `app/check_base.py` | Python | Pre-flight checks: frame size, fps and colour order; wheel directions and odometry factors. |

## Why the C++/Python split is a pipe
ORB-SLAM3 is a C++ library. Its Python bindings are unofficial and fragile, and a ROS 2 setup would cost days. Instead, a 100-line C++ program links ORB-SLAM3, and Python talks to it over stdin/stdout. Python owns the camera and the robot, so a single frame drives both SLAM and any future vision code.

**Pipe protocol** (`mono_pipe.cc` header comment):
- **Input**, for each frame: an 8-byte little-endian double timestamp, then `W*H` bytes of grayscale image.
  - `W` and `H` come from the yaml.
  - Grayscale removes any RGB/BGR ambiguity and cuts the data per frame to a third.
- **Output**, one line per frame:
  ```
  POSE seq state mapChanged nPoints tx ty tz qw qx qy qz
  ```
  - The pose is `Twc` (camera to world) in SLAM units.
  - `state` 2 means OK and 4 means LOST. When the state is 4, ORB-SLAM3 starts a new map with a new world frame, so earlier poses no longer line up.
- **Optional output**, only when started with `trackstream` (`pick_run.py` does this):
  ```
  TRK n x1 y1 z1 ... xn yn zn
  ```
  - Every frame whose state is OK, **before** that frame's `POSE` line (after `MAP`, if both are sent).
  - The map points matched in THAT frame, world frame and SLAM units. `SlamBridge` puts them in `SlamPose.tracked`.
- **Optional output**, only when started with `mapstream=N` (`map_run.py` does this for its map panel, `MAP_VIEW_EVERY` in `config.py`):
  ```
  MAP n x1 y1 z1 ... xn yn zn
  ```
  - Sent every N frames once tracking has been OK, **before** that frame's `POSE` line, so each frame still ends with exactly one `POSE`.
  - All valid map points so far, in the world frame and SLAM units: the same set that `map_points.ply` gets at the end. Positions are re-read each time, so loop-closure corrections appear.
- ORB-SLAM3's own log output (`cout`) goes to stderr, which is `orbslam.log`. That keeps stdout carrying only protocol lines.
- When stdin closes, `mono_pipe` saves its files and prints `DONE n`.
- Python starts `mono_pipe` in its own session. Ctrl-C therefore reaches only Python, which closes the pipe so the map is saved instead of killed.

## Run sequence (`map_run.py`)
```
connect LeKiwi ─► start mono_pipe (load vocabulary, 10–60 s) ─► READY
   │
   ▼
INIT     strafe left at 0.08 m/s until state == OK (at most 0.6 m)
   │      fails → try the other direction (3 attempts)
   ▼
SETTLE   stand still 0.7 s, record T_ref = Twc and p0
   ▼
SCALE    strafe right a commanded 0.4 m; abort and retry if tracking drops
   │      scale = (v · t_active · ODOM_FACTOR_Y) / |p1 − p0|   [metres per SLAM unit]
   ▼
MAPPING  keyboard teleop; each frame: read → SLAM → command → log → draw
   │      tracking lost → stop automatically
   ▼
FINISH   (x / Esc / Ctrl-C) stop robot → close pipe → mono_pipe saves PLY + keyframes
   ▼
POST     map_points.ply → FloorFrame(T_ref, scale, mount) → map_points_floor.ply,
         trajectory_floor.csv, map_topdown.png, summary.json
```
Each loop step is synchronous: one frame in, one pose out. The loop runs at ORB-SLAM3's tracking rate, about 15–30 Hz on a laptop CPU. A base command is sent every step, which also keeps LeKiwi's host watchdog from stopping the wheels.

## Pick sequence (`pick_run.py`)
```
start-up (same as map_run) ─► FloorFrame(T_ref, scale, mount)
   ▼
FIND      each frame: YOLOE outline + TRK points -> floor frame -> keep points inside the outline ->
   │      nearest group by distance from the camera (the object, not the background behind it).
   │      Pool >= OBJ_MIN_FRAMES frames / OBJ_MIN_POINTS points; sway sideways for new viewpoints.
   │      Centre = surface median moved ~0.7 r across the object's axis, away from the camera.
   ▼
APPROACH  drive (x/y only) until the object is at REACH_TARGET in the base frame; FIND again up close
   ▼
GRASP     IK frame = base frame (x, y) with the floor at gripper_calib floor_z_ik; top-down grasp,
          wrist roll so the jaws close across the axis; open -> above -> down -> close -> lift
```
The gripper calibration (`gripper_calib.json`, from `--calibrate-gripper`) holds the floor height in the IK frame and the direction from the fixed finger to the moving jaw in the arm's zero pose. It is object-independent; nothing is taught per object.

## Coordinate frames and scale
- **SLAM world:** the first keyframe's camera frame. Its scale is arbitrary (monocular).
- **Camera:** OpenCV convention. x right, y down, z forward.
- **Base:** x forward, y left, z up. The origin is the base centre on the floor.
- **Floor/map:** the base frame at `T_ref`, the start of the scale strafe. All metric outputs use this frame.
- `T_base_cam` comes from `CAM_HEIGHT_M`, `CAM_TILT_DEG` and `CAM_OFFSET_*`. It assumes the camera faces straight forward with no roll.
- **Scale:** a pure strafe moves the camera by exactly the base displacement. So the commanded distance, corrected by the measured `ODOM_FACTOR_Y`, divided by the distance SLAM measured gives metres per SLAM unit.
  - Accuracy depends on wheel slip, so `check_base.py --axis y` measures that factor at the same speed.
  - Monocular scale can drift over long runs. Loop closure helps.
- `tests/test_geometry.py` builds synthetic SLAM poses from known robot motions under a random world transform and scale. It checks that `FloorFrame` recovers the motions exactly.

## Fallback paths
- **`mono_live`** with `0`, `udp:5000` or `run1.mkv`: tests SLAM without the Python side or LeRobot.
- **`pi/stream_camera.sh`:** a GStreamer MJPEG stream straight from the Pi, for when you want to bypass LeRobot. The camera can only be held by one process, so `lekiwi_host` must be stopped.
- **`pi/record_camera.sh`:** records a run and maps it offline. Then run `map_run.py --source run1.mkv`.

## Known limits
- Monocular tracking fails on pure rotation in place and in scenes without texture.
- The map is a sparse point cloud, not a dense or occupancy map. The top-down PNG is a visual aid, not a planner-grade grid.
- If tracking reaches LOST, ORB-SLAM3 starts a new map. The floor-frame export uses all saved points, so points from a second map would be misplaced. Keep tracking alive, or check `poses.csv` for state 4.
- Picking: objects must lie on the floor; one pointing straight at the camera (end-on) is refused. Few ORB features on a plain or clear object means few tracked points (a printed label helps). The position's accuracy also depends on the scale strafe (wheel slip).
- None of this has been compiled or run yet. It was written on Windows without ORB-SLAM3 or the robot available. Only the Python tests have been run: `test_geometry`, `test_pipeline`, `test_object_locator` (synthetic bottle scenes) and `test_pick_logic` (find -> approach -> find on a simulated robot). The pipeline test uses a fake `mono_pipe` that speaks the real protocol, plus a simulated robot, and checks the start-up state machine and the post-processing.
