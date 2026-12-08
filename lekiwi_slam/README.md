# LeKiwi ORB-SLAM3 mapping

This project builds a map from the LeKiwi front camera with monocular ORB-SLAM3. It does three things:

- It strafes the robot sideways so monocular SLAM can start mapping.
- It strafes a known distance so the map can be put in metres.
- It lets you drive with the keyboard to grow the map.

Everything runs on the **Linux laptop**. The Pi only runs LeRobot's `lekiwi_host`.

How the pieces fit is explained in [ARCHITECTURE.md](ARCHITECTURE.md).

```
lekiwi_slam/
  package.py  (Windows: build the .tar.gz)   install.sh  (Linux: build + install + test)
  orbslam/  mono_live.cc, mono_pipe.cc, lekiwi_export.h, lekiwi_mono.yaml, setup_orbslam3.sh
  app/      config.py, map_run.py, preflight.py, check_camera.py, check_base.py, robot_io.py,
            slam_bridge.py, camera_source.py, geometry.py
  pi/       stream_camera.sh, record_camera.sh (fallback paths that don't use LeRobot)
  tests/    test_geometry.py, test_pipeline.py, fake_mono_pipe.py
```

## Before the session (allow 1–2 h, mostly build time)

### 1. Package it on Windows
```
python package.py
```
This writes `dist/lekiwi_slam_<date-time>.tar.gz`, about 40 KB. In the package:
- line endings are converted to Linux style
- scripts are marked executable
- generated files such as `runs/` are left out

It also warns about any calibration or config values still left as placeholders. You can fill those in now, before packaging, or later on the Linux laptop.

### 2. Copy it to the Linux laptop
Use any of these:
- a USB stick
- `scp dist/lekiwi_slam_*.tar.gz <user>@<laptop-ip>:~/`
- a shared drive

### 3. Install on the Linux laptop
This needs internet and sudo, and takes 20–60 minutes, mostly compiling. First activate the Python environment you use for LeRobot, for example `conda activate lerobot`. Then:
```bash
tar xzf lekiwi_slam_*.tar.gz && cd lekiwi_slam
bash install.sh                 # if the laptop has under 8 GB of RAM: JOBS=2 bash install.sh
```
`install.sh` does the following:
- builds Pangolin, ORB-SLAM3, `mono_pipe` and `mono_live` into `~/slam_ws` (to build elsewhere, set `WS=...` and also `export ORB_SLAM3_DIR=...`)
- installs the Python packages
- replaces a headless OpenCV with the GUI version if needed, since the driving window needs it
- runs both test suites
- runs the preflight check

If ORB-SLAM3 is already built, `bash install.sh --python-only` redoes just the Python part.

### 4. Fill in the remaining values
- **Calibration** in `orbslam/lekiwi_mono.yaml`:
  - Replace every `000.0` with your `fx`, `fy`, `cx`, `cy` and distortion values. The comments in the file explain the format.
  - The resolution in the file must be the resolution the camera actually delivers.
- **`app/config.py`:**
  - `LEKIWI_IP`, the Pi's address
  - `CAM_HEIGHT_M`, `CAM_TILT_DEG` and `CAM_OFFSET_X_M`: measure these on the robot with a ruler.

### 5. Preflight check
Run this with `lekiwi_host` running on the Pi. Nothing moves.
```bash
python3 app/preflight.py --robot
```
It checks:
- the build and its libraries
- the calibration
- the Python packages and that OpenCV has GUI support
- the display
- the config
- the network path to the Pi

It also loads ORB-SLAM3 once as a smoke test, which takes about 30 seconds. Everything should be PASS. A WARN means a value hasn't been measured yet.

## Running it

| # | Step | Command | Success looks like |
|---|---|---|---|
| 1 | Start the host on the Pi | `python -m lerobot.robots.lekiwi.lekiwi_host --robot.id=my_lekiwi` (the module path depends on your LeRobot version) | Host is waiting for a connection |
| 2 | Camera check (nothing moves) | `python app/check_camera.py` | The size reads `OK`, at least 15 fps, and colours look right (press `r` to compare). If colours only look right after `r`, flip `FRONT_IMAGE_IS_RGB`. |
| 3 | SLAM on the live camera, you drive | `python app/map_run.py --skip-startup`, then hold `a` or `d` in the camera window to strafe slowly | The window turns from `NOT_INITIALIZED` to green `OK`, and points appear in the map panel beside the camera image. Press `x` to finish. There's no metric map in this mode. |
| 4 | Base directions and odometry | `python app/check_base.py --axis y` (then `x` and `theta`) | Paste the printed `BASE_SIGN_*` and `ODOM_FACTOR_*` values into `config.py`. Do `y` 2–3 times. |
| 5 | **Full start-up and mapping run** | `python app/map_run.py` | The robot strafes left until SLAM is `OK`, then strafes 0.4 m right and prints `scale = ...`. Then you drive. |
| 6 | Finish | Press `x` in the camera window, or Ctrl-C in the terminal | `runs/<time>/` contains `map_points.ply`, `map_points_floor.ply` and `map_topdown.png` |

**Course setup (FOR26): mini PC on the robot, no Pi.** The mini PC is cabled by USB straight to LeKiwi's controller board, and the front camera is plugged into the mini PC. Nothing runs on a Pi, and step 1 of the table is skipped.
- In `app/config.py`:
  - set `LEKIWI_PORT` to the board's port from `ls /dev/serial/by-id/`. It's the board with 9 servos (FOR26 HW-Bringup page 2).
  - keep `FRONT_CAMERA = "usb:0"`. Use `usb:1` or higher if there is another webcam; `v4l2-ctl --list-devices` lists them.
  - keep `LEKIWI_ID = "lekiwi"`. That's the calibration name used by the course's `recover_calibration.py`.
- The calibration file must exist. If it's missing, recover it as on FOR26 HW-Bringup page 4.
- Only one program may use the board. Stop `robot_node` and any `lerobot-*` command first.
- `python app/preflight.py --robot` opens the board with the motors **off** and reads the servos once. Nothing moves.
- When a robot program ends, the motors switch off and **the arm goes limp**. Fold the arm into its rest position before starting.
- With no `lekiwi_host`, there's no host watchdog either. `robot_io` therefore stops the wheels itself if no command arrives for `BASE_WATCHDOG_S` (0.5 s). Keep a hand near the 12 V power switch anyway.
- To move the camera by hand without the robot, add `--no-robot` to `map_run.py`.

**Pi on the robot, camera plugged into the laptop:** set `LEKIWI_IP` and `FRONT_CAMERA = "usb:0"`, and start `lekiwi_host` without cameras (`--robot.cameras='{}'`).

**If the robot connection is a problem, you can still test SLAM on the camera:**
- **USB cable:** plug the camera into the laptop and run `python app/map_run.py --source usb:0` (or `--no-robot` if `FRONT_CAMERA` is already `usb:0`).
- **Standalone C++ test with no Python:**
  ```bash
  ~/slam_ws/ORB_SLAM3/Examples/Monocular/mono_live ~/slam_ws/ORB_SLAM3/Vocabulary/ORBvoc.txt orbslam/lekiwi_mono.yaml 0
  ```
- **Through the Pi without LeRobot:** stop `lekiwi_host`, run `bash pi/stream_camera.sh <laptop-ip>` on the Pi, then run `mono_live ... udp:5000` on the laptop.

### Driving keys (in the camera window)
- `w` / `s`: forward / back
- `a` / `d`: strafe left / right
- `q` / `e`: turn left / right
- `space`: stop
- `v`: switch the map panel between top and side view
- `x` or `Esc`: finish and save

The robot only moves while you hold a key. It stops by itself if tracking is lost.

### Getting a good map
- Move slowly.
- Turn while moving instead of spinning in place. Monocular SLAM loses tracking on pure rotation.
- Work in a well-lit room with lots of texture.
- Come back to where you started, so loop closure can correct drift.
- If tracking is lost, back up toward somewhere already mapped.

## Picking up an object (`app/pick_run.py`)
Type a name, and the robot finds the object, drives up to it and picks it up. It's made for objects **lying on the floor**, such as a bottle on its side. Nothing is taught per object.

1. **Rebuild `mono_pipe` once** after this update, because it gained the `trackstream` option:
   `cp orbslam/*.cc orbslam/*.h $ORB_SLAM3_DIR/Examples/Monocular/ && make -C $ORB_SLAM3_DIR/build -j4 mono_live mono_pipe`
2. **Install YOLOE** in the same environment: `pip install ultralytics`.
3. **Measure the gripper once** (motors go off, so hold the arm): `python app/pick_run.py --calibrate-gripper`. You touch the floor twice with the fixed fingertip, then point the gripper straight down and say which side the moving jaw is on.
4. **Run it:** `python app/pick_run.py`. It does the usual start-up strafe and scale, then asks for a word. Add `--no-arm` the first time: it finds, approaches and plans, but the arm stays still.

Keep the arm and people out of the camera's view while it looks. The object should be 30 cm–1.5 m ahead, lying sideways (not pointing at the camera), ideally with a printed label so ORB-SLAM3 finds features on it. `x`/Esc stops at any time. `runs/pick-<time>/picks.json` logs each attempt.

## Outputs (`runs/<timestamp>/`)
| File | What it is |
|---|---|
| `map_points.ply` | Sparse 3D map in ORB-SLAM3 units. Open it in CloudCompare or MeshLab. |
| `map_points_floor.ply` | The same points in **metres**: x forward, y left and z up, from where the robot stood at the start of the scale strafe. |
| `map_topdown.png` | Top-down view of points 5 cm to 1.2 m above the floor, with the robot path in blue. Up in the image is forward. |
| `trajectory_floor.csv` | Robot path in metres. |
| `poses.csv` | The raw SLAM pose and command for every frame. |
| `KeyFrameTrajectory.txt` | ORB-SLAM3 keyframes (TUM format, SLAM units). |
| `summary.json` | Scale, how it was measured, mount values, and a floor-height sanity number. |
| `orbslam.log` | ORB-SLAM3's own log. Look here first when something fails. |

**Checks on the metric map:**
- In `summary.json`, `lowest_10pct_points_median_height_m` should be close to 0, provided the floor has texture.
- A known distance in the room, measured in `map_points_floor.ply`, should match a tape measure to within about 5–10%.

## Troubleshooting
| Symptom | Likely cause |
|---|---|
| `mono_pipe exited` right away | Read `orbslam.log`. If it says `libpangolin.so: cannot open`, run `sudo ldconfig`. If it says the settings file is missing values, finish filling in the yaml. |
| Stays `NOT_INITIALIZED` | The scene has too little texture, the movement is too small or too fast, autofocus is on, or the calibration is wrong. |
| `frame is WxH but the settings file says ...` | The camera resolution differs from the calibration. Fix the yaml or the camera config. |
| Scale warning about rotation during the strafe | The base rotates while strafing (check the wheel calibration), or `BASE_SIGN_Y` is wrong. |
| `no 'front' frames from the LeKiwi host` | The host isn't running, the IP is wrong, or the camera key name differs. The error message lists the keys it actually received. |
