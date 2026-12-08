# Checkpoint: 2026-12-01 10:53

## Finished
- **C++:** `orbslam/mono_pipe.cc` (the bridge to Python), `orbslam/mono_live.cc` (a standalone test) and `orbslam/lekiwi_export.h` (PLY map export).
- **Build script:** `orbslam/setup_orbslam3.sh` builds Pangolin v0.8 and ORB-SLAM3 with the Ubuntu 22.04 and GCC fixes, then adds our two programs.
- **Python app:**
  - `map_run.py`: start-up strafe, scale strafe, keyboard mapping, saving
  - `preflight.py`, `check_camera.py`, `check_base.py`
  - supporting modules: `robot_io`, `slam_bridge`, `camera_source`, `geometry`
- **Fallback scripts for the Pi:** `pi/stream_camera.sh` and `pi/record_camera.sh`.
- **Packaging:** `package.py` builds `dist/lekiwi_slam_20261201-0425.tar.gz` (25 files, LF line endings, scripts executable). `install.sh` does the build, install, tests and preflight on Linux.
- **Docs:** README.md, ARCHITECTURE.md, CLAUDE.md.

## Verified (on Windows, at 10:53)
- `tests/test_geometry.py` passes. It checks the frame and scale maths against synthetic poses.
- `tests/test_pipeline.py` passes:
  - the real pipe protocol, against a fake `mono_pipe`
  - the start-up state machine on a simulated robot (it recovers the true scale to within 0.1%)
  - post-processing: the floor-frame PLY, trajectory CSV and top-down PNG
- An unpacked copy of the package has correct permissions and no CRLF line endings. Both test suites pass from it, and `install.sh` passes a `bash -n` syntax check.

## Untested (needs the Linux laptop and the robot)
- Compiling ORB-SLAM3 and our C++ programs, which have never been compiled.
- Whether `install.sh` and `setup_orbslam3.sh` run end to end.
- Anything with the real LeKiwi:
  - whether LeRobot's import path works for your installed version
  - the `front` camera key and RGB/BGR colour order
  - base directions
  - the network ports 5555/5556
- Real SLAM initialization, scale accuracy, and map quality.

## Values you must fill in
| Where | Value | Current |
|---|---|---|
| `orbslam/lekiwi_mono.yaml` | `Camera1.fx`, `fy`, `cx`, `cy` and `k1`, `k2`, `p1`, `p2`, `k3` | `000.0` / `0.0` (placeholders) |
| `app/config.py` | `LEKIWI_IP` | `None` |
| `app/config.py` | `CAM_HEIGHT_M`, `CAM_TILT_DEG`, `CAM_OFFSET_X_M` | `None` (needed for the metric floor map) |
| `app/config.py` | `ODOM_FACTOR_Y` (and X, THETA) | `1.0`, not measured yet. Get it from `check_base.py`. |
| `app/config.py` | `BASE_SIGN_*`, `FRONT_IMAGE_IS_RGB` | Defaults. Confirm them with `check_base.py` and `check_camera.py`. |

The package in `dist/` was built before you filled any of these in. Either rerun `python package.py` after editing, or edit the values on the Linux laptop.

## Next steps (from README.md)
1. **On Windows:** fill in the values above, then run `python package.py`.
2. **Copy** the `.tar.gz` to the Linux laptop.
3. **On Linux:** activate the LeRobot environment, then run `tar xzf lekiwi_slam_*.tar.gz && cd lekiwi_slam && bash install.sh` (20–60 min).
4. **On the Pi:** start `lekiwi_host`.
5. **On Linux:** run `python3 app/preflight.py --robot`. Everything should be PASS.
6. Run `python app/check_camera.py`. Check the size reads `OK`, the frame rate is at least 15 fps, and the colours look right.
7. Run `python app/map_run.py --skip-startup`. Strafe with `a` or `d` until the status turns `OK`, then press `x`.
8. Run `python app/check_base.py --axis y` 2–3 times, then `--axis x` and `--axis theta`. Put the printed values into `config.py`.
9. Run `python app/map_run.py`, the full start-up and mapping run. Results go to `runs/<time>/`.

If ORB-SLAM3 fails to build, keep the error output. That's the likeliest first problem.
