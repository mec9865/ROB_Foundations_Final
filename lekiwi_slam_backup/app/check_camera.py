#!/usr/bin/env python3
"""Show the camera feed to check resolution, frame rate and colour order. Nothing moves.

  python app/check_camera.py                 # LeKiwi front camera through LeRobot
  python app/check_camera.py --source usb:0  # camera on this laptop

Keys: r = swap red/blue in the preview (if colours only look right swapped, flip
FRONT_IMAGE_IS_RGB in config.py), s = save a snapshot, q/Esc = quit.
"""
import argparse
import time

import cv2

import config as C
from camera_source import open_source
from slam_bridge import read_image_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=C.FRONT_CAMERA, help="lekiwi | usb:0 | ... (default: FRONT_CAMERA)")
    args = ap.parse_args()

    robot = None
    try:
        w, h = read_image_size(C.SLAM_SETTINGS)
    except SystemExit as e:
        print(f"(settings not filled in yet: {e}); assuming 640x480")
        w, h = 640, 480
    if args.source == "lekiwi":
        if not C.LEKIWI_IP:
            raise SystemExit("the 'lekiwi' camera source needs lekiwi_host: set LEKIWI_IP in app/config.py, "
                             "or plug the camera into this computer and use --source usb:0")
        from robot_io import LeKiwiIO
        robot = LeKiwiIO(dry_run=True)  # never sends motion
        robot.connect()
    src = open_source(args.source, w, h, robot=robot)

    swap, n, t0, fps = False, 0, time.monotonic(), 0.0
    try:
        while True:
            frame, _ = src.read()
            if frame is None:
                break
            n += 1
            if time.monotonic() - t0 >= 1.0:
                fps, n, t0 = n / (time.monotonic() - t0), 0, time.monotonic()
            shown = frame[:, :, ::-1].copy() if swap else frame.copy()
            ok = frame.shape[1] == w and frame.shape[0] == h
            cv2.putText(shown, f"{frame.shape[1]}x{frame.shape[0]} {'OK' if ok else f'!= yaml {w}x{h}'}  "
                               f"{fps:.1f} fps  swap={swap}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0) if ok else (0, 0, 255), 2)
            cv2.imshow("check_camera", shown)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("r"):
                swap = not swap
            if k == ord("s"):
                name = f"snapshot_{time.strftime('%H%M%S')}.png"
                cv2.imwrite(name, frame)
                print(f"saved {name}")
    finally:
        src.close()
        if robot is not None:
            robot.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
