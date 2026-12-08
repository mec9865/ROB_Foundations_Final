"""Frame sources with one interface: read() -> (bgr_image, timestamp_s), or (None, None) at the end.

Source specs:
  lekiwi        front camera through the LeRobot client (needs a connected LeKiwiIO)
  usb:0 or 0    a camera plugged into this laptop
  udp[:5000]    MJPEG/RTP stream from pi/stream_camera.sh (needs OpenCV built with GStreamer)
  <path>        a recorded video file (timestamps come from the frame rate)
"""
import re
import time

import cv2


class LeKiwiSource:
    def __init__(self, robot):
        self.robot = robot

    def read(self):
        obs = self.robot.observe()
        return self.robot.front_bgr(obs), time.monotonic()

    def close(self):
        pass


class OpenCVSource:
    def __init__(self, cap, is_file, fps):
        self.cap, self.is_file, self.fps, self.idx = cap, is_file, fps, 0

    def read(self):
        for _ in range(1 if self.is_file else 50):
            ok, frame = self.cap.read()
            if ok and frame is not None:
                ts = self.idx / self.fps if self.is_file else time.monotonic()
                self.idx += 1
                return frame, ts
        return None, None

    def close(self):
        self.cap.release()


def open_source(spec, width, height, fps=30, robot=None):
    if spec == "lekiwi":
        if robot is None:
            raise ValueError("the lekiwi source needs a connected robot")
        return LeKiwiSource(robot)

    if spec.isdigit() or spec.startswith("usb:"):
        cap = cv2.VideoCapture(int(spec.split(":")[-1]), cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        if not cap.isOpened():
            raise SystemExit(f"could not open camera {spec}")
        return OpenCVSource(cap, False, fps)

    if spec.startswith("udp"):
        if not re.search(r"GStreamer:\s+YES", cv2.getBuildInformation()):
            raise SystemExit(
                "This Python's OpenCV has no GStreamer support (the pip opencv-python wheel doesn't). "
                "Use the C++ test instead (mono_live ... udp:5000), or the lekiwi source."
            )
        port = spec.split(":")[1] if ":" in spec else "5000"
        pipe = (
            f'udpsrc port={port} caps="application/x-rtp,encoding-name=JPEG,payload=26" ! '
            "rtpjitterbuffer latency=50 ! rtpjpegdepay ! jpegdec ! videoconvert ! "
            "video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false"
        )
        cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
        if not cap.isOpened():
            raise SystemExit("could not open the UDP stream; is pi/stream_camera.sh running and pointed at this laptop?")
        return OpenCVSource(cap, False, fps)

    cap = cv2.VideoCapture(spec)
    if not cap.isOpened():
        raise SystemExit(f"could not open video file {spec}")
    file_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    return OpenCVSource(cap, True, file_fps)
