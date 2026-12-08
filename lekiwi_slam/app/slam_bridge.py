"""Run the C++ mono_pipe program and talk to it over stdin/stdout.

See orbslam/mono_pipe.cc for the protocol. Python sends grayscale frames; mono_pipe answers
each one with a pose line, preceded every few frames by a MAP line when map_every is set, and,
with track_points=True, by a TRK line (the points tracked in that frame) whenever tracking is OK.
ORB-SLAM3's own log goes to <outdir>/orbslam.log.
"""
import os
import queue
import struct
import subprocess
import threading
import time
from dataclasses import dataclass

import numpy as np

SYSTEM_NOT_READY, NO_IMAGES_YET, NOT_INITIALIZED, OK, RECENTLY_LOST, LOST = -1, 0, 1, 2, 3, 4
STATE_NAMES = {
    -1: "NOT_READY", 0: "NO_IMAGES", 1: "NOT_INITIALIZED", 2: "OK", 3: "RECENTLY_LOST", 4: "LOST", 5: "OK_KLT",
}


def quat_to_R(qw, qx, qy, qz):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


@dataclass
class SlamPose:
    seq: int
    state: int
    map_changed: bool
    n_points: int
    Twc: np.ndarray      # 4x4 camera-to-world, translation in SLAM units
    quat: tuple          # (qw, qx, qy, qz) of Twc
    ts: float
    tracked: np.ndarray = None   # N x 3 points tracked in THIS frame (world, SLAM units); track_points only

    @property
    def ok(self):
        return self.state == OK

    @property
    def t(self):
        return self.Twc[:3, 3]

    @property
    def state_name(self):
        return STATE_NAMES.get(self.state, str(self.state))


def read_image_size(settings_path):
    import cv2

    fs = cv2.FileStorage(settings_path, cv2.FILE_STORAGE_READ)
    w, h = int(fs.getNode("Camera.width").real()), int(fs.getNode("Camera.height").real())
    fx = fs.getNode("Camera1.fx").real()
    fs.release()
    if w <= 0 or h <= 0 or fx <= 0:
        raise SystemExit(f"{settings_path}: fill in Camera1.fx/fy/cx/cy and Camera.width/height first")
    return w, h


class SlamBridge:
    def __init__(self, binary, vocab, settings, outdir, viewer=False, map_every=0, ready_timeout=300.0,
                 track_points=False):
        """map_every > 0: ask mono_pipe for the map points every that many frames. The latest
        copy is in self.map_points (N x 3, world frame, SLAM units), None until the first one.
        track_points: ask for the points tracked in each frame; they arrive as SlamPose.tracked."""
        self.width, self.height = read_image_size(settings)
        self.map_points = None
        self.map_updates = 0
        os.makedirs(outdir, exist_ok=True)
        self.log_path = os.path.join(outdir, "orbslam.log")
        self._log = open(self.log_path, "w")
        args = [binary, vocab, settings, outdir] + (["viewer"] if viewer else [])
        if map_every > 0:
            args.append(f"mapstream={int(map_every)}")
        if track_points:
            args.append("trackstream")
        # start_new_session: Ctrl-C in the terminal reaches only Python, which then closes
        # mono_pipe's stdin so it can save the map instead of being killed.
        # pip's opencv-python points Qt at its own bundled plugins (QT_QPA_PLATFORM_PLUGIN_PATH)
        # when cv2 is imported. mono_pipe links the system OpenCV/Qt, and loading those foreign
        # plugins aborts it (exit -6) as soon as the viewer opens a window. Don't pass them on.
        env = {k: v for k, v in os.environ.items()
               if k not in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_PLUGIN_PATH", "QT_QPA_FONTDIR")}
        self.proc = subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
            start_new_session=True, env=env,
        )
        self._lines = queue.Queue()
        threading.Thread(target=self._reader, daemon=True).start()
        self._t0 = time.monotonic()
        self._last_ts = -1.0
        print(f"[slam] loading vocabulary (10-60 s)... log: {self.log_path}")
        line = self._next_line(ready_timeout)
        while not line.startswith("READY"):
            line = self._next_line(ready_timeout)
        print(f"[slam] ready, expecting {self.width}x{self.height} frames")

    def _reader(self):
        for raw in self.proc.stdout:
            self._lines.put(raw.decode(errors="replace").strip())
        self._lines.put(None)

    def _next_line(self, timeout):
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            raise RuntimeError(f"mono_pipe did not answer within {timeout:.0f} s; see {self.log_path}")
        if line is None:
            self.proc.wait()
            raise RuntimeError(f"mono_pipe exited with code {self.proc.returncode}; see {self.log_path}")
        return line

    def step(self, image, ts=None):
        """Track one frame (BGR or grayscale). Returns a SlamPose for that frame."""
        if image.ndim == 3:
            import cv2

            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.shape != (self.height, self.width):
            raise ValueError(
                f"frame is {image.shape[1]}x{image.shape[0]} but the settings file says {self.width}x{self.height}. "
                "Use the calibrated resolution (or rescale fx, fy, cx, cy in the yaml)."
            )
        if ts is None:
            ts = time.monotonic() - self._t0
        ts = max(ts, self._last_ts + 1e-4)  # ORB-SLAM3 needs strictly increasing timestamps
        self._last_ts = ts
        try:
            self.proc.stdin.write(struct.pack("<d", ts) + np.ascontiguousarray(image, dtype=np.uint8).tobytes())
            self.proc.stdin.flush()
        except BrokenPipeError:
            self.proc.wait()
            raise RuntimeError(f"mono_pipe exited with code {self.proc.returncode}; see {self.log_path}")
        tracked = None
        while True:
            line = self._next_line(30.0)
            if line.startswith("MAP"):
                self._parse_map(line)
            elif line.startswith("TRK"):
                tracked = self._parse_points(line)
            elif line.startswith("POSE"):
                f = line.split()
                seq, state, changed, npts = int(f[1]), int(f[2]), f[3] == "1", int(f[4])
                tx, ty, tz, qw, qx, qy, qz = map(float, f[5:12])
                T = np.eye(4)
                T[:3, :3] = quat_to_R(qw, qx, qy, qz)
                T[:3, 3] = (tx, ty, tz)
                return SlamPose(seq, state, changed, npts, T, (qw, qx, qy, qz), ts, tracked)

    @staticmethod
    def _parse_points(line):
        """'MAP|TRK n x1 y1 z1 ...' -> n x 3 float array, or None if the line is truncated."""
        f = line.split()
        n = int(f[1])
        vals = np.array(f[2:2 + 3 * n], dtype=np.float32)
        if vals.size != 3 * n:
            print(f"[slam] ignoring a truncated {f[0]} line ({vals.size} of {3 * n} values)")
            return None
        return vals.reshape(n, 3)

    def _parse_map(self, line):
        pts = self._parse_points(line)
        if pts is None:
            return
        self.map_points = pts
        self.map_updates += 1

    def close(self, timeout=180.0):
        """Close stdin so mono_pipe saves map_points.ply / KeyFrameTrajectory.txt, then wait."""
        if self.proc.poll() is not None:
            return None
        print("[slam] saving map...")
        n = None
        try:
            self.proc.stdin.close()
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                line = self._next_line(max(1.0, deadline - time.monotonic()))
                if line.startswith("DONE"):
                    n = int(line.split()[1])
                    break
        except RuntimeError as e:
            print(f"[slam] {e}")
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self._log.close()
        return n
