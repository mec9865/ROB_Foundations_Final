#!/usr/bin/env python3
"""Package this project into one .tar.gz for the Linux laptop. Standard library only;
runs on Windows or Linux.

    python package.py                 # -> dist/lekiwi_slam_<date-time>.tar.gz

- Text files are converted to LF line endings (CRLF breaks bash scripts on Linux).
- Shell scripts and entry-point Python files get executable permissions.
- Generated files are left out: runs/, dist/, __pycache__, *.pyc, snapshots, logs.
- Warns if calibration or config values are still placeholders (it still packages).

On the Linux laptop:
    tar xzf lekiwi_slam_*.tar.gz && cd lekiwi_slam && bash install.sh
"""
import hashlib
import io
import os
import re
import sys
import tarfile
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
NAME = "lekiwi_slam"

REQUIRED = [
    "install.sh", "README.md", "ARCHITECTURE.md", "CLAUDE.md", "requirements.txt",
    "orbslam/setup_orbslam3.sh", "orbslam/mono_pipe.cc", "orbslam/mono_live.cc", "orbslam/lekiwi_export.h",
    "orbslam/lekiwi_mono.yaml",
    "app/config.py", "app/map_run.py", "app/preflight.py", "app/check_camera.py", "app/check_base.py",
    "app/robot_io.py", "app/slam_bridge.py", "app/map_view.py", "app/camera_source.py", "app/geometry.py",
    "app/pick_run.py", "app/object_locator.py", "app/arm_grasp.py",
    "pi/stream_camera.sh", "pi/record_camera.sh",
    "tests/test_geometry.py", "tests/test_pipeline.py", "tests/fake_mono_pipe.py",
    "tests/test_object_locator.py", "tests/test_pick_logic.py",
]
TEXT_EXT = {".py", ".sh", ".cc", ".h", ".yaml", ".yml", ".md", ".txt", ".cmake"}
EXECUTABLE = {".sh"} | {"app/map_run.py", "app/preflight.py", "app/check_camera.py", "app/check_base.py",
                        "app/pick_run.py", "package.py"}
SKIP_DIRS = {"runs", "dist", "__pycache__", ".git", ".vscode", ".idea", "venv", ".venv"}
SKIP_FILES = re.compile(r"(\.pyc$|^snapshot_.*\.png$|\.log$|\.osa$|^CHECKPOINT\.md$)")


def collect():
    files = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fn in sorted(filenames):
            rel = os.path.relpath(os.path.join(dirpath, fn), ROOT).replace(os.sep, "/")
            if not SKIP_FILES.search(fn):
                files.append(rel)
    return files


def placeholder_warnings():
    warn = []
    yaml = open(os.path.join(ROOT, "orbslam/lekiwi_mono.yaml"), encoding="utf-8").read()
    if re.search(r"^Camera1\.f[xy]:\s*0+\.0\s*$", yaml, re.M):
        warn.append("orbslam/lekiwi_mono.yaml still has fx/fy = 000.0 (fill in the calibration)")
    cfg = open(os.path.join(ROOT, "app/config.py"), encoding="utf-8").read()
    unset = lambda key: re.search(rf"^{key}\s*=\s*None", cfg, re.M)  # noqa: E731
    if unset("LEKIWI_PORT") and unset("LEKIWI_IP"):
        warn.append("app/config.py: neither LEKIWI_PORT nor LEKIWI_IP is set")
    for key in ("CAM_HEIGHT_M", "CAM_TILT_DEG", "CAM_OFFSET_X_M"):
        if unset(key):
            warn.append(f"app/config.py: {key} is still None")
    return warn


def main():
    missing = [f for f in REQUIRED if not os.path.exists(os.path.join(ROOT, f))]
    if missing:
        sys.exit("missing files, not packaging:\n  " + "\n  ".join(missing))

    os.makedirs(os.path.join(ROOT, "dist"), exist_ok=True)
    out = os.path.join(ROOT, "dist", f"{NAME}_{time.strftime('%Y%m%d-%H%M')}.tar.gz")
    files = collect()
    converted = 0
    with tarfile.open(out, "w:gz", format=tarfile.PAX_FORMAT) as tar:
        for rel in files:
            data = open(os.path.join(ROOT, rel), "rb").read()
            ext = os.path.splitext(rel)[1].lower()
            if ext in TEXT_EXT:
                if data.startswith(b"\xef\xbb\xbf"):  # UTF-8 BOM breaks shebangs and some parsers
                    data = data[3:]
                fixed = data.replace(b"\r\n", b"\n")
                converted += fixed != data
                data = fixed
            info = tarfile.TarInfo(f"{NAME}/{rel}")
            info.size = len(data)
            info.mtime = int(time.time())
            info.mode = 0o755 if (ext in EXECUTABLE or rel in EXECUTABLE) else 0o644
            tar.addfile(info, io.BytesIO(data))

    sha = hashlib.sha256(open(out, "rb").read()).hexdigest()
    print(f"packaged {len(files)} files ({converted} converted to LF) -> {out}")
    print(f"size {os.path.getsize(out) / 1024:.0f} KB, sha256 {sha[:16]}...")
    for w in placeholder_warnings():
        print(f"WARNING: {w}")
    print("\nOn the Linux laptop:")
    print(f"  tar xzf {os.path.basename(out)} && cd {NAME} && bash install.sh")


if __name__ == "__main__":
    main()
