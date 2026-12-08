#!/usr/bin/env bash
# One-command install on the Linux laptop (Ubuntu 20.04 / 22.04).
# Needs internet (apt + GitHub) and sudo. Takes 20-60 min the first time, mostly compiling.
#
#   bash install.sh                 # everything
#   bash install.sh --python-only   # skip the ORB-SLAM3 build (already built)
#   WS=/path JOBS=2 bash install.sh # build somewhere else / fewer parallel jobs (low RAM)
#
# Activate the Python environment you use for LeRobot (conda/venv) BEFORE running this,
# so the Python packages go into the same environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
HERE="$(pwd)"
PY="${PYTHON:-python3}"
PYTHON_ONLY=0
[ "${1:-}" = "--python-only" ] && PYTHON_ONLY=1

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

# Make sure scripts are executable even if the folder came over as a .zip.
chmod +x install.sh package.py orbslam/*.sh pi/*.sh app/*.py 2>/dev/null || true

if [ "$(uname -s)" != "Linux" ]; then echo "This must run on the Linux laptop."; exit 1; fi
if [ -r /etc/os-release ]; then
  . /etc/os-release
  case "${VERSION_ID:-}" in
    20.04|22.04) ;;
    *) echo "Note: tested build fixes target Ubuntu 20.04/22.04; you have ${PRETTY_NAME:-unknown}. Continuing." ;;
  esac
fi

if [ "$PYTHON_ONLY" = 0 ]; then
  say "Building Pangolin + ORB-SLAM3 + mono_pipe/mono_live"
  bash orbslam/setup_orbslam3.sh
fi

say "Python packages ($("$PY" -c 'import sys; print(sys.executable)'))"
if [ -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" ]; then
  echo "WARNING: no venv/conda environment is active. Activate the LeRobot environment and re-run:"
  echo "         conda activate lerobot   (or: source <venv>/bin/activate)  then  bash install.sh --python-only"
fi
"$PY" -m pip install -r requirements.txt
# LeRobot can pull in opencv-python-headless, which has no windows (cv2.imshow fails).
# The mapping program needs a window for keyboard driving, so swap it for the GUI build.
if ! "$PY" - <<'EOF'
import re, sys, cv2
m = re.search(r"GUI:\s+(\S+)", cv2.getBuildInformation())
sys.exit(0 if m and m.group(1).upper() != "NONE" else 1)
EOF
then
  echo "OpenCV has no GUI support; replacing opencv-python-headless with opencv-python"
  "$PY" -m pip uninstall -y opencv-python-headless opencv-python || true
  "$PY" -m pip install opencv-python
fi
if ! "$PY" -c "import lerobot" 2>/dev/null; then
  echo "WARNING: LeRobot is not installed in this environment. Install it (pip install -e 'lerobot[lekiwi]')"
  echo "         before running on the robot. Camera-only modes (--source usb:0) work without it."
fi

say "Self-tests"
"$PY" tests/test_geometry.py
"$PY" tests/test_pipeline.py

say "Preflight"
"$PY" app/preflight.py || true

cat <<EOF

Done. Next:
  1. Fill in orbslam/lekiwi_mono.yaml (calibration) and app/config.py (LEKIWI_IP, camera mount)
     if you haven't already.
  2. python3 app/preflight.py --robot     (with lekiwi_host running on the Pi)
  3. Follow "Running it" in README.md.
EOF
