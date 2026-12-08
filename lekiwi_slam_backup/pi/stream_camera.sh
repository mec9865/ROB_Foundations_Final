#!/usr/bin/env bash
# Run ON THE PI. Streams the front camera as MJPEG over RTP/UDP to the Linux laptop.
# Only needed for the "udp" source; the normal path gets frames through LeRobot instead.
# The LeKiwi host must NOT be running at the same time (it holds the camera).
#
#   bash stream_camera.sh <LAPTOP_IP> [/dev/video0] [port]
# Receive on the laptop with:   mono_live ... udp:5000   or   python app/check_camera.py --source udp:5000
set -euo pipefail
LAPTOP_IP="${1:?usage: stream_camera.sh LAPTOP_IP [device] [port]}"
DEV="${2:-/dev/video0}"
PORT="${3:-5000}"
W=640; H=480; FPS=30   # must match Camera.width/height in lekiwi_mono.yaml

# Fixed focus/exposure keep the calibration valid. Control names differ per camera
# (see: v4l2-ctl -d $DEV -L); failures here are ignored.
v4l2-ctl -d "$DEV" -c focus_automatic_continuous=0 2>/dev/null || v4l2-ctl -d "$DEV" -c focus_auto=0 2>/dev/null || true

exec gst-launch-1.0 v4l2src device="$DEV" \
  ! image/jpeg,width=$W,height=$H,framerate=$FPS/1 \
  ! rtpjpegpay ! udpsink host="$LAPTOP_IP" port="$PORT" sync=false
