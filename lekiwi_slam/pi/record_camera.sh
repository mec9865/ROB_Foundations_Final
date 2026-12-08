#!/usr/bin/env bash
# Run ON THE PI. Records the front camera to a video file without re-encoding, for
# offline mapping with:  mono_live VOCAB lekiwi_mono.yaml run1.mkv
# The LeKiwi host must NOT be running at the same time (it holds the camera).
#
#   bash record_camera.sh run1.mkv [/dev/video0]      (Ctrl-C to stop)
set -euo pipefail
OUT="${1:?usage: record_camera.sh OUTPUT.mkv [device]}"
DEV="${2:-/dev/video0}"
v4l2-ctl -d "$DEV" -c focus_automatic_continuous=0 2>/dev/null || v4l2-ctl -d "$DEV" -c focus_auto=0 2>/dev/null || true
exec ffmpeg -f v4l2 -input_format mjpeg -video_size 640x480 -framerate 30 -i "$DEV" -c copy "$OUT"
