"""Stand-in for the C++ mono_pipe that speaks the same stdin/stdout protocol.
Used by tests/test_pipeline.py; no ORB-SLAM3 needed.

    python fake_mono_pipe.py SETTINGS OUTDIR [viewer] [mapstream=N] [trackstream]

Reports NOT_INITIALIZED for the first 5 frames, then OK, with the camera moving 1 cm
(in SLAM units) along x per frame. With mapstream=N it sends a MAP line before the POSE of
every N-th frame once tracking has been OK, holding `seq` points (frame seq), like mono_pipe.
With trackstream it sends a TRK line with 4 points before the POSE of every OK frame.
"""
import os
import struct
import sys


def main():
    settings, outdir = sys.argv[1], sys.argv[2]
    map_every = 0
    track = False
    for a in sys.argv[3:]:
        if a.startswith("mapstream="):
            map_every = int(a.split("=", 1)[1])
        elif a == "trackstream":
            track = True
        elif a != "viewer":
            sys.exit(f"unknown option {a}")
    vals = {}
    for line in open(settings):
        if ":" in line and not line.lstrip().startswith(("#", "%")):
            k, v = line.split(":", 1)
            vals[k.strip()] = v.split("#")[0].strip()
    w, h = int(vals["Camera.width"]), int(vals["Camera.height"])
    print("ORB-SLAM3 style log line that must go to stderr", file=sys.stderr)
    out = sys.stdout
    out.write(f"READY {w} {h}\n")
    out.flush()
    stdin = sys.stdin.buffer
    seq, last_ts, ever_ok = 0, -1.0, False
    while True:
        head = stdin.read(8)
        if len(head) < 8:
            break
        (ts,) = struct.unpack("<d", head)
        img = stdin.read(w * h)
        if len(img) < w * h:
            break
        assert ts > last_ts, "timestamps must increase"
        last_ts = ts
        state = 1 if seq < 5 else 2
        x = 0.01 * seq
        ever_ok = ever_ok or state == 2
        if map_every and seq % map_every == 0 and ever_ok:
            pts = " ".join(f"{0.1 * i:.4f} 0.0000 {1 + 0.01 * i:.4f}" for i in range(seq))
            out.write(f"MAP {seq} {pts}\n")
        if track and state == 2:
            out.write("TRK 4 0.0000 0.0000 1.0000 0.1000 0.0000 1.0000 0.0000 0.1000 1.2000 0.1000 0.1000 1.2000\n")
        out.write(f"POSE {seq} {state} 0 {0 if state == 1 else 120} {x:.6f} 0 0 1 0 0 0\n")
        out.flush()
        seq += 1
    with open(os.path.join(outdir, "map_points.ply"), "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
                "end_header\n0 0 1\n0.5 0.1 2\n-0.2 0.3 1.5\n")
    out.write("DONE 3\n")
    out.flush()


if __name__ == "__main__":
    main()
