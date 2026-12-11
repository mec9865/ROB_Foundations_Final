#!/usr/bin/env python3
"""Fit corrections from the test data, so the measured errors stop repeating.

Camera side (from --eval trials, where you typed the tape-measured truth):
    true position ~= scale * R(theta) @ measured + offset
  theta  = the camera (or its mounting) points a little to one side: errors that grow sideways with distance
  scale  = distances come out too short or too long (SLAM scale / camera tilt / height)
  offset = a fixed shift (e.g. the camera's position in config.py)
Arm side (from --touch-grid):
    where the fingertip really went ~= scale * R(theta) @ where it was sent + offset,
    height error = dz0 + dz1 * (x - 25 cm)   (dz1: sags more when stretched out)

For each side it tries offset-only, offset+rotation, and offset+rotation+scale, and keeps the simplest one
that predicts LEFT-OUT points nearly as well as the best (so it doesn't over-fit a handful of trials).
It prints the before/after error and what the numbers mean, then writes perception_correction.json and
arm_correction.json next to app/ - pick_run.py uses them automatically (--no-correction to ignore them).

  python tools/calibrate_from_tests.py                     # both, from all data
  python tools/calibrate_from_tests.py --since 2026-12-09  # only data from that day on
  python tools/calibrate_from_tests.py --dry-run           # show the fit, write nothing
  python tools/calibrate_from_tests.py --remove            # delete both correction files
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_report as ER  # noqa: E402  (loading the logs)

REPO = os.path.abspath(os.path.join(HERE, ".."))


# ------------------------------------------------------------------ fitting
def fit(model, P, Q):
    """Least-squares Q ~= s R(theta) P + t. model: 'offset', 'rigid', 'similarity'. P, Q: (n, 2) metres."""
    mp, mq = P.mean(axis=0), Q.mean(axis=0)
    if model == "offset":
        return dict(scale=1.0, theta_deg=0.0, t_m=(mq - mp).tolist())
    A, B = P - mp, Q - mq
    H = A.T @ B
    theta = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    s = 1.0
    if model == "similarity":
        s = float(np.trace(R.T @ H) / max((A ** 2).sum(), 1e-12))
    t = mq - s * R @ mp
    return dict(scale=s, theta_deg=math.degrees(theta), t_m=t.tolist())


def apply(c, P):
    th = math.radians(c["theta_deg"])
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return c["scale"] * (P @ R.T) + np.asarray(c["t_m"])


def rms(E):
    return float(np.sqrt((np.linalg.norm(E, axis=1) ** 2).mean())) if len(E) else float("nan")


def loo(model, P, Q):
    """Leave-one-out RMS error: fit without each point, predict it."""
    errs = []
    for i in range(len(P)):
        keep = np.arange(len(P)) != i
        c = fit(model, P[keep], Q[keep])
        errs.append(apply(c, P[i:i + 1])[0] - Q[i])
    return rms(np.array(errs))


def choose(P, Q, min_pts):
    models = [m for m, k in (("offset", 2), ("rigid", 3), ("similarity", 4)) if len(P) >= max(k + 1, min_pts)]
    if not models:
        return None, {}
    scores = {m: loo(m, P, Q) for m in models}
    best = min(scores.values())
    for m in models:                     # simplest that is within 10 % (or 2 mm) of the best
        if scores[m] <= best * 1.10 + 0.002:
            return m, scores
    return min(scores, key=scores.get), scores


def describe(c, what):
    out = []
    th, s, t = c["theta_deg"], c["scale"], np.asarray(c["t_m"]) * 100
    if abs(th) >= 0.3:
        side = "left" if th > 0 else "right"
        out.append(f"turned {abs(th):.1f} deg to the {side} of straight ({what} errors that grow sideways "
                   "with distance)")
    if abs(s - 1) >= 0.005:
        out.append(f"distances {100 * (1 / s - 1):+.1f}% off ({'too short' if s > 1 else 'too long'}; "
                   f"corrected x{s:.3f})")
    if np.linalg.norm(t) >= 0.1:
        out.append(f"shifted {t[0]:+.1f} cm forward, {t[1]:+.1f} cm left")
    return "; ".join(out) or "no significant correction"


# ------------------------------------------------------------------ data
def perception_pairs(runs, since, obj=None):
    rows = ER.load_trials(runs, since)
    if obj:
        rows = [r for r in rows if r["object"] == obj.strip().lower()]
    P, Q, used = [], [], []
    for r in rows:
        if r.get("true_x_cm") is None:
            continue
        mx = r.get("first_raw_x_cm", r.get("first_x_cm"))
        my = r.get("first_raw_y_cm", r.get("first_y_cm"))
        if mx is None or my is None:
            continue
        if r.get("first_raw_x_cm") is None and (r.get("eval") and r.get("perception_correction")):
            continue                     # corrected values without the raw ones: can't refit from them
        P.append([mx / 100, my / 100])
        Q.append([r["true_x_cm"] / 100, r["true_y_cm"] / 100])
        used.append(r)
    return np.array(P).reshape(-1, 2), np.array(Q).reshape(-1, 2), used


def arm_pairs(runs, since):
    touch = ER.load_touch(runs, since)
    P = np.array([[r["target_x_cm"] / 100, r["target_y_cm"] / 100] for r in touch]).reshape(-1, 2)
    Q = np.array([[r["measured_x_cm"] / 100, r["measured_y_cm"] / 100] for r in touch]).reshape(-1, 2)
    H = [(r["target_x_cm"] / 100, (r["measured_height_cm"] - 1.0) / 100, r["measured_height_cm"] <= 0.2)
         for r in touch if r.get("measured_height_cm") is not None]
    return P, Q, H


def fit_height(H):
    if not H:
        return 0.0, 0.0, ""
    x = np.array([h[0] for h in H])
    dz = np.array([h[1] for h in H])
    touching = sum(h[2] for h in H)
    note = (f"; {touching} of {len(H)} points were touching the floor, so the arm is AT LEAST that low there "
            "- run --touch-grid again after this correction to check" if touching else "")
    if len(H) >= 4 and np.ptp(x) >= 0.04:
        A = np.c_[np.ones_like(x), x - 0.25]
        (dz0, dz1), *_ = np.linalg.lstsq(A, dz, rcond=None)
        return float(dz0), float(dz1), note
    return float(dz.mean()), 0.0, note


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(REPO, "runs"))
    ap.add_argument("--since", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--remove", action="store_true")
    ap.add_argument("--only", choices=["camera", "arm"], default=None)
    ap.add_argument("--object", default=None,
                    help="fit the camera correction from this object's trials only, e.g. 'water bottle'")
    args = ap.parse_args()

    files = {"camera": os.path.join(REPO, "perception_correction.json"),
             "arm": os.path.join(REPO, "arm_correction.json")}
    if args.remove:
        for f in files.values():
            if os.path.exists(f):
                os.remove(f)
                print("removed", f)
        return

    # ---- camera side
    if args.only in (None, "camera"):
        P, Q, used = perception_pairs(args.runs, args.since, args.object)
        print(f"\n=== Camera / perception: {len(P)} trials with a measured truth ===")
        model, scores = choose(P, Q, min_pts=4)
        if model is None:
            print("  need at least 4 (better 8+) --eval trials with the truth typed in. Skipping.")
        else:
            c = fit(model, P, Q)
            before, after = rms(P - Q), rms(apply(c, P) - Q)
            sessions = len({r["run"] for r in used})
            print(f"  error before: {before*100:.1f} cm RMS   after (fitted): {after*100:.1f} cm   "
                  f"on left-out trials: {scores[model]*100:.1f} cm   [model: {model}]")
            print("  left-out error of each model: " + ", ".join(f"{m} {v*100:.1f} cm" for m, v in scores.items()))
            print("  what it means: the camera's view is " + describe(c, "position"))
            if model == "similarity" and sessions < 2:
                print("  note: all from one session. The SLAM scale changes every start-up, so the distance part "
                      "may not carry over - add trials from a second session.")
            c.update(model=model, n=len(P), sessions=sessions, rms_before_m=before, rms_after_m=after,
                     rms_leave_one_out_m=scores[model], summary=describe(c, "position"))
            if not args.dry_run:
                with open(files["camera"], "w") as f:
                    json.dump(c, f, indent=2)
                print(f"  saved {files['camera']}")

    # ---- arm side
    if args.only in (None, "arm"):
        P, Q, H = arm_pairs(args.runs, args.since)
        print(f"\n=== Arm: {len(P)} touch points ===")
        model, scores = choose(P, Q, min_pts=4)
        if model is None and not H:
            print("  need --touch-grid data (at least 4 points). Skipping.")
        else:
            c = fit(model, P, Q) if model else dict(scale=1.0, theta_deg=0.0, t_m=[0.0, 0.0])
            if model:
                before, after = rms(Q - P), rms(apply(c, P) - Q)
                print(f"  floor position error before: {before*100:.1f} cm RMS   after: {after*100:.1f} cm   "
                      f"on left-out points: {scores[model]*100:.1f} cm   [model: {model}]")
                print("  what it means: the arm reaches " + describe(c, "reach"))
            dz0, dz1, note = fit_height(H)
            if H:
                print(f"  height: {dz0*100:+.1f} cm at 25 cm out"
                      + (f", changing {dz1*10:+.1f} cm per 10 cm further out" if abs(dz1 * 10) >= 0.05 else "")
                      + " (negative = lower than sent)" + note)
                c.update(dz0_m=dz0, dz1=dz1)
            c.update(model=model, n=len(P), summary=describe(c, "reach")
                     + (f"; height {dz0*100:+.1f} cm" if H else ""))
            if not args.dry_run:
                with open(files["arm"], "w") as f:
                    json.dump(c, f, indent=2)
                print(f"  saved {files['arm']}")

    if not args.dry_run:
        print("\npick_run.py will use these from the next run (it prints 'using ...correction.json').\n"
              "Check them: run the tests again - the report shows errors before vs after the correction.")


if __name__ == "__main__":
    main()
