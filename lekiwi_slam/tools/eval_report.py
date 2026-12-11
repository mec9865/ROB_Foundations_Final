#!/usr/bin/env python3
"""Turn the logged trials into numbers and charts for the presentation / website.

Reads every runs/pick-*/picks.json (written by app/pick_run.py, best with --eval) and runs/arm_touch.csv
(written by app/pick_run.py --touch-grid). Writes into eval_report/:
  report.html             everything on one clean page: open it in a browser (also fine for the website)
  trials.csv              one row per trial (everything measured), open it in Excel / Sheets
  summary.md              the headline numbers as tables (paste into slides / the website)
  by_object.png           objects side by side (when more than one object was tested)
  outcomes.png            how each trial ended
  perception_topdown.png  measured vs true bottle positions, seen from above
  error_vs_distance.png   position error against distance (from the --eval truth)
  angle_error.png         bottle-direction error against the true direction
  timing.png              median seconds per phase
  arm_touch.png           arm-only accuracy (target vs measured fingertip)

  python tools/eval_report.py                       # all runs
  python tools/eval_report.py --since 2026-12-09    # only trials from that day on
  python tools/eval_report.py --runs some/other/runs --out my_report
"""
import argparse
import csv
import glob
import json
import math
import os
import statistics as st

import numpy as np

# ---- chart style (light surface; text in ink colours, data in series colours)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"          # categorical slots 1-3, fixed order
SERIES = [BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac"]            # one per object, in this order
MARKERS = ["o", "D", "s", "^", "v"]                            # second cue, so colour is never alone
OBJ_STYLE = {}                                                 # object -> (colour, marker), set in main()


GRASP_TRIED = ("picked up", "missed", "tissue pulled out")    # outcomes where the arm actually tried


def set_object_styles(rows):
    """Colour and marker per object, alphabetical, so an object keeps its colour across reruns/filters."""
    OBJ_STYLE.clear()
    for i, o in enumerate(sorted({r["object"] for r in rows})):
        OBJ_STYLE[o] = (SERIES[i % len(SERIES)], MARKERS[i % len(MARKERS)])


def objects(rows):
    return sorted({r["object"] for r in rows})
GOOD, CRITICAL, NEUTRAL = "#0aac23", "#dc3c3d", "#9c9c9c"     # status: success / failure


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "lines.linewidth": 2, "axes.axisbelow": True,
    })
    return plt


# ------------------------------------------------------------------ load
def load_exclude(runs_dir):
    """runs/exclude.txt: one trial id per line (as in the 'id' column of trials.csv, e.g.
    pick-20261209-153012#3), or a whole session (pick-20261209-153012), or an arm-touch row by its time
    (touch 2026-12-09 15:20:11). '#' at the start of a line = comment."""
    path = os.path.join(runs_dir, "exclude.txt")
    out = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.split("  #")[0].strip()
                if line and not line.startswith("#"):
                    out.add(line)
    return out


def load_trials(runs_dir, since=None, exclude=None):
    exclude = load_exclude(runs_dir) if exclude is None else exclude
    rows = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "pick-*", "picks.json"))):
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        for t in data:
            if "trial" not in t:                # logs from before the evaluation logging: skip
                continue
            if since and t.get("time", "") < since:
                continue
            r = flatten(t)
            if r["id"] in exclude or r["run"] in exclude:
                continue
            rows.append(r)
    return rows


def flatten(t):
    word = t.get("word") or ""
    r = dict(id=f"{t.get('run')}#{t.get('trial')}", run=t.get("run"), trial=t.get("trial"), time=t.get("time"),
             object=(t.get("object") or word.split(",")[0]).strip().lower() or "?", word=word,
             outcome=t.get("outcome"), note=t.get("note", ""))
    for k in ("t_find_s", "t_approach_s", "t_plan_s", "t_grasp_s", "t_putdown_s", "t_total_s",
              "gripper_reading", "radius", "n_points", "frames", "floor_k", "floor_pitch", "scale"):
        r[k] = t.get(k)
    su = t.get("startup") or {}
    r.update(startup_scale=su.get("scale"), startup_rotation_deg=su.get("rotation_deg"),
             startup_points=su.get("tracked_points"), slam_restarts=su.get("slam_restarts"))
    fd = t.get("find") or {}
    r.update(best_score=fd.get("best_score"), searched_deg=fd.get("searched_deg"))
    first = t.get("first") or {}
    for k, v in first.items():
        r["first_" + k] = v
    for k, v in (t.get("first_truth") or {}).items():
        r[k] = v
    aims = t.get("aim_checks_cm") or []
    if aims:
        r["aim_fwd_cm"], r["aim_left_cm"] = aims[-1]
        r["aim_err_cm"] = math.hypot(*aims[-1])
    opts = t.get("options") or {}
    r.update(eval=opts.get("eval"), cam_offset_x=opts.get("cam_offset_x"), cam_tilt=opts.get("cam_tilt"),
             perception_correction=bool(opts.get("perception_correction")),
             arm_correction=bool(opts.get("arm_correction")))
    return r


def load_touch(runs_dir, since=None, exclude=None):
    exclude = load_exclude(runs_dir) if exclude is None else exclude
    path = os.path.join(runs_dir, "arm_touch.csv")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if (not since or r["time"] >= since)
                and f"touch {r['time']}" not in exclude]
    for r in rows:
        r.pop(None, None)
        for k in list(r):
            if k != "time":
                r[k] = float(r[k]) if r[k] not in ("", None) else None
    return rows


# ------------------------------------------------------------------ numbers
def vals(rows, key, absval=False):
    out = [r[key] for r in rows if r.get(key) is not None]
    return [abs(v) for v in out] if absval else out


def stats(v):
    if not v:
        return None
    a = np.asarray(v, float)
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)), rmse=float(np.sqrt((a ** 2).mean())),
                max=float(a.max()))


def fmt(x, d=1):
    return "-" if x is None else f"{x:.{d}f}"


def table(header, body):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(out)


def summary_md(rows, touch):
    L = ["# LeKiwi: find-and-pick evaluation", ""]
    n = len(rows)
    by = {}
    for r in rows:
        by[r["outcome"]] = by.get(r["outcome"], 0) + 1
    grasped = [r for r in rows if r["outcome"] in GRASP_TRIED]
    picked = sum(r["outcome"] == "picked up" for r in rows)
    found = sum(r["outcome"] not in ("not found",) for r in rows)
    L += ["## Outcomes", "",
          f"{n} trials over {len({r['run'] for r in rows})} session(s).", "",
          table(["Result", "Trials", "Share"], [[k, v, f"{100 * v / n:.0f}%"] for k, v in
                                               sorted(by.items(), key=lambda kv: -kv[1])]), "",
          table(["Metric", "Value"], [
              ["Object found and measured", f"{found}/{n} ({100 * found / max(n, 1):.0f}%)"],
              ["Picked up, of grasps tried", f"{picked}/{len(grasped)}"
               + (f" ({100 * picked / len(grasped):.0f}%)" if grasped else "")],
              ["Picked up, of all trials", f"{picked}/{n} ({100 * picked / max(n, 1):.0f}%)"],
          ]), ""]

    if rows:
        body = []
        for o in objects(rows):
            sub = [r for r in rows if r["object"] == o]
            f = sum(r["outcome"] != "not found" for r in sub)
            g = [r for r in sub if r["outcome"] in GRASP_TRIED]
            pk = sum(r["outcome"] == "picked up" for r in sub)
            e = vals(sub, "err_dist_cm")
            body.append([o, len(sub), f"{f}/{len(sub)} ({100 * f / len(sub):.0f}%)",
                         f"{pk}/{len(g)}" if g else "-", fmt(st.median(e)) + " cm" if e else "-",
                         fmt(st.median(vals(sub, "t_find_s")), 0) + " s" if vals(sub, "t_find_s") else "-",
                         fmt(st.median(vals(sub, "best_score")), 2) if vals(sub, "best_score") else "-",
                         fmt(st.median(vals(sub, "first_n_points")), 0) if vals(sub, "first_n_points") else "-"])
        L += ["## By object", "", table(["Object", "Trials", "Found + measured", "Picked up / tried",
                                         "Median position error", "Median time to find", "YOLOE score (median)",
                                         "SLAM points on it (median)"], body), ""]

    ev = [r for r in rows if r.get("err_dist_cm") is not None]
    if ev:
        L += ["## Where it thinks the object is (measured from where it first stops, vs tape measure)", "",
              f"{len(ev)} trials with a measured truth. Across = perpendicular to the bottle (what the jaws need), "
              "along = along it (only for objects with a direction you typed).", ""]
        body = []
        for name, key, unit in [("Position error", "err_dist_cm", "cm"), ("Across the bottle", "err_across_cm", "cm"),
                                ("Along the bottle", "err_along_cm", "cm"), ("Forward/back (x)", "err_x_cm", "cm"),
                                ("Left/right (y)", "err_y_cm", "cm"), ("Direction", "err_angle_deg", "deg")]:
            s = stats(vals(ev, key, absval=True))
            if s:
                body.append([name, s["n"], f"{fmt(s['mean'])} {unit}", f"{fmt(s['median'])} {unit}",
                             f"{fmt(s['rmse'])} {unit}", f"{fmt(s['max'])} {unit}"])
        L += [table(["Error (absolute)", "n", "Mean", "Median", "RMS", "Worst"], body), ""]
        pre = [r for r in ev if not r.get("perception_correction")]
        post = [r for r in ev if r.get("perception_correction")]
        if pre and post:
            body = []
            for name, sub in (("Before the correction", pre), ("With the fitted correction", post)):
                a, b = stats(vals(sub, "err_dist_cm")), stats(vals(sub, "err_across_cm", absval=True))
                body.append([name, a["n"], f"{fmt(a['median'])} cm", f"{fmt(a['rmse'])} cm",
                             f"{fmt(b['median'])} cm" if b else "-"])
            L += ["Calibration (tools/calibrate_from_tests.py):", "",
                  table(["Trials", "n", "Median error", "RMS error", "Median across"], body), ""]
        body = []
        for lo, hi in [(0, 50), (50, 80), (80, 1000)]:
            sub = [r for r in ev if lo <= r["true_range_cm"] < hi]
            s = stats(vals(sub, "err_dist_cm"))
            if s:
                label = f"{lo}-{hi} cm" if hi < 1000 else f"{lo}+ cm"
                body.append([label, s["n"], fmt(s["median"]), fmt(s["max"])])
        if body:
            L += ["By distance from the arm:", "", table(["True distance", "n", "Median error (cm)",
                                                          "Worst (cm)"], body), ""]
        if len(objects(ev)) > 1:
            body = []
            for o in objects(ev):
                sub = [r for r in ev if r["object"] == o]
                a, x, y = stats(vals(sub, "err_dist_cm")), stats(vals(sub, "err_x_cm")), stats(vals(sub, "err_y_cm"))
                body.append([o, a["n"], fmt(a["median"]), fmt(a["rmse"]), fmt(a["max"]), f"{x['mean']:+.1f}",
                             f"{y['mean']:+.1f}"])
            L += ["By object (bias = average signed error: + means it measures too far / too far left):", "",
                  table(["Object", "n", "Median (cm)", "RMS (cm)", "Worst (cm)", "Bias forward (cm)",
                         "Bias left (cm)"], body), ""]

    aim = vals(rows, "aim_err_cm")
    if aim:
        s = stats(aim)
        L += ["## Aim check up close (fingertip vs the middle of the bottle, after driving up)", "",
              table(["n", "Median", "RMS", "Worst"], [[s["n"], f"{fmt(s['median'])} cm", f"{fmt(s['rmse'])} cm",
                                                       f"{fmt(s['max'])} cm"]]), ""]

    body = []
    for name, key in [("Find + measure", "t_find_s"), ("Drive up + re-measure", "t_approach_s"),
                      ("Plan the grasp", "t_plan_s"), ("Grasp + lift", "t_grasp_s"), ("Put down", "t_putdown_s"),
                      ("Whole trial (incl. typing)", "t_total_s")]:
        v = vals(rows, key)
        if v:
            body.append([name, len(v), fmt(st.median(v)), fmt(min(v)), fmt(max(v))])
    if body:
        L += ["## Time per phase (seconds)", "", table(["Phase", "n", "Median", "Fastest", "Slowest"], body), ""]

    body = []
    for name, key, d in [("YOLOE best score", "best_score", 2), ("SLAM points on the object", "n_points", 0),
                         ("Frames used", "frames", 0), ("Start-up scale (m per SLAM unit)", "startup_scale", 3),
                         ("Start-up tracked points", "startup_points", 0),
                         ("Floor check: distance factor", "floor_k", 3),
                         ("Floor check: camera tilt error (deg)", "floor_pitch", 1)]:
        v = vals(rows, key)
        if v:
            body.append([name, len(v), fmt(st.median(v), d), fmt(min(v), d), fmt(max(v), d)])
    if body:
        L += ["## Perception and SLAM details", "", table(["Quantity", "n", "Median", "Min", "Max"], body), ""]

    if touch:
        s = stats([r["err_cm"] for r in touch])
        body = [["Position on the floor", s["n"], f"{fmt(s['mean'])} cm", f"{fmt(s['median'])} cm",
                 f"{fmt(s['max'])} cm"]]
        hz = [r["measured_height_cm"] - 1.0 for r in touch if r.get("measured_height_cm") is not None]
        if hz:
            h = stats([abs(v) for v in hz])
            body.append(["Height (sent to 1 cm up)", h["n"], f"{fmt(h['mean'])} cm", f"{fmt(h['median'])} cm",
                         f"{fmt(h['max'])} cm"])
        L += ["## Arm on its own (fingertip sent to a point, measured with a ruler)", "",
              table(["Error", "n", "Mean", "Median", "Worst"], body), ""]
        if hz:
            on_floor = sum(r["measured_height_cm"] <= 0.2 for r in touch if r.get("measured_height_cm") is not None)
            L += [f"Height: on average {fmt(-st.mean(hz))} cm {'lower' if st.mean(hz) < 0 else 'higher'} than sent; "
                  f"touched the floor at {on_floor} of {len(hz)} points.", ""]
    notes = [r for r in rows if r.get("note")]
    if notes:
        L += ["## Notes typed during the trials", ""] + [f"- trial {r['run']}#{r['trial']} ({r['outcome']}): "
                                                         f"{r['note']}" for r in notes] + [""]
    return "\n".join(L)


# ------------------------------------------------------------------ charts
def left_is_positive(ax):
    """The horizontal axis shows -y so the robot's left is on the left; label ticks with the real y."""
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{-v:g}" if v else "0"))


def label_bars(ax, bars, fmtstr="{:.0f}", inside=False):
    for b in bars:
        w = b.get_width()
        ax.text(w + 0.02 * ax.get_xlim()[1], b.get_y() + b.get_height() / 2, fmtstr.format(w),
                va="center", ha="left", color=INK, fontsize=10)


def chart_outcomes(plt, rows, out):
    order = ["picked up", "missed", "tissue pulled out", "skipped", "no grasp plan", "end-on (no direction)", "not found",
             "measured (no arm)", "measured", "stopped (Esc)"]
    counts = [(k, sum(r["outcome"] == k for r in rows)) for k in order]
    counts = [c for c in counts if c[1]] + [(k, sum(r["outcome"] == k for r in rows)) for k in
                                            sorted({r["outcome"] for r in rows} - set(order))]
    if not counts:
        return
    status = {"picked up": GOOD, "missed": CRITICAL, "not found": CRITICAL, "tissue pulled out": CRITICAL}
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(counts) + 1.4))
    y = np.arange(len(counts))[::-1]
    bars = ax.barh(y, [c[1] for c in counts], height=0.6, color=[status.get(c[0], NEUTRAL) for c in counts],
                   edgecolor="white", linewidth=2)
    ax.set_yticks(y, [c[0] for c in counts])
    ax.set_xlim(0, max(c[1] for c in counts) * 1.2)
    ax.set_xlabel("trials")
    ax.grid(axis="y", visible=False)
    label_bars(ax, bars)
    ax.set_title(f"How the {len(rows)} trials ended", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "outcomes.png"))
    plt.close(fig)


def chart_topdown(plt, rows, out):
    ev = [r for r in rows if r.get("err_dist_cm") is not None]
    if not ev:
        return
    fig, ax = plt.subplots(figsize=(6.6, 6.8))
    for r in ev:   # robot's y (left) is drawn to the LEFT: plot -y on the horizontal axis
        ax.plot([-r["true_y_cm"], -r["first_y_cm"]], [r["true_x_cm"], r["first_x_cm"]], color=AXIS, lw=1.2,
                zorder=1)
    ax.scatter([-r["true_y_cm"] for r in ev], [r["true_x_cm"] for r in ev], s=100, facecolors="white",
               edgecolors=INK, linewidths=2, zorder=3, label="True middle (tape measure)")
    for o in objects(ev):
        sub = [r for r in ev if r["object"] == o]
        c, m = OBJ_STYLE[o]
        ax.scatter([-r["first_y_cm"] for r in sub], [r["first_x_cm"] for r in sub], s=64, color=c, marker=m,
                   edgecolors="white", linewidths=1.5, zorder=4, label=f"Measured: {o}")
    ax.scatter([0], [0], marker="s", s=120, color=INK, zorder=5)
    ax.annotate("arm base", (0, 0), xytext=(8, -4), textcoords="offset points", color=INK2, fontsize=10)
    ax.set_aspect("equal")
    lim = max(max(abs(r["true_y_cm"]) for r in ev), 20) + 15
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-10, max(max(r["true_x_cm"] for r in ev), max(r["first_x_cm"] for r in ev)) + 15)
    ax.set_xlabel("← robot's left (+)      cm to the side      robot's right (−) →")
    ax.set_ylabel("cm straight ahead of the arm")
    left_is_positive(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_title("Measured vs true positions (top view)", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "perception_topdown.png"))
    plt.close(fig)


def chart_error_vs_distance(plt, rows, out):
    ev = [r for r in rows if r.get("err_dist_cm") is not None]
    if not ev:
        return
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for o in objects(ev):
        sub = [r for r in ev if r["object"] == o]
        c, m = OBJ_STYLE[o]
        ax.scatter([r["true_range_cm"] for r in sub], [r["err_dist_cm"] for r in sub], s=64, color=c, marker=m,
                   edgecolors="white", linewidths=1.5, label=o, zorder=3)
    ax.set_xlabel("true distance from the arm (cm)")
    ax.set_ylabel("position error (cm)")
    ax.set_ylim(bottom=0)
    if len(objects(ev)) > 1:
        ax.legend(loc="upper left")
    ax.set_title("Position error vs distance" + (" by object" if len(objects(ev)) > 1 else ""), loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "error_vs_distance.png"))
    plt.close(fig)


def chart_angle(plt, rows, out):
    ev = [r for r in rows if r.get("err_angle_deg") is not None]
    if not ev:
        return
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for o in objects(ev):
        sub = [r for r in ev if r["object"] == o]
        c, m = OBJ_STYLE[o]
        ax.scatter([r["true_angle_deg"] for r in sub], [r["err_angle_deg"] for r in sub], s=64, color=c, marker=m,
                   edgecolors="white", linewidths=1.5, zorder=3, label=o)
    ax.axhline(0, color=AXIS, lw=1)
    if len(objects(ev)) > 1:
        ax.legend(loc="upper left")
    ax.set_xlabel("true direction (deg): 0 = pointing away, ±90 = lying across")
    ax.set_ylabel("direction error (deg)")
    ax.set_title("Direction error", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "angle_error.png"))
    plt.close(fig)


def chart_by_object(plt, rows, out):
    """Side-by-side panels (one measure each, never two scales on one axis), one bar per object."""
    objs = objects(rows)
    if len(objs) < 2:
        return
    panels = []

    def per(fn):
        return [fn([r for r in rows if r["object"] == o]) for o in objs]

    panels.append(("Found + measured (%)", per(lambda s: 100 * sum(r["outcome"] != "not found" for r in s)
                                                / len(s)), "{:.0f}%"))
    e = per(lambda s: st.median(vals(s, "err_dist_cm")) if vals(s, "err_dist_cm") else None)
    if any(v is not None for v in e):
        panels.append(("Median position error (cm)", e, "{:.1f}"))
    panels.append(("Median time to find (s)", per(lambda s: st.median(vals(s, "t_find_s"))
                                                  if vals(s, "t_find_s") else None), "{:.0f}"))
    sc = per(lambda s: st.median(vals(s, "best_score")) if vals(s, "best_score") else None)
    if any(v is not None for v in sc):
        panels.append(("YOLOE score (median)", sc, "{:.2f}"))
    pk = per(lambda s: (100 * sum(r["outcome"] == "picked up" for r in s)
                        / max(1, sum(r["outcome"] in GRASP_TRIED for r in s)))
             if any(r["outcome"] in GRASP_TRIED for r in s) else None)
    if any(v is not None for v in pk):
        panels.append(("Picked up, of grasps tried (%)", pk, "{:.0f}%"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.6))
    axes = np.atleast_1d(axes)
    for ax, (title, v, f) in zip(axes, panels):
        x = np.arange(len(objs))
        hv = [0 if a is None else a for a in v]
        bars = ax.bar(x, hv, width=0.62, color=[OBJ_STYLE[o][0] for o in objs], edgecolor="white", linewidth=2)
        for b, a in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), "n/a" if a is None else f.format(a),
                    ha="center", va="bottom", fontsize=10, color=INK)
        ax.set_xticks(x, objs, rotation=20, ha="right")
        ax.set_ylim(0, max(hv + [1e-9]) * 1.2)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left", fontsize=11)
    fig.suptitle("Comparing objects", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "by_object.png"))
    plt.close(fig)


def chart_timing(plt, rows, out):
    phases = [("Find + measure", "t_find_s"), ("Drive up + re-measure", "t_approach_s"),
              ("Plan the grasp", "t_plan_s"), ("Grasp + lift", "t_grasp_s"), ("Put down", "t_putdown_s")]
    data = [(n, st.median(vals(rows, k))) for n, k in phases if vals(rows, k)]
    if not data:
        return
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(data) + 1.4))
    y = np.arange(len(data))[::-1]
    bars = ax.barh(y, [d[1] for d in data], height=0.6, color=BLUE, edgecolor="white", linewidth=2)
    ax.set_yticks(y, [d[0] for d in data])
    ax.set_xlim(0, max(d[1] for d in data) * 1.25)
    ax.set_xlabel("median seconds")
    ax.grid(axis="y", visible=False)
    label_bars(ax, bars, "{:.1f} s")
    ax.set_title("Where the time goes", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "timing.png"))
    plt.close(fig)


def chart_touch(plt, touch, out):
    if not touch:
        return
    fig, ax = plt.subplots(figsize=(6, 6))
    for r in touch:
        ax.plot([-r["target_y_cm"], -r["measured_y_cm"]], [r["target_x_cm"], r["measured_x_cm"]], color=AXIS,
                lw=1.2, zorder=1)
    ax.scatter([-r["target_y_cm"] for r in touch], [r["target_x_cm"] for r in touch], s=90, facecolors="white",
               edgecolors=INK, linewidths=2, zorder=3, label="Where the arm was sent")
    ax.scatter([-r["measured_y_cm"] for r in touch], [r["measured_x_cm"] for r in touch], s=64, color=AQUA,
               edgecolors="white", linewidths=1.5, zorder=4, label="Where the fingertip really went")
    ax.set_aspect("equal")
    ax.margins(0.12)
    ax.set_xlabel("← robot's left (+)      cm to the side      robot's right (−) →")
    ax.set_ylabel("cm straight ahead of the arm")
    left_is_positive(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16))
    s = stats([r["err_cm"] for r in touch])
    ax.set_title(f"Arm accuracy on its own: median {s['median']:.1f} cm", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "arm_touch.png"))
    plt.close(fig)



# ------------------------------------------------------------------ HTML page (clean view / website)
CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:#191919;background:#fafafa;
     margin:0;padding:32px 20px;line-height:1.5}
main{max-width:1100px;margin:0 auto}
h1{font-size:28px;margin:0 0 4px} h2{font-size:19px;margin:36px 0 10px;padding-top:8px;border-top:1px solid #e7e7e7}
.sub{color:#666;margin:0 0 24px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:8px 0 8px}
.tile{background:#fff;border:1px solid #e7e7e7;border-radius:10px;padding:14px 16px}
.tile .v{font-size:30px;font-weight:700} .tile .l{color:#666;font-size:13px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:14px}
.charts figure{margin:0;background:#fff;border:1px solid #e7e7e7;border-radius:10px;padding:10px}
.charts img{width:100%;height:auto;display:block}
table{border-collapse:collapse;background:#fff;border:1px solid #e7e7e7;border-radius:8px;overflow:hidden;
      font-size:14px;margin:6px 0 14px;width:auto;max-width:100%}
th,td{padding:7px 12px;text-align:left;border-bottom:1px solid #f0f0f0;white-space:nowrap}
th{background:#f4f4f4;font-weight:600;color:#333}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.wrap{overflow-x:auto}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600}
.ok{background:#e6f6e8;color:#0a6b17} .bad{background:#fdeaea;color:#a12727} .mid{background:#f1f1f1;color:#444}
p.note,li{color:#333}
"""


def _md_to_html(md):
    """The small markdown subset summary_md writes: #/## headings, | tables |, - bullets, paragraphs."""
    import html as H
    out, lines, i = [], md.split("\n"), 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("# "):
            i += 1
            continue                                   # the page has its own title
        if ln.startswith("## "):
            out.append(f"<h2>{H.escape(ln[3:])}</h2>")
        elif ln.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            head, body = block[0], [r for r in block[2:]]
            t = ["<div class=wrap><table><tr>" + "".join(f"<th>{H.escape(c)}</th>" for c in head) + "</tr>"]
            for r in body:
                t.append("<tr>" + "".join(
                    f"<td class={'num' if c[:1].isdigit() or c[:1] in '-+' and c[1:2].isdigit() else ''}>"
                    f"{H.escape(c)}</td>" for c in r) + "</tr>")
            out.append("".join(t) + "</table></div>")
            continue
        elif ln.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{H.escape(lines[i][2:])}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue
        elif ln.strip():
            out.append(f"<p class=note>{H.escape(ln)}</p>")
        i += 1
    return "\n".join(out)


def write_html(rows, touch, out, md):
    import base64
    import html as H
    n = len(rows)
    picked = sum(r["outcome"] == "picked up" for r in rows)
    grasped = sum(r["outcome"] in GRASP_TRIED for r in rows)
    ev = [r for r in rows if r.get("err_dist_cm") is not None]
    tiles = []
    if n:
        tiles.append((f"{picked}/{grasped}" if grasped else "-", "picked up, of grasps tried"))
        found = sum(r["outcome"] != "not found" for r in rows)
        tiles.append((f"{100 * found / n:.0f}%", f"found and measured ({found}/{n} trials)"))
    if ev:
        tiles.append((f"{st.median(vals(ev, 'err_dist_cm')):.1f} cm", "median position error (camera)"))
        if vals(ev, "err_across_cm"):
            tiles.append((f"{st.median(vals(ev, 'err_across_cm', absval=True)):.1f} cm",
                          "median error across the object"))
    aim = vals(rows, "aim_err_cm")
    if aim:
        tiles.append((f"{st.median(aim):.1f} cm", "median aim error up close"))
    if touch:
        tiles.append((f"{st.median([r['err_cm'] for r in touch]):.1f} cm", "median arm error on its own"))
    tiles_html = "<div class=tiles>" + "".join(
        f"<div class=tile><div class=v>{H.escape(v)}</div><div class=l>{H.escape(l)}</div></div>"
        for v, l in tiles) + "</div>"

    figs = []
    for name, cap in [("by_object.png", "Comparing objects"), ("outcomes.png", "How the trials ended"), ("timing.png", "Time per phase"),
                      ("perception_topdown.png", "Measured vs true positions"),
                      ("error_vs_distance.png", "Position error vs distance"),
                      ("angle_error.png", "Bottle direction error"), ("arm_touch.png", "Arm accuracy on its own")]:
        path = os.path.join(out, name)
        if os.path.exists(path):
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            figs.append(f"<figure><img alt='{H.escape(cap)}' src='data:image/png;base64,{b64}'></figure>")
    charts_html = ("<h2>Charts</h2><div class=charts>" + "".join(figs) + "</div>") if figs else ""

    def badge(o):
        cls = "ok" if o == "picked up" else "bad" if o in ("missed", "not found", "tissue pulled out") else "mid"
        return f"<span class='badge {cls}'>{H.escape(o)}</span>"

    def num(v, d=1, suffix=""):
        return "" if v is None else f"{v:.{d}f}{suffix}"

    trows = []
    for r in rows:
        trows.append("<tr>" + "".join([
            f"<td>{H.escape(str(r['id']))}</td>", f"<td>{H.escape(str(r.get('time') or ''))[11:16]}</td>",
            f"<td>{H.escape(r['object'])}</td>",
            f"<td>{badge(r['outcome'])}</td>",
            f"<td class=num>{num(r.get('true_range_cm'), 0)}</td>",
            f"<td class=num>{num(r.get('err_dist_cm'))}</td>",
            f"<td class=num>{num(abs(r['err_across_cm']) if r.get('err_across_cm') is not None else None)}</td>",
            f"<td class=num>{num(abs(r['err_angle_deg']) if r.get('err_angle_deg') is not None else None, 0)}</td>",
            f"<td class=num>{num(r.get('aim_err_cm'))}</td>", f"<td class=num>{num(r.get('t_find_s'), 0)}</td>",
            f"<td class=num>{num(r.get('t_total_s'), 0)}</td>", f"<td>{H.escape(r.get('note') or '')}</td>"]) + "</tr>")
    trials_html = ""
    if trows:
        trials_html = ("<h2>Every trial</h2><div class=wrap><table><tr><th>Trial</th><th>Time</th><th>Object</th><th>Result</th>"
                       "<th>Distance (cm)</th><th>Position error (cm)</th><th>Across (cm)</th>"
                       "<th>Angle error (deg)</th><th>Aim error (cm)</th><th>Find (s)</th><th>Total (s)</th>"
                       "<th>Note</th></tr>" + "".join(trows) + "</table></div>")

    page = (f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport "
            f"content='width=device-width,initial-scale=1'><title>LeKiwi pick evaluation</title>"
            f"<style>{CSS}</style></head><body><main><h1>LeKiwi: find and pick a named object</h1>"
            f"<p class=sub>YOLOE open-vocabulary detection + ORB-SLAM3 monocular depth + SO-101 grasp. "
            f"{n} trials, report made {__import__('time').strftime('%Y-%m-%d %H:%M')}.</p>"
            f"{tiles_html}{charts_html}{_md_to_html(md)}{trials_html}</main></body></html>")
    with open(os.path.join(out, "report.html"), "w") as f:
        f.write(page)


# ------------------------------------------------------------------ main
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(here, "..", "runs"))
    ap.add_argument("--out", default=os.path.join(here, "..", "eval_report"))
    ap.add_argument("--since", default=None, help="only trials from this date/time on, e.g. 2026-12-09")
    args = ap.parse_args()

    excl = load_exclude(args.runs)
    rows = load_trials(args.runs, args.since, excl)
    touch = load_touch(args.runs, args.since, excl)
    if excl:
        print(f"leaving out {len(excl)} entr{'y' if len(excl) == 1 else 'ies'} listed in "
              f"{os.path.join(args.runs, 'exclude.txt')}")
    if not rows and not touch:
        raise SystemExit(f"No evaluation trials found under {os.path.abspath(args.runs)}. Run "
                         "app/pick_run.py --eval first (older runs have no trial records).")
    os.makedirs(args.out, exist_ok=True)
    if rows:
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(os.path.join(args.out, "trials.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    md = summary_md(rows, touch) if rows else "# Arm accuracy\n"
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(md)
    plt = setup_mpl()
    set_object_styles(rows)
    if rows:
        chart_by_object(plt, rows, args.out)
        chart_outcomes(plt, rows, args.out)
        chart_topdown(plt, rows, args.out)
        chart_error_vs_distance(plt, rows, args.out)
        chart_angle(plt, rows, args.out)
        chart_timing(plt, rows, args.out)
    chart_touch(plt, touch, args.out)
    write_html(rows, touch, args.out, md)
    print(f"{len(rows)} trials, {len(touch)} arm-touch points -> {os.path.abspath(args.out)}")
    for name in sorted(os.listdir(args.out)):
        print("  ", name)


if __name__ == "__main__":
    main()
