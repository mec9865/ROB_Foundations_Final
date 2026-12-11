"""Per-object grasps. Edit the measurements in PROFILES for your own objects (a ruler is enough).

The object is chosen from the FIRST name in --word: "tissue box, box" -> "tissue box".
Anything not listed here uses the bottle grasp (top-down, jaws across a lying cylinder).

A TAUGHT grasp beats all of these: run pick_run.py --teach --word "<object>", hold the arm in the pose that
grips the object, and it is saved in app/grasps/<object>.json - relative to where the camera measured the
object, so later picks repeat that pose around wherever the object is (see teach_from_pose below).

Grasps:
  "taught"        your demonstrated pose, repeated relative to the measured object
  "lying"         top-down, jaws closing across a lying bottle/can (the original grasp)
  "tissue_pinch"  top-down onto the box's top centre; pinch the tissue sticking out of the slot
  "handle"        come in HORIZONTALLY at the handle's height (it is too high to reach straight down),
                  slide the fixed finger under the top of the handle, close, lift

All heights are measured from the FLOOR, all sizes in metres.
"""
import json
import math
import os
import time

import numpy as np

import arm_grasp as A
import config as C

PROFILES = {
    "tissue box": dict(
        grasp="tissue_pinch",
        height_m=0.10,          # MEASURE: top of the box above the floor
        depth_m=0.12,           # MEASURE: the box's size front-to-back as it faces the robot
        pinch_above_top_m=0.02,  # pinch the tissue this far above the box top (tissue must stick up more)
        jaw_clearance_m=0.035,  # fixed finger this far in front of the tissue (half the 8 cm opening)
        reach_x_m=0.19,         # where the robot parks the box centre (vertical reach is best ~0.21-0.27)
        holding="ask",          # a tissue is too thin for the gripper reading: you say if it lifted
    ),
    "paper bag": dict(
        grasp="handle",
        handle_top_m=0.30,      # MEASURE: top of the handle loop above the floor (handles standing up)
        grip_below_top_m=0.015,  # where on the handle the jaws close: just under its top
        past_handle_m=0.02,     # push the fingertip this far past the handle before closing
        jaw_clearance_m=0.015,  # fixed finger this far below the handle bar
        reach_x_m=0.26,         # where the robot parks the bag (its measured middle)
        holding="ask",          # a paper handle is thin: you say if it lifted
    ),
}


GRASP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grasps")


def _taught_path(name):
    return os.path.join(GRASP_DIR, name.strip().lower().replace(" ", "_").replace("/", "_") + ".json")


def load_taught(name):
    try:
        with open(_taught_path(name)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def profile_for(name, use_taught=True):
    """The profile for an object name: its taught grasp if there is one, else its built-in grasp, else the
    bottle defaults."""
    p = PROFILES.get(name.strip().lower())
    if p is None:
        for key, val in PROFILES.items():         # 'brown paper bag' matches 'paper bag'
            if key in name.lower():
                p = val
                break
    p = dict(p) if p else dict(grasp="lying", reach_x_m=C.REACH_TARGET_X_M, holding="gripper")
    t = load_taught(name) if use_taught else None
    if t is not None:
        p.update(grasp="taught", taught=t, reach_x_m=t["park_x_m"])
    return p


# ------------------------------------------------------------------ teaching a grasp
def _view_frame(c_xy):
    u = np.asarray(c_xy, float) / max(np.linalg.norm(c_xy), 1e-9)     # from the arm towards the object
    return u, np.array([-u[1], u[0]])                                   # and its left


def teach_from_pose(name, kin, q5, jaw_dir0, centre_cmd, floor_z, park_x, holding):
    """Save the demonstrated grasp relative to the measured object: fingertip offset, finger direction and
    jaw direction in the frame 'towards the object / its left / up', fingertip height above the floor."""
    tip, f = kin.fk(np.asarray(q5, float))
    j = A.jaw_dir(kin, np.asarray(q5, float), jaw_dir0)
    u, v = _view_frame(centre_cmd)
    d = tip[:2] - np.asarray(centre_cmd, float)

    def to_view(vec):
        return [float(vec[0] * u[0] + vec[1] * u[1]), float(vec[0] * v[0] + vec[1] * v[1]), float(vec[2])]

    data = dict(object=name, offset_towards_m=float(d @ u), offset_left_m=float(d @ v),
                tip_above_floor_m=float(tip[2] - floor_z), finger_dir_view=to_view(f), jaw_dir_view=to_view(j),
                park_x_m=float(park_x), holding=holding, q_taught=[float(x) for x in q5],
                taught=time.strftime("%Y-%m-%d %H:%M"))
    os.makedirs(GRASP_DIR, exist_ok=True)
    with open(_taught_path(name), "w") as f_:
        json.dump(data, f_, indent=2)
    return data, _taught_path(name)


def plan_taught(t, kin, centre_cmd, floor_z, rest_q, jaw_dir0):
    """Repeat the taught grasp around the newly measured object; approach along the finger."""
    u, v = _view_frame(centre_cmd)

    def from_view(a):
        return np.r_[a[0] * u + a[1] * v, a[2]]

    tip = np.r_[np.asarray(centre_cmd, float) + t["offset_towards_m"] * u + t["offset_left_m"] * v,
                floor_z + t["tip_above_floor_m"]]
    f = from_view(t["finger_dir_view"])
    j = from_view(t["jaw_dir_view"])
    top_down = f[2] < -0.9
    plan, why = plan_pinch(kin, tip, f, j, 0.0, rest_q, jaw_dir0, approach_dir=f, signed=True,
                           max_dir_err=10.0, top_down=top_down)
    if plan:
        plan["describe"] = (f"your taught grasp: fingertip at x={tip[0]*100:.1f} y={tip[1]*100:.1f} cm, "
                            f"{t['tip_above_floor_m']*100:.1f} cm above the floor, coming in along the finger")
    return plan, why


# ------------------------------------------------------------------ generic grasp planner
def plan_pinch(kin, target, finger_dir, close_dir, clearance, rest_q, jaw_dir0, approach_dir,
               approach_dists=(0.08, 0.06, 0.05, 0.04, 0.03), signed=False, max_dir_err=None, top_down=True):
    """Fingertip to (target - clearance * jaw) with the finger along finger_dir and the jaws closing
    along close_dir (the moving jaw on the far side of the target). Approaches along approach_dir
    (the direction of the final motion). Returns (plan, None) or (None, reason) - same plan layout as
    arm_grasp.plan_lying_grasp, so run_grasp / put_back work unchanged."""
    f = np.asarray(finger_dir, float) / np.linalg.norm(finger_dir)
    w = np.asarray(close_dir, float)
    w = w - (w @ f) * f
    w /= np.linalg.norm(w)
    ad = np.asarray(approach_dir, float) / np.linalg.norm(approach_dir)
    target = np.asarray(target, float)
    max_err = max_dir_err if max_dir_err is not None else getattr(C, "GRASP_MAX_TILT_DEG", 6.0)
    q = np.asarray(rest_q, float)[:5].copy()
    lo, hi = kin.limits[4]
    j = w
    for _ in range(3):                                   # roll so the jaws close along w; re-solve
        tip = target - clearance * j
        q, perr, _ = kin.solve(tip, f, q)
        best = None
        for roll in np.arange(lo, hi + 0.1, 2.0):
            qq = q.copy()
            qq[4] = roll
            jj = A.jaw_dir(kin, qq, jaw_dir0)
            s = (jj @ w) if signed else abs(jj @ w)
            score = -s + 0.001 * abs(roll - q[4]) / 90.0
            if best is None or score < best[0]:
                best = (score, roll, jj)
        q[4] = best[1]
        j = best[2]
    tip = target - clearance * j
    q_grasp, perr, derr = kin.solve(tip, f, q)
    if perr > 0.006:
        return None, (f"the grasp point is out of the arm's reach ({perr*1000:.0f} mm short). Check the "
                      "measurements in app/objects.py, or change this object's reach_x_m there.")
    if derr > max_err:
        return None, (f"the arm can't point the finger the way this grasp needs ({derr:.0f} deg off). "
                      "Change this object's reach_x_m in app/objects.py (try 2-3 cm closer or further).")
    jg = A.jaw_dir(kin, q_grasp, jaw_dir0)
    misalign = math.degrees(math.acos(min(1.0, abs(jg @ w))))
    path = None
    for d in approach_dists:
        pre = tip - d * ad
        trial, s_q, ok = [], q_grasp, True
        for name, tgt in [("above", pre), ("in 1", pre + (tip - pre) * 0.33), ("in 2", pre + (tip - pre) * 0.66)]:
            qq, pe, de = kin.solve(tgt, f, s_q, extra_starts=[q_grasp])
            if pe > 0.005 or de > max_err:
                ok = False
                break
            trial.append((name, qq))
        if ok:
            path = trial + [("grasp", q_grasp)]
            break
    if path is None:
        return None, ("can't make the straight-line approach to the grasp point. Change this object's "
                      "reach_x_m in app/objects.py and run again.")
    up = np.array([0.0, 0.0, 1.0])
    for lift_h in (C.GRASP_LIFT_M, 0.06, 0.04, 0.03):
        ql, pe, de = kin.solve(tip + lift_h * up, f, q_grasp)
        if pe <= 0.006 and de <= 2 * max_err + 5:
            path.append(("lift", ql))
            break
    else:
        return None, "can't lift from the grasp point. Change this object's reach_x_m in app/objects.py."
    if top_down:                                         # swing in high first, then straight down
        above_tip = kin.fk(path[0][1])[0]
        for extra in (0.06, 0.04, 0.02):
            qo, pe, de = kin.solve(above_tip + extra * up, f, path[0][1])
            if pe <= 0.006 and de <= 25:
                path.insert(0, ("over", qo))
                break
    errs = {name: math.degrees(math.acos(max(-1.0, min(1.0, kin.fk(qq)[1] @ f)))) for name, qq in path}
    approach_m = float(np.linalg.norm(kin.fk(path[[n for n, _ in path].index("above")][1])[0] - tip))
    return dict(path=path, tip=tip, jaw_dir=jg, roll=float(q_grasp[4]), misalign_deg=misalign, tilt_deg=derr,
                ik_error_m=perr, tilts=errs, approach_m=approach_m, finger_dir=f.tolist()), None


# ------------------------------------------------------------------ the object grasps
def plan_for(profile, kin, res_base, floor_z, rest_q, jaw_dir0):
    """res_base: the measurement in the ARM frame: centre (xy), surface (xy, visible front),
    axis (xy or None), radius, height_top. Returns (plan, None) or (None, reason)."""
    g = profile["grasp"]
    if g == "taught":
        return plan_taught(profile["taught"], kin, res_base["centre"], floor_z, rest_q, jaw_dir0)
    c = np.asarray(res_base["centre"], float)
    surf = np.asarray(res_base["surface"], float)
    view = surf / max(np.linalg.norm(surf), 1e-9)               # from the arm towards the object
    if g == "tissue_pinch":
        middle = surf + 0.5 * profile["depth_m"] * view          # front face -> centre of the box
        z = floor_z + profile["height_m"] + profile["pinch_above_top_m"]
        if res_base.get("axis") is not None:                     # the slot runs along the long side
            a = np.asarray(res_base["axis"], float)
            close = np.r_[-a[1], a[0], 0.0]
        else:                                                    # box facing the robot: slot left-right
            close = np.r_[view, 0.0]
        plan, why = plan_pinch(kin, np.r_[middle, z], [0, 0, -1], close, profile["jaw_clearance_m"], rest_q,
                               jaw_dir0, approach_dir=[0, 0, -1])
        if plan:
            plan["describe"] = (f"pinch the tissue {profile['pinch_above_top_m']*100:.0f} cm above the box top, "
                                f"at x={middle[0]*100:.1f} y={middle[1]*100:.1f} cm")
        return plan, why
    if g == "handle":
        bar = np.r_[surf, floor_z + profile["handle_top_m"] - profile["grip_below_top_m"]]
        last = None
        # Finger as level as the arm allows: straight at the handle first, then pointing more and more
        # down (the arm can't reach high AND close in with a level finger). The fixed finger always goes
        # UNDER the handle bar and the jaw closes down onto it; straight down, the jaws close across it.
        for pitch in profile.get("pitches_deg", (0, 15, 30, 45, 60, 75, 90)):
            pr = math.radians(pitch)
            f = np.r_[math.cos(pr) * view, -math.sin(pr)]
            up = np.array([0.0, 0.0, 1.0])
            w = up - (up @ f) * f
            w = w / np.linalg.norm(w) if np.linalg.norm(w) > 0.3 else np.r_[view, 0.0]
            target = bar + profile["past_handle_m"] * f
            plan, why = plan_pinch(kin, target, f, w, profile["jaw_clearance_m"], rest_q, jaw_dir0,
                                   approach_dir=f, signed=pitch < 80, max_dir_err=10.0, top_down=pitch >= 80)
            if plan:
                plan["describe"] = (f"finger {pitch} deg below level, fixed finger under the handle at "
                                    f"x={bar[0]*100:.1f} y={bar[1]*100:.1f} cm, "
                                    f"{(bar[2] - floor_z)*100:.0f} cm above the floor")
                plan["pitch_deg"] = pitch
                return plan, None
            last = why
        return None, ("the handle is out of the arm's reach at every finger angle (last: " + last + "). "
                      "Measure handle_top_m in app/objects.py; a lower handle (smaller bag, or handles "
                      "folded down) or parking closer/further (reach_x_m) can help.")
    return A.plan_lying_grasp(kin, c, res_base["axis"], res_base["radius"], floor_z, rest_q, jaw_dir0)
