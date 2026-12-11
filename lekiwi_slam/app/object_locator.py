"""Find a named object's 3D position: YOLOE outlines it, ORB-SLAM3's tracked points give the depth.

Per frame (SLAM tracking OK, object detected):
  1. Convert the points ORB-SLAM3 tracked in THIS frame (pose.tracked, SLAM units) to the metric
     floor frame with geometry.FloorFrame.
  2. Project them into the image and keep the ones inside the object's outline (slightly grown).
  3. The outline also covers whatever is BEHIND the object, so sort those points by distance from the
     camera, split where there is a gap, and keep the NEAREST group: the object's visible surface.
Across frames (ObjectEstimate): pool the surface points and report the object's centre, height,
radius and (for a lying bottle) which way it points.

The camera only sees the object's near side, so the centre is moved back by about 0.7 radius
(OBJ_SURFACE_TO_AXIS), ACROSS the bottle's axis, away from the camera (along the viewing direction
when the axis is unknown). The radius comes from the points' height (a lying bottle is 2 r tall), or
the OBJ_RADIUS_DEFAULT_M setting when there are too few points.

Frames and units as in geometry.py: floor frame x forward, y left, z up, metres.
"""
import math

import cv2
import numpy as np

import config as C
import geometry as G


def load_intrinsics(settings_path):
    """K (3x3) and distortion (k1 k2 p1 p2 k3) from the ORB-SLAM3 yaml."""
    fs = cv2.FileStorage(settings_path, cv2.FILE_STORAGE_READ)
    g = lambda k: fs.getNode(k).real()  # noqa: E731
    K = np.array([[g("Camera1.fx"), 0, g("Camera1.cx")], [0, g("Camera1.fy"), g("Camera1.cy")], [0, 0, 1.0]])
    dist = np.array([g("Camera1.k1"), g("Camera1.k2"), g("Camera1.p1"), g("Camera1.p2"), g("Camera1.k3")])
    fs.release()
    return K, dist


# ------------------------------------------------------------------ detection
class Detection:
    def __init__(self, mask, box, score):
        self.mask, self.box, self.score = mask, box, score   # mask: HxW bool, box: (x1, y1, x2, y2)


class Detector:
    """YOLOE with a typed prompt. Several names for the same object: "water bottle, plastic bottle"."""

    def __init__(self, weights=None, conf=None, imgsz=None):
        from ultralytics import YOLOE

        self.model = YOLOE(weights or C.YOLO_WEIGHTS)
        self.conf = C.YOLO_CONF if conf is None else conf
        self.imgsz = imgsz or C.YOLO_IMGSZ
        self.names, self.best_score = [], 0.0

    def set_target(self, text):
        self.names = [w.strip() for w in text.split(",") if w.strip()]
        self.model.set_classes(self.names, self.model.get_text_pe(self.names))

    def detect(self, bgr, conf=None, near_u=None, near_px=100):
        """Best detection above the threshold, or None. self.best_score holds the best score seen.
        conf: threshold for this frame (default YOLO_CONF). near_u: only consider outlines whose centre
        column is within near_px of near_u - used to keep following an object already found with a
        lower threshold (a bottle seen end-on scores much lower than the same bottle side-on)."""
        thr = self.conf if conf is None else conf
        r = self.model.predict(bgr, conf=0.03, imgsz=self.imgsz, verbose=False)[0]
        self.best_score = 0.0
        if r.boxes is None or len(r.boxes) == 0:
            return None
        confs = r.boxes.conf.cpu().numpy()
        boxes = r.boxes.xyxy.cpu().numpy()
        self.best_score = float(confs.max())
        cand = np.nonzero(confs >= thr)[0]
        if near_u is not None and len(cand):
            cu = (boxes[cand, 0] + boxes[cand, 2]) / 2
            cand = cand[np.abs(cu - near_u) < near_px]
        if not len(cand):
            return None
        i = int(cand[np.argmax(confs[cand])])
        box = tuple(float(v) for v in boxes[i])
        mask = np.zeros(bgr.shape[:2], np.uint8)
        if r.masks is not None and len(r.masks.xy) > i and len(r.masks.xy[i]) >= 3:
            cv2.fillPoly(mask, [np.round(r.masks.xy[i]).astype(np.int32)], 1)
        else:                                   # no outline: use the box
            x1, y1, x2, y2 = map(int, box)
            mask[y1:y2, x1:x2] = 1
        return Detection(mask.astype(bool), box, float(confs[i]))


# ------------------------------------------------------------------ geometry per frame
def points_in_mask(P_floor, T_floor_cam, K, dist, mask, dilate_px=None):
    """Floor-frame points whose image projection lies inside the (grown) mask.
    Returns (points Nx3, distance from the camera N)."""
    P_floor = np.asarray(P_floor, float).reshape(-1, 3)
    if len(P_floor) == 0:
        return P_floor, np.zeros(0)
    T_cf = G.inv(T_floor_cam)
    Pc = (T_cf[:3, :3] @ P_floor.T + T_cf[:3, 3:4]).T
    front = Pc[:, 2] > 0.03
    P_floor, Pc = P_floor[front], Pc[front]
    if len(Pc) == 0:
        return P_floor, np.zeros(0)
    uv, _ = cv2.projectPoints(Pc, np.zeros(3), np.zeros(3), K, dist)
    uv = np.round(uv.reshape(-1, 2)).astype(int)
    d = C.OBJ_MASK_DILATE_PX if dilate_px is None else dilate_px
    m = cv2.dilate(mask.astype(np.uint8), np.ones((2 * d + 1, 2 * d + 1), np.uint8)) if d > 0 else mask
    h, w = m.shape
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    inside = np.zeros(len(uv), bool)
    inside[ok] = m[uv[ok, 1], uv[ok, 0]] > 0
    return P_floor[inside], np.linalg.norm(Pc[inside], axis=1)


def nearest_cluster(P, ranges, gap=None, min_pts=3):
    """Group points by distance from the camera (a new group starts at a jump > gap) and return the
    nearest group with at least min_pts points: the object's surface, not the background behind it."""
    gap = C.OBJ_CLUSTER_GAP_M if gap is None else gap
    if len(P) < min_pts:
        return None
    order = np.argsort(ranges)
    r = ranges[order]
    starts = [0] + [i for i in range(1, len(r)) if r[i] - r[i - 1] > gap] + [len(r)]
    for a, b in zip(starts[:-1], starts[1:]):
        if b - a >= min_pts:
            return P[order[a:b]]
    return None


def ray_to_plane(u, v, T_floor_cam, K, dist, z):
    """Where the ray through pixel (u, v) meets the horizontal plane at height z (floor frame)."""
    xn, yn = cv2.undistortPoints(np.array([[[u, v]]], float), K, dist).ravel()
    d = T_floor_cam[:3, :3] @ np.array([xn, yn, 1.0])
    c = T_floor_cam[:3, 3]
    if abs(d[2]) < 1e-9:
        return None
    s = (z - c[2]) / d[2]
    return c + s * d if s > 0 else None


def mask_axis(mask, T_floor_cam, K, dist, z, min_elongation=1.4):
    """Direction (unit x, y in the floor frame) the object's long axis points, from the outline's
    principal axis projected onto the plane at height z. None if the outline isn't elongated
    (e.g. a bottle pointing straight at the camera)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return None
    pts = np.c_[xs, ys].astype(float)
    c = pts.mean(axis=0)
    ev, evec = np.linalg.eigh(np.cov((pts - c).T))
    if ev[0] <= 0 or math.sqrt(ev[1] / ev[0]) < min_elongation:
        return None
    a = evec[:, 1] * 1.5 * math.sqrt(ev[1])
    p1 = ray_to_plane(*(c - a), T_floor_cam, K, dist, z)
    p2 = ray_to_plane(*(c + a), T_floor_cam, K, dist, z)
    if p1 is None or p2 is None:
        return None
    v = (p2 - p1)[:2]
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else None


# ------------------------------------------------------------------ pooling over frames
class ObjectEstimate:
    def __init__(self):
        self.points = []      # per-frame arrays of surface points (floor frame)
        self.cams = []        # camera positions (floor frame)
        self.axes = []        # axis angles (rad) from the outline, when available
        self.frames = 0

    def add(self, surface_pts, cam_pos, axis_xy=None):
        self.points.append(np.asarray(surface_pts, float))
        self.cams.append(np.asarray(cam_pos, float))
        if axis_xy is not None:
            self.axes.append(math.atan2(axis_xy[1], axis_xy[0]))
        self.frames += 1

    def n_distinct(self):
        if not self.points:
            return 0
        P = np.vstack(self.points)
        return len(np.unique(np.round(P / 0.003), axis=0))     # points closer than 3 mm count once

    def result(self):
        """dict: centre (x, y, z), radius, height_top, axis (unit x, y or None), n_points, frames, spread."""
        if not self.points:
            return None
        P = np.vstack(self.points)
        med = np.median(P, axis=0)
        n = self.n_distinct()
        top = float(np.percentile(P[:, 2], 90))
        radius = float(np.clip(top / 2, 0.015, 0.06)) if n >= C.OBJ_MIN_POINTS else C.OBJ_RADIUS_DEFAULT_M
        cam = np.median(np.vstack(self.cams), axis=0)
        view = med[:2] - cam[:2]
        u = view / max(np.linalg.norm(view), 1e-9)
        axis, src, agree = None, "none", 0.0
        if len(self.axes) >= 3:                                 # average of directions (mod 180 deg)
            s, c = np.mean(np.sin(2 * np.array(self.axes))), np.mean(np.cos(2 * np.array(self.axes)))
            agree = math.hypot(s, c)
            if agree > 0.5:                                     # the frames agree
                a = math.atan2(s, c) / 2
                axis, src = np.array([math.cos(a), math.sin(a)]), "outline"
        # With the camera only a few cm above the floor, the outline's direction is fragile (the rays to
        # its ends graze the floor). Second opinion: how the tracked points themselves spread on the floor.
        p_axis, p_len, p_wid = self._points_axis(P, med)
        if axis is None and p_axis is not None and p_len >= max(0.10, 3 * radius):
            axis, src = p_axis, "points"
        if axis is not None:                                    # visible side -> axis: move across the axis,
            back = np.array([-axis[1], axis[0]])                # away from the camera
            back = back if back @ u > 0 else -back
        else:
            back = u
        centre_xy = med[:2] + C.OBJ_SURFACE_TO_AXIS * radius * back
        spread = float(np.median(np.linalg.norm(P[:, :2] - med[:2], axis=1)))
        # Seen end-on (pointing at the camera) the outline isn't elongated: no direction, and only the
        # near end is visible, so the centre along the bottle is unknown. The caller should not grasp.
        end_on = axis is None
        return dict(centre=np.r_[centre_xy, radius], surface=med, radius=radius, height_top=top, axis=axis,
                    n_points=n, frames=self.frames, spread=spread, view_dir=u, end_on=end_on,
                    axis_source=src, axis_frames=len(self.axes), axis_agree=agree,
                    points_length=p_len, points_width=p_wid)

    @staticmethod
    def _points_axis(P, med):
        """Long direction of the tracked points on the floor (unit x, y or None), their length and width
        (about the full extent, from the spread). Points > 20 cm from the middle are ignored."""
        Q = P[np.linalg.norm(P[:, :2] - med[:2], axis=1) < 0.20][:, :2]
        Q = np.unique(np.round(Q, 3), axis=0)
        if len(Q) < 6:
            return None, 0.0, 0.0
        ev, evec = np.linalg.eigh(np.cov((Q - Q.mean(axis=0)).T))
        length, width = 2 * math.sqrt(3 * max(ev[1], 0)), 2 * math.sqrt(3 * max(ev[0], 0))
        if width > 0 and length / width < 2.0:
            return None, length, width
        v = evec[:, 1]
        return v / np.linalg.norm(v), length, width

    def ready(self):
        return self.frames >= C.OBJ_MIN_FRAMES and self.n_distinct() >= C.OBJ_MIN_POINTS


def floor_scale_ratio(P_floor, cam_pos, cam_height, max_range=1.5, min_pts=30):
    """Scale check that doesn't depend on the wheels: see floor_check(). Returns only the ratio."""
    r = floor_check(P_floor, cam_pos, cam_height, None, max_range, min_pts)
    return None if r is None else r[0]


def floor_check(P_floor, cam_pos, cam_height, cam_forward_xy=None, max_range=1.5, min_pts=30):
    """Fit a plane to the tracked FLOOR points. Returns (ratio, pitch_deg) or None (plain floor):
    ratio = the camera's measured height above that plane / the real one (CAM_HEIGHT_M):
      1.10 = every SLAM distance comes out 10% too long (scale), independent of the wheels.
    pitch_deg = how much the floor seems to rise straight ahead of the camera. The real floor is flat,
      so this is how far CAM_TILT_DEG is off: the right value is CAM_TILT_DEG + pitch_deg."""
    if P_floor is None or len(P_floor) < min_pts:
        return None
    d = np.linalg.norm(P_floor[:, :2] - cam_pos[:2], axis=1)
    Q = P_floor[(P_floor[:, 2] < 0.035) & (P_floor[:, 2] > -0.20) & (d < max_range)]   # a wrong scale moves the floor up/down
    if len(Q) < min_pts:
        return None
    keep = np.ones(len(Q), bool)
    for _ in range(3):                                    # least-squares plane, drop the worst, refit
        A = np.c_[Q[keep, 0], Q[keep, 1], np.ones(keep.sum())]
        coef, *_ = np.linalg.lstsq(A, Q[keep, 2], rcond=None)
        res = np.abs(np.c_[Q[:, 0], Q[:, 1], np.ones(len(Q))] @ coef - Q[:, 2])
        keep = res < max(0.006, 2.5 * np.median(res))
        if keep.sum() < min_pts:
            return None
    a, b, c = coef
    h = (cam_pos[2] - a * cam_pos[0] - b * cam_pos[1] - c) / math.sqrt(1 + a * a + b * b)
    if h <= 0:
        return None
    pitch = None
    if cam_forward_xy is not None:
        fwd = np.asarray(cam_forward_xy, float)
        fwd = fwd / max(np.linalg.norm(fwd), 1e-9)
        pitch = math.degrees(math.atan(a * fwd[0] + b * fwd[1]))
    return float(h / cam_height), pitch


def process_frame(det, tracked_world, Twc, floor, K, dist):
    """One frame -> (surface points in the floor frame or None, camera position, outline axis or None)."""
    T_fc = floor.camera_pose(Twc)
    P = floor.points(tracked_world) if tracked_world is not None and len(tracked_world) else np.zeros((0, 3))
    P_in, ranges = points_in_mask(P, T_fc, K, dist, det.mask)
    keep = P_in[:, 2] > C.OBJ_FLOOR_IGNORE_M                   # the floor around it is not the object
    surf = nearest_cluster(P_in[keep], ranges[keep])
    z_axis = float(np.median(surf[:, 2])) if surf is not None else C.OBJ_RADIUS_DEFAULT_M
    axis = mask_axis(det.mask, T_fc, K, dist, z_axis)
    return surf, T_fc[:3, 3], axis
