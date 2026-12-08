"""Live map panel, drawn with OpenCV beside the camera feed in map_run.py.

Shows the ORB-SLAM3 map points (white), the camera path (blue) and the current camera
(green when tracking is OK, orange otherwise), seen from above or from the side. Press `v`
in the camera window to switch view.

Coordinates are ORB-SLAM3's world frame: the camera frame of the first keyframe, with x right,
y down and z forward. "Top" therefore assumes the camera was roughly level when SLAM started.
Distances are in SLAM units until the start-up strafe has measured the scale, then in metres.

Map points are re-read from ORB-SLAM3 on every update, so loop-closure corrections move them.
The path is drawn from the poses as they were reported and is not corrected afterwards.
"""
import math

import cv2
import numpy as np

# name: (axis shown left->right, its sign, axis shown top->bottom, its sign)
VIEWS = {
    "top": (0, +1, 2, -1),    # x to the right, forward (z) up
    "side": (2, +1, 1, +1),   # forward (z) to the right, down (y) down
}
BG = (25, 25, 25)
GRID = (50, 50, 50)
POINT = (215, 215, 215)
PATH = (255, 140, 0)
CAM_OK = (0, 200, 0)
CAM_BAD = (0, 165, 255)


def nice_step(x):
    """Smallest 1/2/5 x 10^k that is >= x."""
    if x <= 0:
        return 1.0
    e = 10 ** math.floor(math.log10(x))
    for m in (1, 2, 5, 10):
        if m * e >= x:
            return m * e
    return 10 * e


class MapView:
    def __init__(self):
        self.view = "top"
        self._center = None   # smoothed view centre (2,)
        self._half = None     # smoothed half-width of the view, SLAM units

    def next_view(self):
        names = list(VIEWS)
        self.view = names[(names.index(self.view) + 1) % len(names)]
        self._center = self._half = None

    def _project(self, P):
        h, sh, v, sv = VIEWS[self.view]
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        return np.stack([sh * P[:, h], sv * P[:, v]], axis=1)

    def _fit(self, pts2d, must_show):
        """Update the smoothed view window: most map points (2-98 percentile) plus the whole path."""
        parts = [must_show] if len(must_show) else []
        if len(pts2d) >= 10:
            parts.append(np.percentile(pts2d, [2, 98], axis=0))
        elif len(pts2d):
            parts.append(pts2d)
        if not parts:
            lo, hi = np.array([-1.0, -1.0]), np.array([1.0, 1.0])
        else:
            allp = np.vstack(parts)
            lo, hi = allp.min(axis=0), allp.max(axis=0)
        center = (lo + hi) / 2
        half = max(float(np.max(hi - lo)) / 2 * 1.2, 0.05)
        if self._center is None:
            self._center, self._half = center, half
        else:
            self._center = self._center + 0.15 * (center - self._center)
            # grow quickly so new points stay visible, shrink slowly so the view doesn't jump
            self._half += (0.5 if half > self._half else 0.03) * (half - self._half)

    def render(self, points, paths, Twc, ok, size, scale=None):
        """points: N x 3 map points or None. paths: list of lists of camera positions (3,).
        Twc: current 4x4 camera pose. scale: metres per SLAM unit, or None.
        Returns a size x size BGR image."""
        S = int(size)
        img = np.full((S, S, 3), BG, np.uint8)
        P2 = self._project(points) if points is not None and len(points) else np.zeros((0, 2))
        segs = [self._project(np.asarray(s)) for s in paths if len(s)]
        cam = self._project(Twc[:3, 3])[0] if Twc is not None else None
        must = [s for s in segs] + ([cam[None]] if cam is not None else [])
        self._fit(P2, np.vstack(must) if must else np.zeros((0, 2)))

        c, half = self._center, self._half
        k = (S / 2) / half                                   # pixels per SLAM unit

        def px(p):
            return np.round((np.asarray(p) - c) * k + S / 2).astype(np.int32)

        # grid and scale bar: round numbers in the units shown (metres once the scale is known)
        unit = scale or 1.0                                  # displayed units per SLAM unit
        step = nice_step(2 * half * unit / 5) / unit
        for axis in (0, 1):
            g = math.ceil((c[axis] - half) / step) * step
            while g <= c[axis] + half:
                q = int(round((g - c[axis]) * k + S / 2))
                if axis == 0:
                    cv2.line(img, (q, 0), (q, S - 1), GRID, 1)
                else:
                    cv2.line(img, (0, q), (S - 1, q), GRID, 1)
                g += step

        # map points as 2x2 dots
        if len(P2):
            uv = px(P2)
            m = (uv[:, 0] >= 0) & (uv[:, 0] < S - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < S - 1)
            u, v = uv[m, 0], uv[m, 1]
            for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
                img[v + dv, u + du] = POINT

        for s in segs:
            if len(s) >= 2:
                cv2.polylines(img, [px(s).reshape(-1, 1, 2)], False, PATH, 1, cv2.LINE_AA)

        # current camera: dot plus an arrow along its viewing direction
        if cam is not None:
            col = CAM_OK if ok else CAM_BAD
            p0 = tuple(int(x) for x in px(cam))
            fwd = self._project(Twc[:3, 2])[0]          # camera z axis, as a direction
            n = float(np.hypot(*fwd))
            if n > 1e-6:
                tip = (int(p0[0] + 22 * fwd[0] / n), int(p0[1] + 22 * fwd[1] / n))
                cv2.arrowedLine(img, p0, tip, col, 2, cv2.LINE_AA, tipLength=0.35)
            cv2.circle(img, p0, 5, col, -1, cv2.LINE_AA)

        # scale bar, bottom left
        bar = nice_step(2 * half * unit / 4)                 # in displayed units
        L = int(bar / unit * k)
        y = S - 14
        cv2.line(img, (12, y), (12 + L, y), (255, 255, 255), 2)
        label = f"{bar:.3g} m" if scale else f"{bar:.3g} SLAM units"
        cv2.putText(img, label, (12, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # header
        cv2.rectangle(img, (0, 0), (S, 26), (0, 0, 0), -1)
        n_pts = 0 if points is None else len(points)
        cv2.putText(img, f"map: {self.view} view   {n_pts} points   [v] switch view", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        if n_pts == 0:
            cv2.putText(img, "points appear once SLAM is OK", (S // 2 - 120, S // 2 + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
        cv2.line(img, (0, 0), (0, S - 1), (90, 90, 90), 1)  # divider from the camera image
        return img
