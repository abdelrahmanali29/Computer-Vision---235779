"""Ring-road lane detector (CSE381 Project 4).

gray + Gaussian blur -> Canny -> trapezoid ROI -> HoughLinesP -> slope-based
left/right split -> length-weighted line fit -> temporal smoothing
-> lateral offset (m) -> lane-departure warning
"""
import cv2
import numpy as np

LANE_W = 3.6      # m: known lane width turns pixels into metres
WARN_M = 0.5      # warn when the car centre is more than 0.5 m from the lane centre
Y_TOP = 0.62      # ROI top / drawn lines start at this fraction of the height


def roi_mask(shape):
    """Trapezoid where the ego lane can appear (domain knowledge, Lecture 4)."""
    h, w = shape[:2]
    poly = np.int32([[0, h - 1], [w - 1, h - 1],
                     [int(0.65 * w), int(Y_TOP * h)], [int(0.35 * w), int(Y_TOP * h)]])
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    return mask, poly


def edge_map(frame, low=50, high=150):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), low, high)


def hough_segments(edges_roi):
    """Segments as an (N, 4) array of x1, y1, x2, y2. reshape works for both the
    OpenCV 4 output shape (N, 1, 4) and the OpenCV 5 shape (N, 4)."""
    segs = cv2.HoughLinesP(edges_roi, 1, np.pi / 180, threshold=20, minLineLength=20, maxLineGap=40)
    return np.zeros((0, 4), int) if segs is None else segs.reshape(-1, 4)


def split_and_fit(segs, w):
    """Left line = negative slope in the left half, right = positive slope in the right half.
    Near-horizontal (shadows) and near-vertical (vehicle edges) segments are dropped.
    Fit x = a*y + b per side, weighted by segment length."""
    fits = {}
    for side in ("left", "right"):
        ys, xs, ws = [], [], []
        for x1, y1, x2, y2 in segs:
            if x2 == x1:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if not 0.4 < abs(slope) < 5:
                continue
            mx = (x1 + x2) / 2
            if side == "left" and (slope > 0 or mx > 0.55 * w):
                continue
            if side == "right" and (slope < 0 or mx < 0.45 * w):
                continue
            length = float(np.hypot(x2 - x1, y2 - y1))
            ys += [y1, y2]; xs += [x1, x2]; ws += [length, length]
        if len(set(ys)) > 1:
            fits[side] = np.polyfit(ys, xs, 1, w=np.sqrt(ws))
    return fits


class LaneDetector:
    """Keeps state between frames: exponential smoothing + hold the last line briefly."""

    def __init__(self, alpha=0.6, hold=10, smooth=True):
        self.alpha, self.hold, self.smooth = alpha, hold, smooth
        self.lines, self.missing = {}, {"left": 0, "right": 0}

    def update(self, frame):
        h, w = frame.shape[:2]
        mask, poly = roi_mask(frame.shape)
        edges = edge_map(frame)
        segs = hough_segments(cv2.bitwise_and(edges, mask))
        fits = split_and_fit(segs, w)
        for side in ("left", "right"):
            if side in fits:
                old = self.lines.get(side)
                use_new = old is None or not self.smooth
                self.lines[side] = fits[side] if use_new else self.alpha * fits[side] + (1 - self.alpha) * old
                self.missing[side] = 0
            else:
                self.missing[side] += 1
                if not self.smooth or self.missing[side] > self.hold:
                    self.lines.pop(side, None)
        return {"lines": dict(self.lines), "segments": segs, "edges": edges, "roi": poly,
                "offset_m": self.offset(h, w)}

    def offset(self, h, w):
        """Car centre (image centre) vs lane centre at the bottom row, in metres (+ = right)."""
        if "left" not in self.lines or "right" not in self.lines:
            return None
        xl, xr = np.polyval(self.lines["left"], h - 1), np.polyval(self.lines["right"], h - 1)
        if xr - xl < 10:
            return None
        return float((w / 2 - (xl + xr) / 2) / (xr - xl) * LANE_W)


def draw(frame, res):
    out = frame.copy()
    h, w = frame.shape[:2]
    yb, yt = h - 1, int(Y_TOP * h)
    L, R = res["lines"].get("left"), res["lines"].get("right")
    if L is not None and R is not None:
        overlay = out.copy()
        pts = np.int32([[np.polyval(L, yb), yb], [np.polyval(L, yt), yt],
                        [np.polyval(R, yt), yt], [np.polyval(R, yb), yb]])
        cv2.fillPoly(overlay, [pts], (0, 180, 0))
        out = cv2.addWeighted(overlay, 0.3, out, 0.7, 0)
    for side, col in (("left", (255, 0, 0)), ("right", (0, 0, 255))):
        p = res["lines"].get(side)
        if p is not None:
            cv2.line(out, (int(np.polyval(p, yb)), yb), (int(np.polyval(p, yt)), yt), col, 6)
    off = res["offset_m"]
    if off is None:
        txt, col = "lane lost", (0, 165, 255)
    elif abs(off) > WARN_M:
        txt, col = f"LANE DEPARTURE {'RIGHT' if off > 0 else 'LEFT'} {abs(off):.2f} m", (0, 0, 255)
    else:
        txt, col = f"centred  offset {off:+.2f} m", (0, 200, 0)
    cv2.putText(out, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 3)
    return out
