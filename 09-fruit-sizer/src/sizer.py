"""Measure produce in millimetres from one photo.

reference card -> table pose (solvePnP) -> segment produce (Otsu on saturation)
-> back-project the outline onto the plane through the fruit's middle -> length x width.
"""
import numpy as np
import cv2
from .calib import find_corners, grid

CARD, CARD_SQ = (5, 4), 20.0          # printed reference card: inner corners, square size (mm)
MIN_AREA = 1500                       # px - smaller blobs are noise
STAGES = ["card homography", "table plane", "+ mid-height plane", "+ tilt correction (full)"]
GRADES = ("red", "turning", "green")


def card_pose(img, K, dist, pattern=CARD, square=CARD_SQ):
    """Pose of the table plane from the reference card, or None if the card is not found."""
    corners = find_corners(img, pattern)
    if corners is None:
        return None
    objp = grid(pattern, square)
    ok, rvec, tvec = cv2.solvePnP(objp, corners, K, dist)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.ravel()
    C = -R.T @ t                                     # camera centre in card coordinates (mm)
    return dict(corners=corners, objp=objp, R=R, t=t, C=C, up=float(np.sign(C[2])))


def segment(img, min_area=MIN_AREA):
    """Produce = more saturated than the table. Candidates from a low cut (Otsu, capped at table + 40),
    then each outline is redrawn half-way between the table's and that fruit's own saturation."""
    s = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1], (5, 5), 0)
    otsu, _ = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    table = float(np.median(s))                      # the table covers most of the photo
    thr = min(otsu, table + 40)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = ((s > thr) * 255).astype(np.uint8)
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k5), cv2.MORPH_CLOSE, k9)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    h, w = mask.shape
    keep, out = [], np.zeros_like(mask)
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if cv2.contourArea(c) < min_area or x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            continue
        blob = np.zeros_like(mask)
        cv2.drawContours(blob, [c], -1, 255, -1)
        inner = cv2.erode(blob, np.ones((9, 9), np.uint8)) > 0
        level = float(np.median(s[inner])) if inner.any() else float(np.median(s[blob > 0]))
        cut = (table + level) / 2                    # edge of a blurred step = half-way
        region = cv2.dilate(blob, np.ones((21, 21), np.uint8)) > 0
        sub = (((s > cut) & region) * 255).astype(np.uint8)
        sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, k9)
        cs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cs:
            best = max(cs, key=cv2.contourArea)
            keep.append(best)
            cv2.drawContours(out, [best], -1, 255, -1)
    return keep, out, thr


def backproject(pts, K, dist, pose, height=0.0):
    """Pixels -> (X, Y) in mm on the plane `height` mm above the table."""
    n = cv2.undistortPoints(np.asarray(pts, np.float64).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    rays = np.c_[n, np.ones(len(n))] @ pose["R"]     # camera rays in card coordinates
    C, z0 = pose["C"], pose["up"] * height
    s = (z0 - C[2]) / rays[:, 2]
    return C[:2] + s[:, None] * rays[:, :2]


def size_of(xy):
    """Length and width (mm) of the smallest rectangle around the outline."""
    _, (a, b), _ = cv2.minAreaRect(np.asarray(xy, np.float32))
    return max(a, b), min(a, b)


def tilt_correct(xy, pose, height):
    """Seen at angle theta, a fruit of half-height h has half-extent sqrt(r^2 + h^2 tan^2 theta)
    along the viewing direction (r = its true half-size there). Shrink that extent back to r."""
    (cx, cy), _, _ = cv2.minAreaRect(np.asarray(xy, np.float32))
    c, C = np.array([cx, cy]), pose["C"]
    hv = c - C[:2]
    dh = np.linalg.norm(hv)
    if dh < 1e-6:
        return xy
    u = hv / dh
    tan_t = dh / abs(C[2] - pose["up"] * height)
    along = (xy - c) @ u
    mid = (along.max() + along.min()) / 2
    m = (along.max() - along.min()) / 2
    k = np.sqrt(max(1 - (height * tan_t / m) ** 2, 0.25))
    return xy - np.outer((along - mid) * (1 - k), u)


def measure(contour, K, dist, pose, stage=STAGES[-1], iters=3):
    """Length, width (mm) of one fruit outline with the method of the given stage."""
    pts = contour.reshape(-1, 2).astype(np.float64)
    if stage == STAGES[0]:                           # no calibration: card homography only
        Hm, _ = cv2.findHomography(pose["corners"], pose["objp"][:, :2])
        xy = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), Hm).reshape(-1, 2)
        return size_of(xy)
    L, Wd = size_of(backproject(pts, K, dist, pose, 0.0))
    if stage == STAGES[1]:
        return L, Wd
    for _ in range(iters):                           # outline lies at mid-height ~ width / 2
        h = Wd / 2
        xy = backproject(pts, K, dist, pose, h)
        if stage == STAGES[3]:
            xy = tilt_correct(xy, pose, h)
        L, Wd = size_of(xy)
    return L, Wd


def colour_grade(img, contour):
    """Ripeness stage from the median hue inside the fruit (shifted so red is not split at 0/180)."""
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sel = (mask > 0) & (hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 60)
    if sel.sum() < 50:
        return None, None
    hue = float(np.median((hsv[:, :, 0][sel].astype(int) + 20) % 180))
    grade = GRADES[0] if hue < 28 else GRADES[1] if hue < 45 else GRADES[2]
    return grade, hue


def analyse(img, K, dist, stage=STAGES[-1]):
    """Full pipeline on one photo -> (pose, list of measured items)."""
    pose = card_pose(img, K, dist)
    if pose is None:
        return None, []
    cnts, _, _ = segment(img)
    items = []
    for c in cnts:
        M = cv2.moments(c)
        L, Wd = measure(c, K, dist, pose, stage)
        grade, hue = colour_grade(img, c)
        items.append(dict(contour=c, centre=(M["m10"] / M["m00"], M["m01"] / M["m00"]),
                          length_mm=float(L), width_mm=float(Wd), grade=grade, hue=hue))
    return pose, items


def _text(img, s, org, scale=0.7):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def annotate(img, pose, items, grades=False):
    vis = img.copy()
    if pose is not None:
        cv2.drawChessboardCorners(vis, CARD, pose["corners"].reshape(-1, 1, 2).astype(np.float32), True)
    for it in items:
        cv2.drawContours(vis, [it["contour"]], -1, (255, 255, 0), 2)
        x, y = int(it["centre"][0]), int(it["centre"][1])
        _text(vis, f'{it["length_mm"]:.0f}x{it["width_mm"]:.0f} mm', (x - 65, y))
        if grades and it["grade"]:
            _text(vis, it["grade"], (x - 40, y + 26), 0.6)
    return vis
