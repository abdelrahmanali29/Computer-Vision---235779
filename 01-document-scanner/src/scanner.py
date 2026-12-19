"""Automatic Document & ID Scanner — pipeline (CSE381 Project 1).

Stages:
  resize -> gray + Gaussian blur -> Canny (+ small dilation)
  -> 4-corner contour  [fallback: Hough-line intersections]
  -> order corners -> homography -> warpPerspective -> adaptive threshold
"""
import cv2
import numpy as np

WORK_WIDTH = 800                                  # detection runs on an 800-px copy
RATIOS = {"a4": 297 / 210, "id": 85.6 / 53.98}    # long side / short side


def resize_for_detection(img, width=WORK_WIDTH):
    """Downscale (never upscale) so thresholds behave the same for every photo."""
    h, w = img.shape[:2]
    scale = min(1.0, width / w)
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return small, scale


def edge_map(img, low=50, high=150, blur_ksize=5):
    """Gray -> Gaussian blur (derivatives hate noise) -> Canny -> close small gaps."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    edges = cv2.Canny(blur, low, high)
    # 3x3 dilation joins tiny breaks so the page border becomes one closed contour
    return cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)


def order_corners(pts):
    """Return corners as TL, TR, BR, BL (needed so the homography is not mirrored)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)            # x + y : smallest = TL, largest = BR
    d = pts[:, 1] - pts[:, 0]      # y - x : smallest = TR, largest = BL
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)],
                       pts[np.argmax(s)], pts[np.argmax(d)]])


def find_quad_contour(edges, min_area_ratio=0.10):
    """Method 1: the largest convex contour that simplifies to exactly 4 points."""
    h, w = edges.shape
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(c) < min_area_ratio * h * w:
            break
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)
    return None


def _normalize_to(ref_theta, rho, theta):
    """Write the same line with an angle within ±90° of ref_theta (so rhos compare)."""
    if theta - ref_theta > np.pi / 2:
        return -rho, theta - np.pi
    if ref_theta - theta > np.pi / 2:
        return -rho, theta + np.pi
    return rho, theta


def _intersect(l1, l2):
    (r1, t1), (r2, t2) = l1, l2
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    if abs(np.linalg.det(A)) < 1e-6:              # parallel lines never meet
        return None
    return np.linalg.solve(A, np.array([r1, r2]))


def find_quad_hough(edges, min_area_ratio=0.10, vote_ratio=0.25, min_gap_ratio=0.15):
    """Method 2 (stretch goal): corners = intersections of the page's edge lines.

    HoughLines returns (rho, theta) sorted by votes. We keep the 2 strongest lines
    in the first direction and the 2 strongest in the other direction (they must be
    far apart, so the two sides of one thick edge are not counted twice), then
    intersect each line of group A with each line of group B -> 4 corners.
    """
    h, w = edges.shape
    lines = cv2.HoughLines(edges, 1, np.pi / 180, int(vote_ratio * min(h, w)))
    if lines is None:
        return None, []
    lines = [tuple(l[0]) for l in lines]
    ref = lines[0][1]
    min_gap = min_gap_ratio * min(h, w)
    group_a, group_b = [], []
    for rho, theta in lines:
        _, t = _normalize_to(ref, rho, theta)
        group = group_a if abs(t - ref) < np.pi / 4 else group_b
        if len(group) == 2:
            continue
        if group:                                   # 2nd line must be a different edge
            r0, t0 = group[0]
            r, _ = _normalize_to(t0, rho, theta)
            if abs(r - r0) < min_gap:
                continue
        group.append((rho, theta))
        if len(group_a) == 2 and len(group_b) == 2:
            break
    chosen = group_a + group_b
    if len(group_a) < 2 or len(group_b) < 2:
        return None, chosen

    pts = [_intersect(la, lb) for la in group_a for lb in group_b]
    if any(p is None for p in pts):
        return None, chosen
    pts = np.array(pts, dtype=np.float32)
    m = 0.05                                        # allow corners slightly outside
    if (pts[:, 0] < -m * w).any() or (pts[:, 0] > (1 + m) * w).any() or \
       (pts[:, 1] < -m * h).any() or (pts[:, 1] > (1 + m) * h).any():
        return None, chosen
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    quad = order_corners(pts)
    if cv2.contourArea(quad) < min_area_ratio * h * w:
        return None, chosen
    return quad, chosen


def warp_to_flat(img, corners, ratio=None):
    """Homography from the 4 corners (the minimum, Lecture 6) -> flat rectangle."""
    tl, tr, br, bl = corners
    w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    if ratio:   # force the known A4 / ID-card shape, keep the measured orientation
        long_side = max(w, h)
        w, h = (long_side, long_side / ratio) if w >= h else (long_side / ratio, long_side)
    w, h = int(round(w)), int(round(h))
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    H = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    return cv2.warpPerspective(img, H, (w, h)), H


def scan_look(warped, block=21, C=10):
    """Adaptive (local) threshold: handles uneven light across the page."""
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, C)


def scan(img, method="auto", ratio=None, canny=(50, 150), corners=None):
    """Full pipeline. method: 'auto' (contour then Hough), 'contour' or 'hough'.
    corners: optional 4 manual points in full-resolution pixels (last-resort fallback).
    Returns a dict; result['ok'] is False if no page was found.
    """
    small, scale = resize_for_detection(img)
    edges = edge_map(small, *canny)
    result = {"ok": False, "method": None, "small": small, "edges": edges, "lines": []}

    quad = None
    if corners is not None:
        quad, result["method"] = np.float32(corners) * scale, "manual"
    if quad is None and method in ("auto", "contour"):
        quad = find_quad_contour(edges)
        if quad is not None:
            result["method"] = "contour"
    if quad is None and method in ("auto", "hough"):
        quad, result["lines"] = find_quad_hough(edges)
        if quad is not None:
            result["method"] = "hough"
    if quad is None:
        return result

    quad_small = order_corners(quad)
    full = quad_small / scale
    warped, H = warp_to_flat(img, full, ratio)
    result.update(ok=True, corners_small=quad_small, corners=full, H=H,
                  warped=warped, binary=scan_look(warped))
    return result
