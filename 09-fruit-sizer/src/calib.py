"""One-time camera calibration from chessboard photos (Zhang's method - Lecture 6, Lab 8)."""
import json
import numpy as np
import cv2

CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE


def grid(pattern, square):
    """3-D corner positions (mm) of a flat chessboard: (0,0,0), (square,0,0), ..."""
    nx, ny = pattern
    g = np.zeros((nx * ny, 3), np.float32)
    g[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2) * square
    return g


def find_corners(img, pattern):
    """Inner chessboard corners refined to sub-pixel accuracy, (N, 2), or None."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCorners(g, pattern, FLAGS)
    if not ok:
        return None
    corners = cv2.cornerSubPix(g, corners, (9, 9), (-1, -1), CRIT)
    return corners.reshape(-1, 2)


def calibrate(images, pattern=(9, 6), square=25.0, flags=cv2.CALIB_FIX_K3):
    """images: list of (name, BGR image). Returns K, distortion, RMS and the error of each view."""
    objp = grid(pattern, square)
    obj, pts, names = [], [], []
    for name, img in images:
        c = find_corners(img, pattern)
        if c is not None:
            obj.append(objp)
            pts.append(c.reshape(-1, 1, 2).astype(np.float32))
            names.append(name)
    if len(pts) < 3:
        raise RuntimeError(f"only {len(pts)} chessboards found - need at least 3")
    h, w = images[0][1].shape[:2]
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, pts, (w, h), None, None, flags=flags)
    per_view = []
    for o, p, r, t in zip(obj, pts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        err = proj.reshape(-1, 2) - p.reshape(-1, 2)
        per_view.append(float(np.sqrt(np.mean(np.sum(err ** 2, 1)))))
    return dict(K=K, dist=dist.ravel(), rms=float(rms), image_size=(w, h),
                used=names, per_view=per_view, corners=pts)


def save(cal, path):
    d = dict(K=np.asarray(cal["K"]).tolist(), dist=np.asarray(cal["dist"]).ravel().tolist(),
             rms=float(cal["rms"]), image_size=list(cal["image_size"]), used=list(cal.get("used", [])))
    with open(path, "w") as f:
        json.dump(d, f, indent=2)


def load(path):
    with open(path) as f:
        d = json.load(f)
    return np.array(d["K"]), np.array(d["dist"]), d
