"""Test photo series for panorama stitching: a procedural 360-degree cylindrical scene seen by a
camera that only ROTATES. Then every pair of views is related by H = K Cj^T Ci K^-1 (Lecture 6),
so the true homographies are known."""
import cv2
import numpy as np

PANO_W, PANO_H = 4800, 960         # cylindrical scene texture (13.3 px per degree)
V_SCALE = 760.0                    # texture px per unit of tan(elevation)
IMG_W, IMG_H, F = 800, 540, 760.0  # camera: 55.5 degree horizontal field of view
K = np.float64([[F, 0, IMG_W / 2], [0, F, IMG_H / 2], [0, 0, 1]])

# name: (seed, repetitive windows, number of views, yaw step in degrees)
SERIES = {
    "campus": (11, False, 3, 33.0),    # ~41 % overlap
    "facade": (12, True, 3, 33.0),     # repeated windows: the hard case for matching
    "sweep":  (13, False, 5, 20.0),    # 5 images for N-image stitching + order detection
}

_u, _v = np.meshgrid(np.arange(IMG_W, dtype=np.float64), np.arange(IMG_H, dtype=np.float64))
_RAYS = np.linalg.inv(K) @ np.stack([_u.ravel(), _v.ravel(), np.ones(_u.size)])
_R2 = ((_u - IMG_W / 2) ** 2 + (_v - IMG_H / 2) ** 2) / ((IMG_W / 2) ** 2 + (IMG_H / 2) ** 2)


def make_scene(seed, repetitive=False):
    """Cylindrical texture: sky + clouds, buildings with windows and signs, trees, ground."""
    rng = np.random.default_rng(seed)
    W, H = PANO_W, PANO_H
    hz = H // 2                                                       # horizon row
    img = np.zeros((H, W, 3), np.float32)
    t = np.linspace(0, 1, hz, dtype=np.float32)[:, None, None]
    img[:hz] = (1 - t) * np.float32([200, 150, 95]) + t * np.float32([245, 225, 205])
    c = cv2.GaussianBlur(rng.random((hz // 8, W // 8)).astype(np.float32), (0, 0), 3)
    c = cv2.resize((c - c.mean()) / c.std(), (W, hz))
    img[:hz] += 45 * np.clip(c - 0.7, 0, 1)[..., None]               # clouds
    g = cv2.resize(rng.normal(0, 14, (H // 6, W // 6, 1)).astype(np.float32), (W, H - hz))
    img[hz:] = np.float32([95, 115, 125]) + g[..., None] + rng.normal(0, 6, (H - hz, W, 1))
    img = np.clip(img, 0, 255).astype(np.uint8)

    words = ["MSA", "LIBRARY", "ENG", "CSE", "LAB 4", "CAFE", "GATE 2", "HALL B", "EXIT", "N310"]
    x = 0
    while x < W:
        bw, bh = int(rng.uniform(160, 420)), int(rng.uniform(100, 260))
        top = hz - bh
        col = tuple(int(v) for v in rng.uniform(110, 215, 3))
        cv2.rectangle(img, (x, top), (x + bw, hz), col, -1)
        if repetitive:
            sx, sy, ww, wh = 36, 44, 18, 24
        else:
            sx, sy = int(rng.uniform(28, 48)), int(rng.uniform(34, 56))
            ww, wh = int(sx * rng.uniform(0.4, 0.7)), int(sy * rng.uniform(0.4, 0.7))
        for yy in range(top + 18, hz - 30, sy):
            for xx in range(x + 14, x + bw - ww - 8, sx):
                lit = (not repetitive) and rng.random() < 0.15
                cv2.rectangle(img, (xx, yy), (xx + ww, yy + wh), (180, 220, 240) if lit else (90, 70, 50), -1)
        if not repetitive and rng.random() < 0.6 and bw > 200:
            word = words[int(rng.integers(len(words)))]
            cv2.rectangle(img, (x + 20, top + 6), (x + 190, top + 40), (40, 40, 40), -1)
            cv2.putText(img, word, (x + 28, top + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        x += bw + int(rng.uniform(0, 60))
    if not repetitive:
        for _ in range(140):                                          # trees
            cx, cy = int(rng.uniform(0, W)), hz + int(rng.uniform(-10, 40))
            for _ in range(5):
                r = int(rng.uniform(10, 26))
                g_ = int(rng.uniform(70, 130))
                cv2.circle(img, (cx + int(rng.uniform(-20, 20)), cy - int(rng.uniform(10, 50))), r, (30, g_, 40), -1)
    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    return img


def rotation(yaw, pitch=0.0, roll=0.0):
    """Camera -> world rotation (degrees). Camera looks along +z, y points down."""
    a, b, c = np.radians([yaw, pitch, roll])
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def render_view(scene, C, gain, rng):
    """Look up every pixel's viewing ray on the cylinder; add exposure, vignetting, noise."""
    d = C @ _RAYS
    az = np.degrees(np.arctan2(d[0], d[2]))
    el = d[1] / np.hypot(d[0], d[2])
    mx = ((az + 180.0) * (PANO_W / 360.0)).reshape(IMG_H, IMG_W).astype(np.float32)
    my = (PANO_H / 2 + el * V_SCALE).reshape(IMG_H, IMG_W).astype(np.float32)
    img = cv2.remap(scene, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    img *= (gain * (1 - 0.25 * _R2))[..., None].astype(np.float32)
    img += rng.normal(0, 2, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_series(name):
    """Returns (views in true left-to-right order, truth dict with K and each camera rotation)."""
    seed, repetitive, n, step = SERIES[name]
    rng = np.random.default_rng(seed + 100)
    scene = make_scene(seed, repetitive)
    yaws = (np.arange(n) - (n - 1) / 2) * step
    views, Cs = [], []
    for y in yaws:
        C = rotation(y + rng.uniform(-2, 2), rng.uniform(-1.5, 1.5), rng.uniform(-1, 1))
        Cs.append(C)
        views.append(render_view(scene, C, 1 + rng.uniform(-0.15, 0.15), rng))
    return views, {"K": K.tolist(), "C": [c.tolist() for c in Cs], "yaws": yaws.tolist()}


def true_H(truth, i, j):
    """True homography taking pixels of view i to view j (pure rotation)."""
    Km = np.array(truth["K"])
    Ci, Cj = np.array(truth["C"][i]), np.array(truth["C"][j])
    return Km @ Cj.T @ Ci @ np.linalg.inv(Km)
