"""Test data: 20 filled answer sheets 'photographed' at an angle, with ground truth.

Each simulated student has a skill level. Per question they fill one bubble (pen or
pencil), or leave it BLANK, fill two (MULTI) or make a half mark (AMBIG). The sheet
is then warped onto a table with perspective, rotation, lighting, blur and noise.
"""
import cv2
import numpy as np

from src import template as T

INK = {"pen": (110, 40, 20), "pencil": (100, 100, 100)}       # BGR: dark-blue pen, graphite
LIGHTS = ["none", "uneven", "shadow", "lamp", "dim"]


def _fill(page, c, ink, rng):
    x, y = c
    cv2.circle(page, (x + int(rng.integers(-2, 3)), y + int(rng.integers(-2, 3))),
               int(T.R * rng.uniform(0.85, 1.0)), ink, -1)


def _half_mark(page, c, ink, rng):
    x, y = c
    a, L = rng.uniform(0, np.pi), 0.7 * T.R
    p1 = (int(x - L * np.cos(a)), int(y - L * np.sin(a)))
    p2 = (int(x + L * np.cos(a)), int(y + L * np.sin(a)))
    cv2.line(page, p1, p2, ink, 7)


def _photograph(page, light, rng, W=1200, H=1600, fill=0.75):
    bg = np.full((H, W, 3), (45, 52, 62), np.float32)
    bg += cv2.resize(rng.normal(0, 10, (H // 16, W // 16, 3)), (W, H)).astype(np.float32)
    h, w = page.shape[:2]
    s = fill * min(W / w, H / h)
    q = np.float32([[-w, -h], [w, -h], [w, h], [-w, h]]) * (s / 2)
    t = rng.uniform(0, 0.10)                               # far (top) edge shorter
    q[0, 0] += t * w * s
    q[1, 0] -= t * w * s
    a = np.deg2rad(rng.uniform(-8, 8))
    Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    q = q @ Rm.T + np.float32([W / 2 + rng.uniform(-30, 30), H / 2 + rng.uniform(-30, 30)])
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]),
                                    q.astype(np.float32))
    warped = cv2.warpPerspective(page, M, (W, H)).astype(np.float32)
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), M, (W, H))[..., None]
    img = warped * mask + bg * (1 - mask)
    if light == "uneven":
        img *= np.linspace(0.6, 1.1, W, dtype=np.float32)[None, :, None]
    elif light == "shadow":
        m = np.ones((H, W), np.float32)
        m[:, :int(W * rng.uniform(0.3, 0.6))] = 0.55
        img *= cv2.GaussianBlur(m, (0, 0), 25)[..., None]
    elif light == "lamp":
        img *= np.float32([0.7, 0.95, 1.15])
    elif light == "dim":
        img *= 0.45
    img = cv2.GaussianBlur(img, (0, 0), 1.0) + rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_sheets(n=20, seed=1):
    """Returns (answer_key, [(name, photo, truth_list, light, ink_name)])."""
    rng = np.random.default_rng(seed)
    key = "".join(rng.choice(list(T.OPTIONS), T.N_Q))
    blank = T.make_template()
    C = T.bubble_centers()
    sheets = []
    for i in range(n):
        page = blank.copy()
        ink_name = "pencil" if i % 3 == 2 else "pen"
        ink = INK[ink_name]
        skill = rng.uniform(0.4, 0.95)
        truth = []
        for q in range(T.N_Q):
            u = rng.random()
            right = T.OPTIONS.index(key[q])
            if u < 0.03:
                truth.append("BLANK")
            elif u < 0.06:
                for o in rng.choice(len(T.OPTIONS), 2, replace=False):
                    _fill(page, C[(q, int(o))], ink, rng)
                truth.append("MULTI")
            elif u < 0.10:
                _half_mark(page, C[(q, int(rng.integers(5)))], ink, rng)
                truth.append("AMBIG")
            else:
                o = right if rng.random() < skill else int(rng.choice([k for k in range(5) if k != right]))
                _fill(page, C[(q, o)], ink, rng)
                truth.append(T.OPTIONS[o])
        light = LIGHTS[i % len(LIGHTS)]
        sheets.append((f"sheet_{i + 1:02d}", _photograph(page, light, rng), truth, light, ink_name))
    return key, sheets
