"""Test exposure brackets of high-contrast 'desert' scenes with KNOWN radiance.
Sun ~5000, sunlit wall ~25, deep shade ~0.1 -> about 10^5 : 1 (Lecture 6).
The camera response is NOT a pure gamma, so it must be calibrated (Debevec & Malik)."""
import cv2
import numpy as np

W, H = 960, 640
TIMES = np.float32([1 / 16, 1 / 4, 1, 4, 16])          # -4, -2, 0, +2, +4 EV
K_EXP = 0.0072                                           # sensor scale: sunlit wall (25) -> 0.18 at t = 1
SCENES = {"street": 21, "courtyard": 22, "motion": 23}


def crf(x):
    """Camera response: gamma 2.2 mixed with an S-curve (like a phone's tone curve)."""
    y = np.clip(x, 0, 1) ** (1 / 2.2)
    return 0.7 * y + 0.3 * (0.5 - 0.5 * np.cos(np.pi * y))


def _noise(rng, scale):
    n = cv2.resize(rng.normal(0, 1, (H // scale + 1, W // scale + 1)).astype(np.float32), (W, H))
    return n / (n.std() + 1e-6)


def make_scene(seed, dark_shade=False):
    """Radiance map (float32, BGR) + region masks (sky, shade, sun)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    hz = 300
    E = np.float32([90, 70, 50]) * (1 - 0.35 * np.clip(yy / hz, 0, 1))[..., None]          # sky
    E = E + 45 * np.clip(_noise(rng, 40) - 0.6, 0, None)[..., None]                            # clouds
    sx, sy = 780, 90
    r2 = (xx - sx) ** 2 + (yy - sy) ** 2
    E = E + (300 * np.exp(-r2 / (2 * 70.0 ** 2)))[..., None] * np.float32([0.8, 0.95, 1.0])  # glow
    E[r2 < 22 ** 2] = np.float32([3500, 4600, 5000])                                         # sun

    sand = np.float32([16, 24, 31]) * (1 + 0.15 * _noise(rng, 6))[..., None]
    ground = yy >= 540
    E[ground] = sand[ground]

    wall = np.float32([18, 25, 32]) * (1 + 0.12 * _noise(rng, 4))[..., None]
    bricks = ((yy % 24) < 2) | (((xx + 12 * ((yy // 24) % 2)) % 48) < 2)
    wall[bricks] *= 0.6
    bmask = (xx < 420) & (yy >= 140) & (yy < 540)
    E[bmask] = wall[bmask]
    for wy in range(170, 330, 60):                                                            # windows
        for wx in range(40, 400, 70):
            lit = (wx // 70 + wy // 60) % 5 == 0
            E[wy:wy + 36, wx:wx + 28] = np.float32([2.0, 3.0, 4.0]) if lit else np.float32([1.0, 1.2, 1.5])

    shade = 0.05 if dark_shade else 0.12                                                      # arcade
    smask = (xx >= 40) & (xx < 380) & (yy >= 360) & (yy < 540)
    E[smask] = wall[smask] * (shade / 25.0)
    cv2.circle(E, (210, 500), 28, tuple(float(v) * shade / 8 for v in (18, 25, 32)), -1)       # pot in shade

    trunk = (xx > 640) & (xx < 662) & (yy > 230) & (yy < 540)                                 # palm tree
    E[trunk] = np.float32([3, 4, 5])
    for k in range(7):
        a = np.pi * (0.1 + 0.8 * k / 6)
        cv2.ellipse(E, (651, 235), (110, 18), float(-np.degrees(a)), 0, 360, (2.0, 6.0, 3.0), -1)
    palm_shadow = ((xx - 700) / 120) ** 2 + ((yy - 590) / 25) ** 2 < 1
    E[palm_shadow] *= 0.35

    sky = (yy < hz) & ~bmask & (r2 > 60 ** 2) & (E.mean(-1) > 20)
    masks = {"sky": sky, "shade": smask, "sun": r2 < 40 ** 2}
    return E.astype(np.float32), masks


def capture(E, t, rng):
    """Exposure t -> sensor value -> shot + read noise -> camera curve -> 8-bit code."""
    x = E * t * K_EXP
    x = x + rng.normal(0, 1, x.shape).astype(np.float32) * np.sqrt(np.clip(x, 0, None) * 2e-4 + 1e-7)
    return np.clip(np.round(crf(x) * 255), 0, 255).astype(np.uint8)


def make_bracket(kind):
    """Returns (5 images darkest->brightest, times, true radiance at the middle exposure, masks)."""
    seed = SCENES[kind]
    base, masks = make_scene(seed, dark_shade=(kind == "courtyard"))
    if kind == "courtyard":                                                    # mirrored layout
        base = base[:, ::-1].copy()
        masks = {k: v[:, ::-1].copy() for k, v in masks.items()}
    rng = np.random.default_rng(seed + 1)
    imgs, Es = [], []
    motion = np.zeros((H, W), bool)
    for k, t in enumerate(TIMES):
        E = base.copy()
        if kind == "motion":                                                   # a person walking
            x0 = 520 + 55 * k
            E[420:540, x0:x0 + 40] = np.float32([9, 11, 15])
            E[395:420, x0 + 8:x0 + 32] = np.float32([8, 10, 13])
            motion[395:540, x0:x0 + 40] = True
        Es.append(E)
        imgs.append(capture(E, t, rng))
    masks = dict(masks, motion=motion)
    return imgs, TIMES.copy(), Es[len(TIMES) // 2], masks
