"""Dashcam-style test clips of a 3-lane road, rendered with a pinhole camera
(x = f*X/Z, y = f*h/Z, Lecture 1), with the true lane position for every frame."""
import cv2
import numpy as np

W, H = 960, 540
F = 700.0                  # focal length (px)
CX, CY = W / 2, H / 2      # camera looks level, so the horizon is the row y = CY
CAM_H = 1.3                # camera height above the road (m)
LANE_W = 3.6               # lane width (m)
LINE_W = 0.15              # painted line width (m)
DASH, GAP = 3.0, 6.0       # dashed-line pattern (m)
SPEED = 25.0               # m/s (90 km/h)
FPS = 15
SS = 2                     # render at 2x and shrink (anti-aliasing)

# name: (seconds, lighting, curvature k [lateral = k * z^2], bridge shadows)
CLIPS = {
    "day":     (10, "day",   0.0,    False),
    "shadows": (10, "day",   0.0,    True),
    "night":   (10, "night", 0.0,    False),
    "curve":   (10, "day",   0.0006, False),
}
PHASE = {"day": 0.0, "shadows": 1.0, "night": 2.0, "curve": 3.0}

# ground-plane coordinates of every (supersampled) pixel below the horizon
_yy, _xx = np.mgrid[0:H * SS, 0:W * SS].astype(np.float32)
_yy, _xx = (_yy + 0.5) / SS, (_xx + 0.5) / SS
_R0 = int((CY + 2) * SS)
_Z = F * CAM_H / (_yy[_R0:] - CY)            # forward distance (m)
_X = (_xx[_R0:] - CX) * _Z / F               # lateral position (m), camera frame
_TEX = cv2.GaussianBlur(np.random.default_rng(7).normal(0, 1, (512, 512)).astype(np.float32), (0, 0), 1.5)
_TEX /= _TEX.std()


def lateral(t, name):
    """True offset of the car from its lane centre (m, + = right): a slow weave."""
    return 0.95 * np.sin(2 * np.pi * t / 7 + PHASE[name])


def true_lines(y, name, d):
    """Image x of the ego lane's left and right lines at image row y (> CY)."""
    k = CLIPS[name][2]
    z = F * CAM_H / (y - CY)
    c = k * z ** 2 - d
    return CX + F * (c - LANE_W / 2) / z, CX + F * (c + LANE_W / 2) / z


def render(t, name, rng):
    _, light, k, shadows = CLIPS[name]
    d, s, night = lateral(t, name), SPEED * t, light == "night"
    img = np.empty((H * SS, W * SS, 3), np.float32)
    img[:] = (15, 10, 8) if night else (235, 205, 165)              # sky (BGR)

    Xr = _X - (k * _Z ** 2 - d)                                      # lateral, road frame
    ground = np.empty(_Z.shape + (3,), np.float32)
    ground[:] = (120, 160, 185)                                      # sandy verge
    road = (Xr > -4.5) & (Xr < 9.6)
    tj = ((_Z + s) * 10).astype(np.int32) % 512
    ti = (Xr * 10).astype(np.int32) % 512
    asph = 88 + 7 * _TEX[tj, ti]
    ground[road] = asph[road][:, None]
    dash = ((_Z + s) % (DASH + GAP)) < DASH
    paint = np.zeros(_Z.shape, bool)
    for pos, dashed in [(-LANE_W / 2, False), (LANE_W / 2, True), (1.5 * LANE_W, True), (2.5 * LANE_W, False)]:
        m = np.abs(Xr - pos) < LINE_W / 2
        paint |= (m & dash) if dashed else m
    ground[paint] = (225, 228, 230)
    if shadows:                                                      # bridge shadows across the road
        ground[(((_Z + s) % 30) < 5) & road] *= 0.45
    if night:                                                        # headlights only; paint is retro-reflective
        lit = np.where(np.abs(_X) < 0.45 * _Z + 2.0, np.exp(-_Z / 18.0), 0.0)
        gain = 0.06 + 0.94 * lit
        gain = np.where(paint, np.maximum(gain * 1.8, 0.3), gain)
        ground *= gain[..., None].astype(np.float32)
    img[_R0:] = ground

    frame = np.clip(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8)

    # a car ahead in our lane (clutter: vertical edges, hides part of the lines)
    zc = 20 + 5 * np.sin(2 * np.pi * t / 9)
    xc, yb = CX + F * (k * zc ** 2 - d) / zc, CY + F * CAM_H / zc
    w, h = F * 1.8 / zc, F * 1.4 / zc
    cv2.rectangle(frame, (int(xc - w / 2), int(yb - h)), (int(xc + w / 2), int(yb)),
                  (12, 12, 14) if night else (35, 35, 40), -1)
    for sx in (-0.38, 0.38):
        cv2.rectangle(frame, (int(xc + sx * w - 0.08 * w), int(yb - 0.55 * h)),
                      (int(xc + sx * w + 0.08 * w), int(yb - 0.42 * h)), (60, 60, 255) if night else (40, 40, 220), -1)

    noise = rng.normal(0, 5 if night else 2.5, frame.shape)
    frame = cv2.GaussianBlur(frame.astype(np.float32), (0, 0), 0.6) + noise
    return np.clip(frame, 0, 255).astype(np.uint8)


def make_clip(name, path, seed=0, seconds=None):
    """Render a clip straight to an .mp4 file; return the per-frame truth."""
    secs = seconds or CLIPS[name][0]
    rng = np.random.default_rng(seed)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    truth = []
    for i in range(int(secs * FPS)):
        t = i / FPS
        vw.write(render(t, name, rng))
        truth.append({"frame": i, "t": round(t, 4), "d": float(lateral(t, name))})
    vw.release()
    return truth
