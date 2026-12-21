"""Synthetic phone camera, chessboard photos and produce scenes with exact ground truth.

Every image is ray-traced through a known pinhole camera (K) with radial lens
distortion, so the calibration and every fruit size can be checked exactly.
Fruits are ellipsoids lying on a table; the light casts shadows on the table.
"""
import numpy as np
import cv2

W, H = 1280, 960
K_TRUE = np.array([[1100.0, 0.0, 640.0],
                   [0.0, 1100.0, 480.0],
                   [0.0, 0.0, 1.0]])
DIST_TRUE = np.array([-0.10, 0.02, 0.0, 0.0, 0.0])    # k1, k2, p1, p2, k3 (mild barrel)
SS = 2                                               # supersampling (anti-aliasing)
AMB, DIF = 0.5, 0.5                                  # ambient / direct light

BOARD, SQUARE = (9, 6), 25.0      # calibration chessboard: inner corners, square (mm)
CARD, CARD_SQ = (5, 4), 20.0      # reference card on the table: inner corners, square (mm)
CARD_BORDER = 10.0                # white margin around the card's squares (mm)

FRUITS = {   # BGR colour, length range (mm), width/length, height/width
    "orange": ((30, 125, 235), (70, 85), (0.95, 1.00), 0.95),
    "lemon":  ((40, 205, 235), (65, 80), (0.72, 0.80), 1.00),
    "lime":   ((45, 165, 95),  (45, 60), (0.95, 1.00), 0.97),
    "apple":  ((50, 45, 175),  (68, 85), (0.93, 1.00), 0.88),
    "kiwi":   ((45, 95, 130),  (60, 75), (0.78, 0.85), 0.95),
}
TOMATO = {"green": (75, 150, 105), "turning": (45, 130, 225), "red": (40, 45, 200)}
TOMATO_SIZE = ((50, 80), (0.95, 1.00), 0.85)


# ---------------------------------------------------------------- camera
_RAYS = None


def pixel_rays():
    """Camera-frame ray (x, y, 1) of every supersampled pixel, lens distortion removed."""
    global _RAYS
    if _RAYS is None:
        fx, fy = K_TRUE[0, 0] * SS, K_TRUE[1, 1] * SS
        cx, cy = K_TRUE[0, 2] * SS + (SS - 1) / 2, K_TRUE[1, 2] * SS + (SS - 1) / 2
        u, v = np.meshgrid(np.arange(W * SS, dtype=np.float64), np.arange(H * SS, dtype=np.float64))
        xd, yd = (u - cx) / fx, (v - cy) / fy
        x, y = xd.copy(), yd.copy()
        k1, k2 = DIST_TRUE[0], DIST_TRUE[1]
        for _ in range(30):                       # invert x_d = x (1 + k1 r^2 + k2 r^4)
            r2 = x * x + y * y
            f = 1 + k1 * r2 + k2 * r2 * r2
            x, y = xd / f, yd / f
        _RAYS = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3)
    return _RAYS


def look_at(C, target, up):
    """World->camera rotation R and translation t of a camera at C looking at target ('up' = image top)."""
    C, target, up = (np.asarray(a, float) for a in (C, target, up))
    z = target - C
    z /= np.linalg.norm(z)
    y = -(up - (up @ z) * z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    R = np.stack([x, y, z])
    return R, -R @ C


def project(P, R, t):
    """World points -> distorted pixels (true camera) and their depth."""
    P = np.asarray(P, np.float64).reshape(-1, 3)
    rvec, _ = cv2.Rodrigues(R)
    uv, _ = cv2.projectPoints(P.reshape(-1, 1, 3), rvec, np.asarray(t, np.float64), K_TRUE, DIST_TRUE)
    return uv.reshape(-1, 2), (P @ R.T + t)[:, 2]


def inside(P, R, t, margin):
    uv, z = project(P, R, t)
    return bool(np.all(z > 1) and np.all((uv[:, 0] > margin) & (uv[:, 0] < W - margin)
                                         & (uv[:, 1] > margin) & (uv[:, 1] < H - margin)))


def finish(hi, rng, gain=None):
    """Supersampled float BGR (0-1) -> 8-bit photo with slight optical blur and sensor noise."""
    img = cv2.resize(hi.reshape(H * SS, W * SS, 3).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    if gain is not None:
        img = img * gain[..., None]
    img = cv2.GaussianBlur(img, (0, 0), 0.6) * 255
    img += rng.normal(0, 2.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- calibration photos
def render_board(R, t, rng):
    """Chessboard (plane z = 0 of its own frame) on white paper on a grey desk."""
    d = pixel_rays() @ R
    C = -R.T @ t
    dz = d[:, 2]
    s = np.where(np.abs(dz) > 1e-9, -C[2] / np.where(np.abs(dz) > 1e-9, dz, 1.0), -1.0)
    X, Y = C[0] + s * d[:, 0], C[1] + s * d[:, 1]
    bw, bh, m = (BOARD[0] + 1) * SQUARE, (BOARD[1] + 1) * SQUARE, 15.0
    val = np.full(len(s), 0.30)
    hit = s > 0
    val[hit & (X > -m) & (X < bw + m) & (Y > -m) & (Y < bh + m)] = 0.90
    inb = hit & (X >= 0) & (X < bw) & (Y >= 0) & (Y < bh)
    ix = np.floor(np.where(inb, X, 0) / SQUARE).astype(int)
    iy = np.floor(np.where(inb, Y, 0) / SQUARE).astype(int)
    val[inb & ((ix + iy) % 2 == 0)] = 0.07
    yy, xx = np.mgrid[0:H, 0:W]
    gain = 0.85 + 0.25 * (rng.uniform(-1, 1) * (xx / W - 0.5) + rng.uniform(-1, 1) * (yy / H - 0.5))
    return finish(np.repeat(val[:, None], 3, 1), rng, gain.astype(np.float32))


def board_pose(rng):
    """Random hand-held view of the whole chessboard (distance 450-750 mm, tilt up to 40 deg)."""
    bw, bh = (BOARD[0] + 1) * SQUARE, (BOARD[1] + 1) * SQUARE
    centre = np.array([bw / 2, bh / 2, 0.0])
    outline = np.array([[-15, -15, 0], [bw + 15, -15, 0], [bw + 15, bh + 15, 0], [-15, bh + 15, 0]], float)
    for _ in range(1000):
        dist = rng.uniform(450, 750)
        tilt, az = np.radians(rng.uniform(0, 40)), rng.uniform(0, 2 * np.pi)
        C = centre + dist * np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)])
        target = centre + np.array([rng.uniform(-110, 110), rng.uniform(-80, 80), 0.0])
        roll = rng.uniform(0, 2 * np.pi)
        R, t = look_at(C, target, [np.cos(roll), np.sin(roll), 0.0])
        if inside(outline, R, t, 20):
            return R, t
    raise RuntimeError("no board pose found")


def make_calibration(n=15, seed=9):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        R, t = board_pose(rng)
        out.append((f"calib_{i + 1:02d}", render_board(R, t, rng)))
    return out


# ---------------------------------------------------------------- produce scenes
def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def card_outline(cx, cy, phi):
    bw, bh, m = (CARD[0] + 1) * CARD_SQ, (CARD[1] + 1) * CARD_SQ, CARD_BORDER
    loc = np.array([[-m, -m], [bw + m, -m], [bw + m, bh + m], [-m, bh + m]]) - [bw / 2, bh / 2]
    xy = loc @ rot_z(phi)[:2, :2].T + [cx, cy]
    return np.c_[xy, np.zeros(4)]


def new_fruit(kind, stage, rng):
    if kind == "tomato":
        colour = TOMATO[stage]
        (lo, hi), (r0, r1), hc = TOMATO_SIZE
    else:
        colour, (lo, hi), (r0, r1), hc = FRUITS[kind]
    a = rng.uniform(lo, hi) / 2
    b = a * rng.uniform(r0, r1)
    c = b * hc
    colour = tuple(float(np.clip(v * rng.uniform(0.92, 1.08), 0, 255)) for v in colour)
    return dict(kind=kind, stage=stage, a=a, b=b, c=c, yaw=rng.uniform(0, np.pi),
                colour=colour, length=2 * a, width=2 * b)


def make_scene(name, items, rng):
    """items: list of (kind, stage). Lays out a reference card and the produce under a random phone pose."""
    for _ in range(300):
        h = rng.uniform(400, 480)
        tilt = np.radians(rng.uniform(0, 25))
        C = np.array([0.0, -h * np.tan(tilt), h])
        R, t = look_at(C, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        card = None
        for _ in range(300):
            c = (rng.uniform(-170, 170), rng.uniform(-130, 150), rng.uniform(0, 2 * np.pi))
            if inside(card_outline(*c), R, t, 25):
                card = c
                break
        if card is None:
            continue
        placed = [(card[0], card[1], 105.0)]
        fruits = []
        for kind, stage in items:
            f = new_fruit(kind, stage, rng)
            for _ in range(500):
                x, y = rng.uniform(-210, 210), rng.uniform(-160, 190)
                if any(np.hypot(x - px, y - py) < f["a"] + pr + 20 for px, py, pr in placed):
                    continue
                box = np.array([[x + sx * f["a"], y + sy * f["a"], z]
                                for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, 2 * f["c"])])
                if inside(box, R, t, 25):
                    f["centre"] = np.array([x, y, f["c"]])
                    placed.append((x, y, f["a"]))
                    fruits.append(f)
                    break
            else:
                break
        if len(fruits) == len(items):
            el, az = np.radians(rng.uniform(55, 75)), rng.uniform(0, 2 * np.pi)
            light = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            table = np.clip(np.array([0.70, 0.77, 0.83]) + rng.uniform(-0.03, 0.03, 3), 0, 1)
            return dict(name=name, R=R, t=t, C=C, card=card, fruits=fruits, light=light,
                        table=table, phase=rng.uniform(0, 2 * np.pi, 3))
    raise RuntimeError(f"could not lay out {name}")


def make_scenes(n_produce=10, n_tomato=4, seed=19):
    rng = np.random.default_rng(seed)
    scenes = []
    for i in range(n_produce):
        kinds = rng.choice(list(FRUITS), size=int(rng.integers(3, 6)), replace=False)
        scenes.append(make_scene(f"produce_{i + 1:02d}", [(str(k), None) for k in kinds], rng))
    for i in range(n_tomato):
        stages = ["green", "turning", "red"] + [str(s) for s in rng.choice(list(TOMATO), 2)]
        scenes.append(make_scene(f"tomato_{i + 1:02d}", [("tomato", s) for s in stages], rng))
    return scenes


def hit_ellipsoid(o, d, f):
    """Ray parameters (entry, exit) where o + s d meets fruit f; inf where it misses."""
    Rz, ax = rot_z(f["yaw"]), np.array([f["a"], f["b"], f["c"]])
    ol = ((o - f["centre"]) @ Rz) / ax
    dl = (d @ Rz) / ax
    A, B, Cq = np.broadcast_arrays(np.sum(dl * dl, -1), 2 * np.sum(ol * dl, -1), np.sum(ol * ol, -1) - 1)
    disc = B * B - 4 * A * Cq
    s1, s2 = np.full(disc.shape, np.inf), np.full(disc.shape, np.inf)
    ok = disc >= 0
    r = np.sqrt(disc[ok])
    s1[ok] = (-B[ok] - r) / (2 * A[ok])
    s2[ok] = (-B[ok] + r) / (2 * A[ok])
    return s1, s2


def table_albedo(X, Y, scene):
    ph = scene["phase"]
    tex = 1 + 0.03 * np.sin(X / 23 + ph[0]) * np.sin(Y / 31 + ph[1]) + 0.02 * np.sin((X + Y) / 9 + ph[2])
    alb = scene["table"][None, :] * tex[:, None]
    cx, cy, phi = scene["card"]
    bw, bh = (CARD[0] + 1) * CARD_SQ, (CARD[1] + 1) * CARD_SQ
    loc = np.stack([X - cx, Y - cy], 1) @ rot_z(phi)[:2, :2] + [bw / 2, bh / 2]
    lx, ly = loc[:, 0], loc[:, 1]
    m = CARD_BORDER
    alb[(lx > -m) & (lx < bw + m) & (ly > -m) & (ly < bh + m)] = 0.92
    inb = (lx >= 0) & (lx < bw) & (ly >= 0) & (ly < bh)
    ix = np.floor(np.where(inb, lx, 0) / CARD_SQ).astype(int)
    iy = np.floor(np.where(inb, ly, 0) / CARD_SQ).astype(int)
    alb[inb & ((ix + iy) % 2 == 0)] = 0.07
    return alb


def render_scene(scene, rng):
    R, C, L = scene["R"], scene["C"], scene["light"]
    d = pixel_rays() @ R
    down = d[:, 2] < -1e-9
    best = np.where(down, -C[2] / np.where(down, d[:, 2], -1.0), np.inf)
    idx = np.full(len(d), -1)
    for k, f in enumerate(scene["fruits"]):
        s1, _ = hit_ellipsoid(C, d, f)
        closer = (s1 > 0) & (s1 < best)
        best[closer] = s1[closer]
        idx[closer] = k
    out = np.zeros((len(d), 3))
    tab = (idx < 0) & np.isfinite(best)
    P = C + best[tab][:, None] * d[tab]
    lit = np.ones(len(P))
    for f in scene["fruits"]:                       # cast shadows on the table
        _, s2 = hit_ellipsoid(P, L, f)
        lit[np.isfinite(s2) & (s2 > 0)] = 0.0
    out[tab] = table_albedo(P[:, 0], P[:, 1], scene) * (AMB + DIF * L[2] * lit)[:, None]
    for k, f in enumerate(scene["fruits"]):
        m = idx == k
        if not m.any():
            continue
        dm = d[m]
        P = C + best[m][:, None] * dm
        Rz, ax = rot_z(f["yaw"]), np.array([f["a"], f["b"], f["c"]])
        n = (((P - f["centre"]) @ Rz) / ax ** 2) @ Rz.T
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        V = -dm / np.linalg.norm(dm, axis=1, keepdims=True)
        Hv = V + L
        Hv /= np.linalg.norm(Hv, axis=1, keepdims=True)
        diffuse = np.clip(n @ L, 0, None)
        spec = 0.25 * np.clip(np.sum(n * Hv, 1), 0, None) ** 40
        out[m] = np.array(f["colour"]) / 255 * (AMB + DIF * diffuse)[:, None] + spec[:, None]
    return finish(out, rng)


def fruit_pixels(scene):
    """Pixel position of each fruit's centre (true camera) - used to match detections to the truth."""
    uv, _ = project([f["centre"] for f in scene["fruits"]], scene["R"], scene["t"])
    return uv


def to_truth(scene):
    return {
        "camera_height_mm": round(float(scene["C"][2]), 2),
        "tilt_deg": round(float(np.degrees(np.arccos(-scene["R"][2, 2]))), 2),
        "fruits": [{"kind": f["kind"], "stage": f["stage"],
                    "x_mm": round(float(f["centre"][0]), 2), "y_mm": round(float(f["centre"][1]), 2),
                    "length_mm": round(float(f["length"]), 2), "width_mm": round(float(f["width"]), 2),
                    "height_mm": round(float(2 * f["c"]), 2)} for f in scene["fruits"]],
    }
