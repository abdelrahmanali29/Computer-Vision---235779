"""Broadcast-style test photos of a futsal court. The top-down court is mapped into a camera
with the plane homography H = K [r1 r2 t] (from P = K[R|t], Lecture 6), so the true homography,
the court corners and every player's position are known."""
import cv2
import numpy as np

from src import court as C

IMG_W, IMG_H, SS = 1280, 720, 2
FLOORS = {"blue": (165, 95, 45), "green": (70, 140, 60), "orange": (45, 120, 215)}   # BGR
LIGHTS = ["none", "uneven", "warm", "dim"]
TEAMS = {"A": (40, 40, 200), "B": (30, 200, 235)}                                     # red, yellow
TEX_PPM, TEX_MARGIN = 50, 4.0
TEX2WORLD = np.float64([[1 / TEX_PPM, 0, -TEX_MARGIN], [0, 1 / TEX_PPM, -TEX_MARGIN], [0, 0, 1]])


def court_texture(floor, rng):
    w = int((C.LENGTH + 2 * TEX_MARGIN) * TEX_PPM)
    h = int((C.WIDTH + 2 * TEX_MARGIN) * TEX_PPM)
    shade = 1 + cv2.resize(rng.normal(0, 0.04, (h // 20, w // 20)).astype(np.float32), (w, h))
    tex = np.clip(np.float32(FLOORS[floor]) * shade[..., None], 0, 255).astype(np.uint8)
    world2tex = np.linalg.inv(TEX2WORLD)
    for pl in C.markings():
        pts = np.round(C.transform(pl, world2tex)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(tex, [pts], False, (235, 235, 235), int(round(C.LINE_W * TEX_PPM)), cv2.LINE_AA)
    return tex


def camera(rng):
    """Camera high in the stands behind the near touchline, looking at the court centre."""
    f = rng.uniform(740, 800)
    cam = np.array([C.LENGTH / 2 + rng.uniform(-1, 1), -rng.uniform(25, 28), rng.uniform(14, 18)])
    target = np.array([C.LENGTH / 2 + rng.uniform(-1, 1), C.WIDTH / 2 + rng.uniform(-1, 1), 0.0])
    fwd = (target - cam) / np.linalg.norm(target - cam)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])                  # rows: camera x (right), y (down), z (forward)
    t = -R @ cam
    K = np.float64([[f, 0, IMG_W / 2], [0, f, IMG_H / 2], [0, 0, 1]])
    return K, R, t


def stands(rng):
    h, w = IMG_H * SS, IMG_W * SS
    img = np.full((h, w, 3), (50, 48, 55), np.float32)
    return img + cv2.resize(rng.normal(0, 12, (h // 8, w // 8, 3)), (w, h)).astype(np.float32)


def draw_players(img, K, R, t, players):
    P = K @ np.column_stack([R, t])

    def proj(X):
        p = P @ np.append(X, 1.0)
        return p[:2] / p[2] * SS, p[2]

    for pl in sorted(players, key=lambda p: -p["Y"]):            # far players first (occlusion)
        foot, depth = proj([pl["X"], pl["Y"], 0.0])
        head, _ = proj([pl["X"], pl["Y"], 1.75])
        half = K[0, 0] * 0.28 / depth * SS
        x, yf, yh = foot[0], foot[1], head[1]
        tall, col = yf - yh, TEAMS[pl["team"]]
        cv2.rectangle(img, (int(x - half), int(yh + 0.15 * tall)), (int(x + half), int(yf - 0.45 * tall)), col, -1)
        cv2.rectangle(img, (int(x - 0.9 * half), int(yf - 0.45 * tall)), (int(x + 0.9 * half), int(yf - 0.3 * tall)), (25, 25, 25), -1)
        cv2.rectangle(img, (int(x - 0.7 * half), int(yf - 0.3 * tall)), (int(x + 0.7 * half), int(yf)), col, -1)
        cv2.circle(img, (int(x), int(yh + 0.08 * tall)), int(max(2, 0.6 * half)), (110, 150, 205), -1)


def render(rng, floor, light, n_players):
    K, R, t = camera(rng)
    Hw = K @ np.column_stack([R[:, 0], R[:, 1], t])           # world (X, Y, 1) -> image (plane homography)
    size = (IMG_W * SS, IMG_H * SS)
    Ht = np.diag([SS, SS, 1.0]) @ Hw @ TEX2WORLD
    tex = court_texture(floor, rng)
    court = cv2.warpPerspective(tex, Ht, size, flags=cv2.INTER_LINEAR).astype(np.float32)
    mask = cv2.warpPerspective(np.ones(tex.shape[:2], np.float32), Ht, size)[..., None]
    img = np.clip(court * mask + stands(rng) * (1 - mask), 0, 255).astype(np.uint8)

    players = [{"X": float(rng.uniform(1, 39)), "Y": float(rng.uniform(0.5, 19.5)), "team": "AB"[i % 2]}
               for i in range(n_players)]
    draw_players(img, K, R, t, players)

    img = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    if light == "uneven":
        img *= np.linspace(0.6, 1.1, IMG_W, dtype=np.float32)[None, :, None]
    elif light == "warm":
        img *= np.float32([0.75, 0.95, 1.15])
    elif light == "dim":
        img *= 0.45
    img = cv2.GaussianBlur(img, (0, 0), 0.6) + rng.normal(0, 3, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)

    for p in players:                                         # true foot pixel = where you would click
        p["u"], p["v"] = (float(c) for c in C.transform([[p["X"], p["Y"]]], Hw)[0])
    truth = {"floor": floor, "light": light, "H_world2img": Hw.tolist(),
             "corners_img": C.transform(C.CORNERS, Hw).tolist(), "players": players}
    return img, truth


def make_photos(n=12, seed=5):
    """Returns [(name, image, truth)]: 3 floor colours x 4 lightings."""
    rng = np.random.default_rng(seed)
    floors = list(FLOORS)
    out = []
    for i in range(n):
        floor, light = floors[i % len(floors)], LIGHTS[(i // len(floors)) % len(LIGHTS)]
        img, truth = render(rng, floor, light, int(rng.integers(6, 11)))
        out.append((f"court_{i + 1:02d}", img, truth))
    return out
