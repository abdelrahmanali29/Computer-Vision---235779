"""Test photos: Egyptian coins drawn at their real relative sizes and colours,
scattered on a table next to a reference card, with known positions and types."""
import cv2
import numpy as np

from src.coins import COINS, CARD_MM

METAL = {"silver": (185, 188, 192), "gold": (60, 160, 205)}   # BGR: nickel, brass
LIGHTS = ["none", "uneven", "lamp", "shadow", "dim"]
CARD_GRAY = 215


def coin_patch(r, kind, rng):
    """One coin: metal colour(s), light from top-left, reeded edge, rim ring, numeral."""
    spec = COINS[kind]
    s = int(np.ceil(r)) + 2
    yy, xx = np.mgrid[-s:s + 1, -s:s + 1].astype(np.float32)
    rho, theta = np.hypot(xx, yy), np.arctan2(yy, xx)
    alpha = np.clip(r - rho + 0.5, 0, 1)
    col = np.empty(rho.shape + (3,), np.float32)
    col[:] = METAL[spec["outer"]]
    col[rho < 0.62 * r] = METAL[spec["inner"]]
    shade = 1 + 0.22 * (-(xx + yy) / (2 * r))
    shade *= 1 + cv2.GaussianBlur(rng.normal(0, 0.08, rho.shape).astype(np.float32), (0, 0), 2)
    edge = (rho > r - 3) & (rho <= r + 1)
    shade[edge] *= 0.65 + 0.15 * (np.sin(90 * theta[edge]) > 0)
    shade[np.abs(rho - 0.82 * r) < 1.2] *= 0.85
    txt = np.zeros(rho.shape, np.uint8)
    thick, scale = max(1, int(r / 25)), r / 45
    (tw, tht), _ = cv2.getTextSize(spec["text"], cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.putText(txt, spec["text"], (s - tw // 2, s + tht // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thick)
    shade[txt > 0] *= 0.8
    return col * shade[..., None], alpha, s


def make_scene(rng, light, touching, W=1600, H=1200):
    ppmm = rng.uniform(6.0, 7.5)                       # camera height varies per photo
    img = np.full((H, W, 3), (50, 58, 70), np.float32)
    img += cv2.resize(rng.normal(0, 10, (H // 16, W // 16, 3)), (W, H)).astype(np.float32)

    # reference card on the left or right side
    cw, ch = CARD_MM[0] * ppmm, CARD_MM[1] * ppmm
    if rng.random() < 0.5:
        cx = rng.uniform(0.05, 0.2) * W + cw / 2
    else:
        cx = W - rng.uniform(0.05, 0.2) * W - cw / 2
    cy = rng.uniform(ch, H - ch)
    box = cv2.boxPoints(((cx, cy), (cw, ch), rng.uniform(-20, 20))).astype(np.float32)

    # coins: random types, no overlap (touching scenes: placed edge to edge)
    kinds, coins, n = list(COINS), [], int(rng.integers(5, 16))
    for _ in range(5000):
        if len(coins) == n:
            break
        kind = kinds[int(rng.integers(len(kinds)))]
        r = COINS[kind]["d_mm"] / 2 * ppmm
        if touching and coins and rng.random() < 0.6:
            c = coins[int(rng.integers(len(coins)))]
            a = rng.uniform(0, 2 * np.pi)
            dist = r + c["r"] + rng.uniform(-1, 1)
            x, y = c["x"] + dist * np.cos(a), c["y"] + dist * np.sin(a)
        else:
            x, y = rng.uniform(r + 10, W - r - 10), rng.uniform(r + 10, H - r - 10)
        x, y = float(round(x)), float(round(y))
        if not (r + 10 < x < W - r - 10 and r + 10 < y < H - r - 10):
            continue
        if cv2.pointPolygonTest(box, (x, y), True) > -(r + 15):
            continue
        gap = -1.5 if touching else 10
        if any(np.hypot(x - c["x"], y - c["y"]) < r + c["r"] + gap for c in coins):
            continue
        coins.append({"x": x, "y": y, "r": float(r), "type": kind})

    # soft shadows, then the card, then the coins
    sh = np.zeros((H, W), np.uint8)
    for c in coins:
        cv2.circle(sh, (int(c["x"] + 0.08 * c["r"]), int(c["y"] + 0.1 * c["r"])), int(c["r"]), 255, -1)
    sh = cv2.GaussianBlur(sh.astype(np.float32) / 255, (0, 0), 4)
    img *= (1 - 0.45 * sh)[..., None]
    card = np.zeros((H, W), np.uint8)
    cv2.fillPoly(card, [box.astype(np.int32)], 255, lineType=cv2.LINE_AA)
    a = (card.astype(np.float32) / 255)[..., None]
    img = img * (1 - a) + CARD_GRAY * a
    for c in coins:
        col, alpha, s = coin_patch(c["r"], c["type"], rng)
        x, y = int(c["x"]), int(c["y"])
        region = img[y - s:y + s + 1, x - s:x + s + 1]
        region[:] = region * (1 - alpha[..., None]) + col * alpha[..., None]

    # lighting, blur, sensor noise
    if light == "uneven":
        img *= np.linspace(0.6, 1.1, W, dtype=np.float32)[None, :, None]
    elif light == "lamp":
        img *= np.float32([0.7, 0.95, 1.15])
    elif light == "shadow":
        m = np.ones((H, W), np.float32)
        m[:, :int(W * rng.uniform(0.3, 0.6))] = 0.55
        img *= cv2.GaussianBlur(m, (0, 0), 25)[..., None]
    elif light == "dim":
        img *= 0.4
    img = cv2.GaussianBlur(img, (0, 0), 0.8) + rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), coins, ppmm


def make_scenes(n=15, seed=3):
    """Returns [(name, photo, coins_truth, light, touching, ppmm)]."""
    rng = np.random.default_rng(seed)
    scenes = []
    for i in range(n):
        light, touching = LIGHTS[i % len(LIGHTS)], i >= n - 3
        img, coins, ppmm = make_scene(rng, light, touching)
        scenes.append((f"coins_{i + 1:02d}", img, coins, light, touching, ppmm))
    return scenes
