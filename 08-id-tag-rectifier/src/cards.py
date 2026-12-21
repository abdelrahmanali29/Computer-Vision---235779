"""Test photos of pilgrim ID cards and luggage tags (invented people - no personal data)
under harsh, uneven outdoor light, with the true corners and the true printed text."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

PX_MM = 12
_REG = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
_BOLD = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
FIRST = ["AHMED", "MOHAMED", "FATMA", "AISHA", "OMAR", "YOUSSEF", "MARIAM", "KHALED", "SARA", "IBRAHIM", "NOUR", "HASSAN"]
LAST = ["HASSAN", "MAHMOUD", "ABDELAZIZ", "SAYED", "FARAG", "SOLIMAN", "ELMASRY", "GOMAA"]
LIGHTS = ["shadow", "glare", "mixed", "dim"]


def _font(size, bold=False):
    return ImageFont.truetype(_BOLD if bold else _REG, size)


def make_card(kind, rng):
    """Returns (BGR card image, printed text lines, key fields)."""
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    if kind == "id":
        W, H = int(85.6 * PX_MM), int(54 * PX_MM)
        number = f"A{rng.integers(1000000, 9999999)}"
        lines = ["PILGRIM CARD HAJJ 2026", f"NAME: {name}", f"PASSPORT: {number}",
                 f"GROUP: {rng.integers(1, 60)} BUS: {rng.integers(1, 20)}",
                 "NATIONALITY: EGYPT", f"CAMP: MINA {rng.integers(1, 99)}"]
        band, head_ink = (200, 235, 200), (30, 90, 30)          # RGB
    else:
        W, H = int(100 * PX_MM), int(60 * PX_MM)
        number = str(rng.integers(1000000, 9999999))
        lines = ["HAJJ LUGGAGE TAG", f"NAME: {name}", f"FLIGHT: MS {rng.integers(100, 999)}",
                 f"HOTEL: AL SAFWA {rng.integers(100, 1999)}", f"TAG NO: {number}"]
        band, head_ink = (250, 215, 170), (140, 70, 20)
    img = Image.new("RGB", (W, H), (245, 245, 240))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 110], fill=band)
    d.text((40, 28), lines[0], font=_font(48, True), fill=head_ink)
    y = 150
    for ln in lines[1:]:
        d.text((40, y), ln, font=_font(42), fill=(20, 20, 20))
        y += 72
    if kind == "id":                                              # photo placeholder (no real face)
        d.rectangle([W - 240, 140, W - 40, 400], fill=(205, 200, 200))
        d.ellipse([W - 180, 170, W - 100, 260], fill=(130, 120, 120))
        d.ellipse([W - 215, 270, W - 65, 400], fill=(130, 120, 120))
    else:                                                         # string hole
        d.ellipse([W - 110, H // 2 - 35, W - 40, H // 2 + 35], fill=(60, 60, 60))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR), lines, {"number": number, "name": name}


def photograph(card, light, rng, W=1280, H=960):
    """Card on asphalt, seen at an angle, under harsh light. Returns (photo, true corners TL,TR,BR,BL)."""
    bg = np.full((H, W, 3), (70, 72, 78), np.float32)
    bg += cv2.resize(rng.normal(0, 10, (H // 6, W // 6)).astype(np.float32), (W, H))[..., None]
    h, w = card.shape[:2]
    s = rng.uniform(0.5, 0.65) * min(W / w, H / h)
    cw, ch = w * s, h * s
    cx, cy = W / 2 + rng.uniform(-60, 60), H / 2 + rng.uniform(-50, 50)
    q = np.float32([[-cw / 2, -ch / 2], [cw / 2, -ch / 2], [cw / 2, ch / 2], [-cw / 2, ch / 2]])
    t, side = rng.uniform(0.04, 0.12), int(rng.integers(4))
    if side == 0: q[0, 0] += t * cw; q[1, 0] -= t * cw
    if side == 2: q[3, 0] += t * cw; q[2, 0] -= t * cw
    if side == 1: q[1, 1] += t * ch; q[2, 1] -= t * ch
    if side == 3: q[0, 1] += t * ch; q[3, 1] -= t * ch
    a = np.radians(rng.uniform(-15, 15))
    q = q @ np.float32([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + np.float32([cx, cy])
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]), q)
    warped = cv2.warpPerspective(card, M, (W, H), flags=cv2.INTER_CUBIC).astype(np.float32)
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), M, (W, H))[..., None]
    img = warped * mask + bg * (1 - mask)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    lmap = np.ones((H, W, 3), np.float32) * np.float32([0.9, 1.0, 1.08])       # warm sunlight (BGR)
    if light in ("shadow", "mixed"):                                            # hard shadow, blue skylight
        ang = rng.uniform(0, np.pi)
        n = np.float32([np.cos(ang), np.sin(ang)])
        edge = (xx * n[0] + yy * n[1]) > (cx * n[0] + cy * n[1] + rng.uniform(-80, 80))
        m = cv2.GaussianBlur(edge.astype(np.float32), (0, 0), 8)[..., None]   # penumbra
        lmap = lmap * (1 - m) + np.float32([1.15, 1.0, 0.85]) * 0.32 * m
    if light == "dim":                                                          # backlit, uneven
        lmap *= np.linspace(0.3, 0.6, W, dtype=np.float32)[None, :, None]
    img = img * lmap
    if light in ("glare", "mixed"):                                             # sun glare on the laminate
        gx, gy = cx + rng.uniform(-150, 150), cy + rng.uniform(-80, 80)
        img += (200 * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * 55.0 ** 2)))[..., None]
    img = cv2.GaussianBlur(img, (0, 0), 0.8) + rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), q


def make_dataset(n=16, seed=8):
    """[{name, kind, light, photo, corners, lines, key}] - ID cards and tags alternate."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        kind, light = ("id", "tag")[i % 2], LIGHTS[(i // 2) % len(LIGHTS)]
        card, lines, key = make_card(kind, rng)
        photo, corners = photograph(card, light, rng)
        out.append({"name": f"{kind}_{i + 1:02d}", "kind": kind, "light": light, "photo": photo,
                    "corners": corners.tolist(), "lines": lines, "key": key})
    return out
