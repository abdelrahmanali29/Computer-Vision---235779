"""Egyptian coin counter & sorter (CSE381 Project 3).

photo -> reference card (px per mm + white balance) -> Gaussian blur -> HoughCircles
-> refine each radius on the edge -> diameter in mm -> size bin + colour check
-> denomination -> total value in EGP
"""
import cv2
import numpy as np

from src.coins import COINS, CARD_MM

S_GOLD = 60      # HSV saturation: brass (gold) is well above, nickel (silver) well below
D_MIN, D_MAX = 19.5, 26.5   # mm: anything outside is not one of our coins


def find_card(img):
    """Reference card = largest bright 4-sided contour with the card's aspect ratio."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    A = img.shape[0] * img.shape[1]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(c) < 0.02 * A:
            break
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        (_, (w, h), _) = cv2.minAreaRect(c)
        long_px, short_px = max(w, h), min(w, h)
        if abs(long_px / short_px - CARD_MM[0] / CARD_MM[1]) > 0.15:
            continue
        ppmm = (long_px / CARD_MM[0] + short_px / CARD_MM[1]) / 2
        return approx.reshape(4, 2).astype(np.float32), ppmm
    return None, None


CARD_TARGET = 200   # grey level the card is scaled to (fixes colour cast AND exposure)


def white_balance(img, card):
    """White-patch balance + exposure: the card is a known neutral grey, so scale each
    channel until the card reads CARD_TARGET. Removes a lamp's colour cast and brightens
    dim photos, so coin rims are strong enough for HoughCircles' Canny threshold."""
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, card.astype(np.int32), 255)
    mask = cv2.erode(mask, np.ones((15, 15), np.uint8))
    ref = np.array(cv2.mean(img, mask=mask)[:3])
    gains = CARD_TARGET / np.maximum(ref, 1)
    return np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)


def refine_radius(mag, x, y, r0, n_rays=72):
    """Hough radii are coarse: along 72 rays take the strongest edge, then the median."""
    angles = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    radii = np.arange(0.75 * r0, 1.25 * r0, 0.5)
    xs = np.clip(x + np.outer(np.cos(angles), radii), 0, mag.shape[1] - 1).astype(int)
    ys = np.clip(y + np.outer(np.sin(angles), radii), 0, mag.shape[0] - 1).astype(int)
    return float(np.median(radii[np.argmax(mag[ys, xs], axis=1)]))


def detect_coins(img, ppmm, card):
    """Gaussian blur -> HoughCircles with radius limits from the card scale."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 2)
    r_small = 21 / 2 * ppmm
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=1.7 * r_small,
                               param1=100, param2=30,
                               minRadius=int(0.85 * r_small), maxRadius=int(1.15 * 25 / 2 * ppmm))
    if circles is None:
        return []
    mag = cv2.magnitude(cv2.Sobel(blur, cv2.CV_32F, 1, 0), cv2.Sobel(blur, cv2.CV_32F, 0, 1))
    out = []
    for x, y, r in circles[0]:
        if cv2.pointPolygonTest(card, (float(x), float(y)), False) >= 0:
            continue                                   # nothing to count on the card
        out.append((float(x), float(y), refine_radius(mag, x, y, r)))
    return out


def median_saturation(hsv, x, y, r, r0, r1):
    """Median HSV saturation in the ring r0*r .. r1*r around (x, y)."""
    xi, yi, R = int(round(x)), int(round(y)), int(np.ceil(r)) + 1
    y0, y1 = max(0, yi - R), min(hsv.shape[0], yi + R + 1)
    x0, x1 = max(0, xi - R), min(hsv.shape[1], xi + R + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rho = np.hypot(xx - x, yy - y) / r
    sel = hsv[y0:y1, x0:x1, 1][(rho >= r0) & (rho < r1)]
    return float(np.median(sel)) if sel.size else 0.0


def classify_size_only(d_mm):
    """Brief's baseline: nearest nominal diameter (cannot see the new 21 mm pound)."""
    if not D_MIN <= d_mm <= D_MAX:
        return "unknown"
    return min(["25PT", "50PT", "1EGP"], key=lambda c: abs(COINS[c]["d_mm"] - d_mm))


def classify(d_mm, s_center, s_ring):
    """Size + colour (stretch goal)."""
    if not D_MIN <= d_mm <= D_MAX:
        return "unknown"
    gold_c, gold_r = s_center > S_GOLD, s_ring > S_GOLD
    if gold_c and not gold_r:
        return "1EGP"                                  # gold centre, silver ring
    if not gold_c:
        return "25PT"                                  # all silver
    return "1EGP_new" if d_mm < 22 else "50PT"         # all gold: 21 mm vs 23 mm


def count_coins(img):
    """Full pipeline on one photo."""
    card, ppmm = find_card(img)
    if card is None:
        return {"ok": False}
    bal = white_balance(img, card)
    hsv = cv2.cvtColor(bal, cv2.COLOR_BGR2HSV)
    coins = []
    for x, y, r in detect_coins(bal, ppmm, card):
        d = 2 * r / ppmm
        sc = median_saturation(hsv, x, y, r, 0.0, 0.45)
        sr = median_saturation(hsv, x, y, r, 0.72, 0.92)
        coins.append({"x": x, "y": y, "r": r, "d_mm": d, "s_center": sc, "s_ring": sr,
                      "label": classify(d, sc, sr), "label_size_only": classify_size_only(d)})
    total = sum(COINS[c["label"]]["value"] for c in coins if c["label"] in COINS)
    return {"ok": True, "card": card, "ppmm": ppmm, "balanced": bal, "coins": coins, "total": total}


LABEL_COLOUR = {"25PT": (200, 200, 200), "50PT": (0, 200, 255), "1EGP": (0, 255, 0),
                "1EGP_new": (255, 0, 255), "unknown": (0, 0, 255)}


def annotate(img, res):
    out = img.copy()
    cv2.polylines(out, [res["card"].astype(np.int32)], True, (255, 255, 0), 3)
    for c in res["coins"]:
        col = LABEL_COLOUR.get(c["label"], (0, 0, 255))
        cv2.circle(out, (int(c["x"]), int(c["y"])), int(c["r"]), col, 3)
        cv2.putText(out, f'{c["label"]} {c["d_mm"]:.1f}mm', (int(c["x"] - c["r"]), int(c["y"] - c["r"] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    cv2.putText(out, f'{len(res["coins"])} coins = {res["total"]:.2f} EGP', (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    return out
