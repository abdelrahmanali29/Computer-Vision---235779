"""ID & luggage-tag rectifier (CSE381 Project 8).

photo -> find the card (Canny + 4-corner contour) -> homography -> flat card
-> ISP-style correction: white balance (white patch = the paper) -> CLAHE (local contrast)
-> local (adaptive) binarization -> Tesseract OCR -> character error rate
"""
import cv2
import numpy as np

STAGES = ["raw photo", "rectified", "+ white balance", "+ CLAHE", "+ binarization"]


def order_corners(pts):
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), pts[:, 1] - pts[:, 0]
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def find_card(img, work_w=900):
    """Largest contour whose convex hull simplifies to 4 corners (as in Project 1)."""
    scale = min(1.0, work_w / img.shape[1])
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 40, 120), np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:8]:
        if cv2.contourArea(c) < 0.05 * edges.size:
            break
        hull = cv2.convexHull(c)
        for eps in (0.02, 0.03, 0.05):
            ap = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
            if len(ap) == 4:
                return order_corners(ap.reshape(4, 2) / scale)
    return None


def rectify(img, corners, width=1000):
    """Homography from the 4 corners to a flat card (measured aspect ratio)."""
    tl, tr, br, bl = corners
    w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    height = int(round(width * h / w))
    dst = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    M = cv2.getPerspectiveTransform(np.float32(corners), dst)
    return cv2.warpPerspective(img, M, (width, height), flags=cv2.INTER_CUBIC)


def white_balance(card):
    """White patch (Lecture 6): the card paper is white, so scale each channel until its
    bright end (95th percentile) is neutral."""
    ref = np.percentile(card.reshape(-1, 3), 95, axis=0).astype(np.float32)
    return np.clip(card.astype(np.float32) * (235.0 / np.maximum(ref, 1)), 0, 255).astype(np.uint8)


def clahe(card, clip=2.0, tiles=8):
    """Local contrast on the lightness channel only (colours unchanged)."""
    lab = cv2.cvtColor(card, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def binarize(card, block=41, C=15):
    """Local threshold (mean of a 41x41 window): dark text stays black on both sides of a shadow.
    A 3x3 median then removes isolated specks (salt-and-pepper, Lecture 2) without eating strokes."""
    g = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    b = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, C)
    return cv2.medianBlur(b, 3)

def process(img):
    """All stages; result['stages'] follows STAGES (None after a failed card search)."""
    corners = find_card(img)
    if corners is None:
        return {"ok": False, "corners": None, "stages": [img, None, None, None, None]}
    flat = rectify(img, corners)
    wb = white_balance(flat)
    cl = clahe(wb)
    return {"ok": True, "corners": corners, "stages": [img, flat, wb, cl, binarize(cl)]}


def ocr(img, min_conf=50):
    """Tesseract, keeping only words it is at least `min_conf` % sure of (drops 'text' read
    from noise, shadow edges or the photo box), rebuilt line by line."""
    import pytesseract
    rgb = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    d = pytesseract.image_to_data(rgb, config="--psm 6", output_type=pytesseract.Output.DICT)
    lines = {}
    for i, word in enumerate(d["text"]):
        if word.strip() and float(d["conf"][i]) >= min_conf:
            lines.setdefault((d["block_num"][i], d["par_num"][i], d["line_num"][i]), []).append(word)
    return "\n".join(" ".join(ws) for _, ws in sorted(lines.items()))


def normalize(s):
    return " ".join(s.upper().split())


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pred, truth):
    """Character error rate: edits needed / characters in the true text (0 = perfect)."""
    p, t = normalize(pred), normalize(truth)
    return levenshtein(p, t) / max(1, len(t))
