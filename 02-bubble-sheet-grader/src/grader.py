"""Bubble-sheet grader pipeline (CSE381 Project 2).

photo -> find the 4 black corner markers -> homography to the template
-> adaptive threshold -> bubble contours -> fill ratio per bubble
-> decide each answer (letter / BLANK / MULTI / AMBIG) -> score + item analysis
"""
import cv2
import numpy as np

from src import template as T

FILLED, FAINT = 0.55, 0.30   # fill-ratio thresholds: >= FILLED = marked, FAINT..FILLED = unclear


def find_markers(img, work_width=1000):
    """The 4 corner squares: solid, square, right size; keep the 4 outermost."""
    scale = min(1.0, work_width / img.shape[1])
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    # local threshold: works under shadows / uneven light (one global T would not)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 51, 10)
    contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    A = bw.shape[0] * bw.shape[1]
    cands = []
    for c in contours:
        area = cv2.contourArea(c)
        if not 0.0004 * A < area < 0.005 * A:
            continue
        if len(cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)) != 4:
            continue                                   # squares only (filled bubbles have more vertices)
        hull = cv2.contourArea(cv2.convexHull(c))
        (_, (w, h), _) = cv2.minAreaRect(c)
        if hull == 0 or area / hull < 0.9 or not 0.7 < w / max(h, 1e-6) < 1.4:
            continue
        m = cv2.moments(c)
        cands.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))
    if len(cands) < 4:
        return None
    P = np.float32(cands)
    s, d = P.sum(1), P[:, 1] - P[:, 0]
    quad = np.float32([P[np.argmin(s)], P[np.argmin(d)], P[np.argmax(s)], P[np.argmax(d)]])
    if len({tuple(p) for p in quad}) < 4:
        return None
    return quad / scale                                # TL, TR, BR, BL in full-res pixels


def rectify(img, markers):
    """Homography: photographed marker centres -> template marker centres."""
    Hm = cv2.getPerspectiveTransform(np.float32(markers), T.marker_centers())
    return cv2.warpPerspective(img, Hm, (T.W, T.H)), Hm


def binarize(sheet):
    """Ink = 255. MEAN over a 75x75 window, not GAUSSIAN: the Gaussian weights
    (sigma ~ 8 px) are smaller than a filled bubble (r = 18 px), so the inside of a
    filled bubble was compared with itself and came out as paper — only the rim
    survived. A plain mean over 75x75 is dominated by paper, so the whole mark is ink."""
    gray = cv2.GaussianBlur(cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, 75, 25)


def detect_bubbles(binary):
    """Round contours of bubble size, each snapped to the nearest template bubble."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    expected = np.pi * (T.R + 1) ** 2
    templ = T.bubble_centers()
    keys = list(templ)
    pts = np.float32([templ[k] for k in keys])
    found = {}
    for c in contours:
        area = cv2.contourArea(c)
        if not 0.5 * expected < area < 1.6 * expected:
            continue
        peri = cv2.arcLength(c, True)
        if peri == 0 or 4 * np.pi * area / peri ** 2 < 0.7:    # circularity
            continue
        m = cv2.moments(c)
        x, y = m["m10"] / m["m00"], m["m01"] / m["m00"]
        dist = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
        i = int(np.argmin(dist))
        if dist[i] < T.R:
            found[keys[i]] = (x, y)
    return found


def fill_ratios(binary, found):
    """Fraction of ink inside a disc of 0.75 R (inside the printed outline)."""
    r = int(0.75 * T.R)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = xx ** 2 + yy ** 2 <= r * r
    ratios = np.zeros((T.N_Q, len(T.OPTIONS)))
    for (q, o), xy in T.bubble_centers().items():
        x, y = (int(round(v)) for v in found.get((q, o), xy))   # template position if not detected
        patch = binary[y - r:y + r + 1, x - r:x + r + 1]
        ratios[q, o] = (patch[disc] > 0).mean()
    return ratios


def decide(row):
    """One question: a letter, BLANK, MULTI (2+ marked) or AMBIG (half-filled mark)."""
    order = np.argsort(row)[::-1]
    best, second = row[order[0]], row[order[1]]
    n_filled = int((row >= FILLED).sum())
    if n_filled >= 2:
        return "MULTI"
    if n_filled == 1:
        return T.OPTIONS[order[0]] if second < FAINT else "AMBIG"
    return "AMBIG" if best >= FAINT else "BLANK"


def grade_sheet(img):
    """Full pipeline on one photo."""
    out = {"ok": False}
    markers = find_markers(img)
    if markers is None:
        return out
    sheet, Hm = rectify(img, markers)
    binary = binarize(sheet)
    found = detect_bubbles(binary)
    ratios = fill_ratios(binary, found)
    out.update(ok=True, markers=markers, H=Hm, sheet=sheet, binary=binary,
               n_bubbles=len(found), ratios=ratios, answers=[decide(r) for r in ratios])
    return out


def score(answers, key):
    """Score = matches with the key. MULTI / AMBIG score 0 and are flagged for review."""
    flags = [i + 1 for i, a in enumerate(answers) if a in ("MULTI", "AMBIG")]
    return sum(a == k for a, k in zip(answers, key)), flags


def item_analysis(all_answers, key):
    """Per question: facility = share of students who answered correctly."""
    A = np.array(all_answers)
    rows = []
    for q, k in enumerate(key):
        col = A[:, q]
        fac = float((col == k).mean())
        row = {"question": q + 1, "key": k, "facility": round(fac, 2),
               "blank": int((col == "BLANK").sum()),
               "flagged": int(np.isin(col, ["MULTI", "AMBIG"]).sum())}
        row.update({f"chose_{o}": int((col == o).sum()) for o in T.OPTIONS})
        row["note"] = "easy" if fac > 0.9 else "hard" if fac < 0.3 else ""
        rows.append(row)
    return rows


def annotate(sheet, answers, key):
    """Green = correct, red = wrong pick, blue = right answer, orange box = needs review."""
    out = sheet.copy()
    C = T.bubble_centers()
    for q, (a, k) in enumerate(zip(answers, key)):
        kx, ky = C[(q, T.OPTIONS.index(k))]
        if a in ("MULTI", "AMBIG"):
            x0, y0 = C[(q, 0)]
            cv2.rectangle(out, (x0 - 30, y0 - 30), (x0 + 4 * T.DX + 30, y0 + 30), (0, 140, 255), 3)
        elif a == k:
            cv2.circle(out, (kx, ky), T.R + 6, (0, 200, 0), 3)
        else:
            cv2.circle(out, (kx, ky), T.R + 6, (255, 0, 0), 3)
            if a != "BLANK":
                x, y = C[(q, T.OPTIONS.index(a))]
                cv2.circle(out, (x, y), T.R + 6, (0, 0, 255), 3)
    return out
