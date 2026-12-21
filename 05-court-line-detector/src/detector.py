"""Sports-court line detector + top-down tactical view (CSE381 Project 5).

photo -> floor region (dominant hue) -> white-line mask (darkest channel) -> HoughLines
-> robust line refit -> pick lines by support (touchlines / goal lines / halfway)
-> match to the template -> homography image -> metres -> top-down warp + player positions
"""
import cv2
import numpy as np

from src import court as C

MIN_FIT = 0.85   # accept a match only if >= 85 % of template points land on white pixels
FONT = cv2.FONT_HERSHEY_SIMPLEX


def floor_mask(hsv):
    """Court area. The floor's colour (dominant hue) and brightness are measured in the image
    centre, where the court always is; then the largest region with that hue and at least
    half that brightness is kept. Stands can look 'saturated' under a warm lamp, but they
    are darker than the floor (and usually a different hue)."""
    hue = hsv[..., 0].astype(np.int16)
    s, v = hsv[..., 1], hsv[..., 2]
    h, w = s.shape
    band = (slice(int(0.45 * h), int(0.60 * h)), slice(int(0.2 * w), int(0.8 * w)))
    sat_c = s[band] > 80
    if sat_c.sum() < 500:
        return None
    hist = np.bincount(hue[band][sat_c].ravel(), minlength=180)[:180]
    hist = np.convolve(np.r_[hist[-5:], hist, hist[:5]], np.ones(11), "valid")   # smooth, hue is circular
    h0 = int(np.argmax(hist))
    dh = np.abs(hue - h0)
    dh = np.minimum(dh, 180 - dh)
    ref = v[band][sat_c & (dh[band] < 12)]
    if ref.size == 0:
        return None
    ref_v = float(np.median(ref))
    floor = ((s > 80) & (dh < 12) & (v > 0.5 * ref_v)).astype(np.uint8) * 255
    floor = cv2.morphologyEx(floor, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))     # drop specks
    floor = cv2.morphologyEx(floor, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))  # bridge the white lines
    cnts, _ = cv2.findContours(floor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    m = np.zeros(s.shape, np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(max(cnts, key=cv2.contourArea)), 255)
    return cv2.erode(m, np.ones((9, 9), np.uint8))    # stay off the floor's outer edge


def line_mask(img):
    """White line pixels: the DARKEST channel is clearly brighter than its local average.
    White is bright in B, G and R; floor paint is dark in at least one. Unlike saturation,
    this survives JPEG chroma subsampling and coloured light. The image is first scaled so
    the floor always has the same brightness (exposure normalisation), so dim photos keep
    enough line contrast."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    fm = floor_mask(hsv)
    if fm is None:
        return None
    floor_v = float(np.median(hsv[..., 2][fm > 0]))
    white = img.min(axis=2).astype(np.float32) * (160.0 / max(floor_v, 1.0))
    local = cv2.blur(white, (41, 41))
    return ((white > local + 25) & (fm > 0)).astype(np.uint8) * 255


def _same(l1, l2, dr=12.0, dt=np.deg2rad(3)):
    (r1, t1), (r2, t2) = l1, l2
    if abs(t1 - t2) < dt and abs(r1 - r2) < dr:
        return True
    return abs(abs(t1 - t2) - np.pi) < dt and abs(r1 + r2) < dr


def hough_lines(mask, max_lines=60):
    """(rho, theta) lines, strongest first, near-duplicates merged."""
    w = mask.shape[1]
    raw = cv2.HoughLines(mask, 1, np.pi / 360, int(0.05 * w))
    if raw is None:
        return []
    raw = raw.reshape(len(raw), -1)[:, :2]          # works for OpenCV 4 and 5 output shapes
    kept = []
    for rho, th in raw:
        line = (float(rho), float(th))
        if not any(_same(line, k) for k in kept):
            kept.append(line)
            if len(kept) == max_lines:
                break
    return kept


def refine(xs, ys, rho, th, band=4.0):
    """Robust (Huber) line fit to the mask pixels within `band` px of a Hough line.
    Returns (nx, ny, c) with nx*x + ny*y = c."""
    nx, ny = np.cos(th), np.sin(th)
    near = np.abs(xs * nx + ys * ny - rho) < band
    if near.sum() < 20:
        return (float(nx), float(ny), float(rho))
    pts = np.stack([xs[near], ys[near]], 1).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    nx, ny = -vy, vx
    return (float(nx), float(ny), float(nx * x0 + ny * y0))


def intersect(a, b):
    A = np.array([[a[0], a[1]], [b[0], b[1]]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, np.array([a[2], b[2]]))


def _dedupe(lines, key, tol=15.0):
    """Keep the first line at each position (lines are already sorted by support)."""
    kept = []
    for L in lines:
        if all(abs(key(L) - key(k)) > tol for k in kept):
            kept.append(L)
    return kept


def fit_score(mask, H):
    """Share of template line points (mapped into the image) that land on white pixels."""
    pts = C.transform(C.sample_points(), np.linalg.inv(H))
    h, w = mask.shape
    inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    if not inside.any():
        return 0.0
    near = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    p = np.round(pts[inside]).astype(int)
    return float((near[p[:, 1], p[:, 0]] > 0).mean())


def detect_court(img):
    """Full pipeline. Returns H (image px -> court metres), the 4 image corners,
    and 'stage' = where it stopped if it failed."""
    out = {"ok": False, "stage": "floor"}
    mask = line_mask(img)
    if mask is None:
        return out
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    xs, ys = xs.astype(np.float64), ys.astype(np.float64)
    lines = hough_lines(mask)
    out.update(mask=mask, hough=lines, stage="lines")

    horiz, cross = [], []
    for rho, th in lines:
        L = refine(xs, ys, rho, th)
        support = int((np.abs(xs * L[0] + ys * L[1] - L[2]) < 1.5).sum())   # white pixels ON the line
        (horiz if abs(th - np.pi / 2) < np.deg2rad(25) else cross).append((support, L))

    def by_support(pairs):
        return [L for _, L in sorted(pairs, key=lambda p: -p[0])]

    def ypos(L):      # y where the line crosses the centre column
        return (L[2] - L[0] * w / 2) / L[1]

    horiz = _dedupe([L for L in by_support(horiz) if abs(L[1]) > 1e-6], ypos)
    if len(horiz) < 2:
        out["stage"] = "touchlines"
        return out
    near_t, far_t = sorted(horiz[:2], key=ypos, reverse=True)     # the 2 longest = the touchlines
    y_mid = (ypos(near_t) + ypos(far_t)) / 2

    def xpos(L):      # x where the line crosses the middle row
        return (L[2] - L[1] * y_mid) / L[0]

    cross = _dedupe([L for L in by_support(cross) if abs(L[0]) > 1e-6], xpos)
    if len(cross) < 2:
        out["stage"] = "goal lines"
        return out
    main = sorted(cross[:3], key=xpos)                             # the 3 longest = goal lines (+ halfway)
    left_g, right_g = main[0], main[-1]

    corners = [intersect(near_t, left_g), intersect(near_t, right_g),
               intersect(far_t, right_g), intersect(far_t, left_g)]
    if any(c is None for c in corners):
        out["stage"] = "corners"
        return out
    src = np.float32(corners)
    H = cv2.getPerspectiveTransform(src, C.CORNERS)

    halfway = False
    for L in cross:                                                # template check for the halfway line
        if L is left_g or L is right_g:
            continue
        p1, p2 = intersect(near_t, L), intersect(far_t, L)
        if p1 is None or p2 is None:
            continue
        m = C.transform([p1, p2], H)
        if np.all(np.abs(m[:, 0] - C.LENGTH / 2) < 2.0):
            src6 = np.vstack([src, [p1, p2]]).astype(np.float32)
            dst6 = np.vstack([C.CORNERS, [[C.LENGTH / 2, 0], [C.LENGTH / 2, C.WIDTH]]]).astype(np.float32)
            H, _ = cv2.findHomography(src6, dst6, 0)               # least squares on 6 points
            halfway = True
            break
            
    score = fit_score(mask, H)
    out.update(ok=score >= MIN_FIT, stage="done" if score >= MIN_FIT else "low template fit",
               H=H, corners=src, halfway=halfway, score=score,
               lines={"near": near_t, "far": far_t, "left": left_g, "right": right_g})
    return out


def top_down(img, H):
    """Warp the photo onto the tactical diagram grid (template drawn in magenta to check)."""
    w, h = C.diagram_size()
    view = cv2.warpPerspective(img, C.diagram_matrix() @ H, (w, h))
    return C.draw(view, C.diagram_matrix(), (255, 0, 255), 1)


def to_court(H, pts_px):
    """Image pixels (e.g. clicked foot points) -> court metres."""
    return C.transform(pts_px, H)


def tactical(positions_m, teams=None):
    img = C.blank_diagram()
    colours = {"A": (40, 40, 200), "B": (30, 200, 235)}
    for i, (u, v) in enumerate(C.transform(positions_m, C.diagram_matrix())):
        col = colours.get(teams[i] if teams else None, (255, 255, 255))
        cv2.circle(img, (int(u), int(v)), 8, col, -1)
        cv2.circle(img, (int(u), int(v)), 8, (0, 0, 0), 1)
    return img


def annotate(img, res):
    out = img.copy()
    if not res.get("ok"):
        cv2.putText(out, f"court not found ({res.get('stage')})", (20, 40), FONT, 1.0, (0, 0, 255), 2)
        return out
    C.draw(out, np.linalg.inv(res["H"]), (255, 0, 255), 2)
    for c in res["corners"]:
        cv2.circle(out, (int(c[0]), int(c[1])), 7, (0, 255, 255), -1)
    cv2.putText(out, f"template fit {100 * res['score']:.0f}%", (20, 40), FONT, 1.0, (255, 255, 255), 2)
    return out
