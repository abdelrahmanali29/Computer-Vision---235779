"""Panorama stitcher (CSE381 Project 6).

images -> SIFT (or ORB) features -> knn matching + Lowe ratio test -> RANSAC homography
-> automatic order from pairwise inliers -> chain homographies to the middle image
-> inverse warping onto one canvas -> blending: none / feather / multi-band (Laplacian pyramids)
"""
import time

import cv2
import numpy as np

RATIO = 0.75          # Lowe's ratio test
MIN_INLIERS = 25      # a pair counts as overlapping only with this many RANSAC inliers...
MIN_INLIER_RATE = 0.3 # ...and at least this share of its matches agreeing with H


def detect(img, method="sift", n=4000):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    det = cv2.SIFT_create(nfeatures=n) if method == "sift" else cv2.ORB_create(nfeatures=n)
    return det.detectAndCompute(gray, None)


def knn_pairs(d1, d2, method="sift"):
    """Best + second-best neighbour for every descriptor. ORB needs Hamming (L2 = silent bug)."""
    norm = cv2.NORM_L2 if method == "sift" else cv2.NORM_HAMMING
    return [p for p in cv2.BFMatcher(norm).knnMatch(d1, d2, k=2) if len(p) == 2]


def ratio_filter(pairs, ratio=RATIO):
    if ratio is None:                                   # ablation: plain nearest neighbour
        return [m for m, _ in pairs]
    return [m for m, n in pairs if m.distance < ratio * n.distance]


def fit_homography(k1, k2, matches, thresh=3.0):
    if len(matches) < 4:
        return None, np.zeros(len(matches), bool)
    src = np.float32([k1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, thresh)
    if H is None:
        return None, np.zeros(len(matches), bool)
    return H, mask.ravel().astype(bool)


def pairwise(imgs, method="sift", ratio=RATIO):
    """Match every pair; keep the pairs that really overlap."""
    t0 = time.perf_counter()
    feats = [detect(im, method) for im in imgs]
    t1 = time.perf_counter()
    n = len(imgs)
    inl, Hs, info = np.zeros((n, n), int), {}, {}
    for i in range(n):
        for j in range(i + 1, n):
            (k1, d1), (k2, d2) = feats[i], feats[j]
            if d1 is None or d2 is None or len(k1) < 4 or len(k2) < 4:
                continue
            good = ratio_filter(knn_pairs(d1, d2, method), ratio)
            H, mask = fit_homography(k1, k2, good)
            info[(i, j)] = {"matches": len(good), "inliers": int(mask.sum())}
            if H is not None and mask.sum() >= MIN_INLIERS and mask.mean() >= MIN_INLIER_RATE:
                inl[i, j] = inl[j, i] = int(mask.sum())
                Hs[(i, j)], Hs[(j, i)] = H, np.linalg.inv(H)
    t2 = time.perf_counter()
    return {"feats": feats, "inliers": inl, "H": Hs, "info": info,
            "t_detect": t1 - t0, "t_match": t2 - t1}


def find_order(inl):
    """Stretch goal: start at an end image (fewest overlapping partners), then always step
    to the unvisited image that shares the most inliers."""
    n = len(inl)
    deg = (inl > 0).sum(1)
    nodes = [i for i in range(n) if deg[i] > 0]
    if not nodes:
        return []
    order = [min(nodes, key=lambda i: (deg[i], inl[i].sum()))]
    while True:
        cand = [j for j in range(n) if j not in order and inl[order[-1], j] > 0]
        if not cand:
            return order
        order.append(max(cand, key=lambda j: inl[order[-1], j]))


def to_reference(order, Hs):
    """Chain pairwise homographies so every image maps into the middle image."""
    ref = order[len(order) // 2]
    Hr, pos = {ref: np.eye(3)}, order.index(ref)
    for k in range(pos + 1, len(order)):
        a, b = order[k - 1], order[k]
        Hr[b] = Hr[a] @ Hs[(b, a)]
    for k in range(pos - 1, -1, -1):
        a, b = order[k + 1], order[k]
        Hr[b] = Hr[a] @ Hs[(b, a)]
    return ref, Hr


def canvas_for(imgs, Hr):
    corners = []
    for i, H in Hr.items():
        h, w = imgs[i].shape[:2]
        c = np.float64([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        corners.append(cv2.perspectiveTransform(c, H).reshape(-1, 2))
    allc = np.vstack(corners)
    x0, y0 = np.floor(allc.min(0))
    x1, y1 = np.ceil(allc.max(0))
    T = np.float64([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]])
    return T, (int(x1 - x0), int(y1 - y0))


def warp_all(imgs, Hr, T, size):
    """Inverse warping: warpPerspective looks up every canvas pixel in the source image."""
    warped, masks = {}, {}
    for i, H in Hr.items():
        M = T @ H
        warped[i] = cv2.warpPerspective(imgs[i], M, size)
        masks[i] = cv2.warpPerspective(np.full(imgs[i].shape[:2], 255, np.uint8), M, size,
                                       flags=cv2.INTER_NEAREST)
    return warped, masks


def _dists(masks):
    ids = list(masks)
    return ids, np.stack([cv2.distanceTransform((masks[i] > 0).astype(np.uint8), cv2.DIST_L2, 3) for i in ids])


def gaussian_pyr(img, levels):
    g = [img]
    for _ in range(levels - 1):
        g.append(cv2.pyrDown(g[-1]))
    return g


def laplacian_pyr(img, levels):
    g = gaussian_pyr(img, levels)
    return [g[k] - cv2.pyrUp(g[k + 1], dstsize=(g[k].shape[1], g[k].shape[0])) for k in range(levels - 1)] + [g[-1]]


def collapse(lp):
    img = lp[-1]
    for lev in reversed(lp[:-1]):
        img = cv2.pyrUp(img, dstsize=(lev.shape[1], lev.shape[0])) + lev
    return img


def blend(warped, masks, mode="multiband", levels=5):
    """none: hard seam (each pixel from the image whose centre is nearest)
    feather: weights = distance to the image border
    multiband: Burt & Adelson - blend each Laplacian level with the seam mask blurred to that scale"""
    ids, dist = _dists(masks)
    valid, lab = dist.max(0) > 0, dist.argmax(0)
    if mode == "none":
        out = np.zeros_like(warped[ids[0]])
        for k, i in enumerate(ids):
            sel = valid & (lab == k)
            out[sel] = warped[i][sel]
        return out
    if mode == "feather":
        w = dist / np.maximum(dist.sum(0), 1e-6)
        out = np.zeros(warped[ids[0]].shape, np.float32)
        for k, i in enumerate(ids):
            out += warped[i].astype(np.float32) * w[k][..., None]
        return np.clip(out, 0, 255).astype(np.uint8)
    acc, wsum = None, None
    for k, i in enumerate(ids):
        gp = gaussian_pyr((valid & (lab == k)).astype(np.float32), levels)
        lp = laplacian_pyr(warped[i].astype(np.float32), levels)
        c = [lev * g[..., None] for lev, g in zip(lp, gp)]
        acc = c if acc is None else [a + b for a, b in zip(acc, c)]
        wsum = gp if wsum is None else [a + b for a, b in zip(wsum, gp)]
    out = collapse([a / np.maximum(s, 1e-6)[..., None] for a, s in zip(acc, wsum)])
    out[~valid] = 0
    return np.clip(out, 0, 255).astype(np.uint8)


def seam_step(pano, masks):
    """Mean brightness jump across the seams (lower = less visible). Also returns the
    mean jump between neighbouring pixels elsewhere, as a reference level."""
    _, dist = _dists(masks)
    valid, lab = dist.max(0) > 0, dist.argmax(0)
    g = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY).astype(np.float32)
    diff = np.abs(g[:, 1:] - g[:, :-1])
    both = valid[:, :-1] & valid[:, 1:]
    seam = both & (lab[:, :-1] != lab[:, 1:])
    return float(diff[seam].mean()) if seam.any() else 0.0, float(diff[both & ~seam].mean())


def stitch(imgs, method="sift", blend_mode="multiband", ratio=RATIO):
    pw = pairwise(imgs, method, ratio)
    order = find_order(pw["inliers"])
    if len(order) < 2:
        return {"ok": False, "reason": "no overlapping pair", **pw}
    ref, Hr = to_reference(order, pw["H"])
    T, size = canvas_for(imgs, Hr)
    if size[0] * size[1] > 40e6:
        return {"ok": False, "reason": f"canvas {size} too large (bad homography)", **pw}
    t0 = time.perf_counter()
    warped, masks = warp_all(imgs, Hr, T, size)
    pano = blend(warped, masks, blend_mode)
    return {"ok": True, "pano": pano, "order": order, "ref": ref, "Hr": Hr, "T": T,
            "warped": warped, "masks": masks, "t_warp_blend": time.perf_counter() - t0, **pw}


def ratio_roc(k1, d1, k2, d2, H_true, method="sift", tol=3.0):
    """Lecture 5: sweep the ratio threshold; a match is correct if the true homography maps
    its point within `tol` px of the matched point. Returns TPR/FPR curve and AUC."""
    pairs = knn_pairs(d1, d2, method)
    r = np.array([m.distance / max(n.distance, 1e-6) for m, n in pairs])
    p1 = np.float64([k1[m.queryIdx].pt for m, _ in pairs]).reshape(-1, 1, 2)
    p2 = np.float64([k2[m.trainIdx].pt for m, _ in pairs])
    proj = cv2.perspectiveTransform(p1, np.asarray(H_true, np.float64)).reshape(-1, 2)
    correct = np.linalg.norm(proj - p2, axis=1) < tol
    ts = np.linspace(0, 1, 101)
    tpr = np.array([(correct & (r < t)).sum() / max(correct.sum(), 1) for t in ts])
    fpr = np.array([(~correct & (r < t)).sum() / max((~correct).sum(), 1) for t in ts])
    return {"ratio": r, "correct": correct, "t": ts, "tpr": tpr, "fpr": fpr,
            "auc": float(np.trapezoid(tpr, fpr))}


def reproj_error(H_est, H_true, w, h, step=40):
    """Mean distance (px) between where the estimated and the true homography send a grid of points."""
    xs, ys = np.meshgrid(np.arange(0, w, step), np.arange(0, h, step))
    p = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float64).reshape(-1, 1, 2)
    a = cv2.perspectiveTransform(p, np.asarray(H_est, np.float64))
    b = cv2.perspectiveTransform(p, np.asarray(H_true, np.float64))
    return float(np.linalg.norm(a - b, axis=2).mean())
