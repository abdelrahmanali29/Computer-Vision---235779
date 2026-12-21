"""Classical baseline features: leaf mask -> colour (HSV histograms, LAB stats) + texture (LBP, GLCM)."""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
COLOUR = slice(0, 40)      # 18 hue + 8 sat + 8 value bins + LAB mean/std (6)
TEXTURE = slice(40, 58)    # 10 LBP bins + 4 GLCM properties x 2 distances


def leaf_mask(img):
    """Leaf = more saturated than the background: Otsu on saturation, keep the largest blob, fill holes."""
    s = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1], (5, 5), 0)
    _, m = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, K5)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    if cnts:
        cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    if out.sum() < 0.05 * 255 * out.size:      # mask failed -> use the whole image
        out[:] = 255
    return out


def colour_features(img, mask):
    m = mask > 0
    n = m.sum()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = np.histogram(hsv[:, :, 0][m], 18, (0, 180))[0]
    s = np.histogram(hsv[:, :, 1][m], 8, (0, 256))[0]
    v = np.histogram(hsv[:, :, 2][m], 8, (0, 256))[0]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[m].astype(np.float32)
    return np.r_[h / n, s / n, v / n, lab.mean(0) / 255, lab.std(0) / 255]


def texture_features(img, mask):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = mask > 0
    lbp = local_binary_pattern(g, 8, 1, "uniform")             # values 0..9
    h = np.histogram(lbp[m], 10, (0, 10))[0] / m.sum()
    x, y, w, hh = cv2.boundingRect(mask)
    q = (g[y:y + hh, x:x + w] // 8).astype(np.uint8)            # 32 grey levels
    glcm = graycomatrix(q, [1, 3], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True, normed=True)
    props = [graycoprops(glcm, p).mean(axis=1) for p in ("contrast", "homogeneity", "energy", "correlation")]
    return np.r_[h, np.concatenate(props)]


def features(img):
    """58 numbers per leaf photo (BGR image of any size)."""
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    mask = leaf_mask(img)
    return np.r_[colour_features(img, mask), texture_features(img, mask)].astype(np.float32)
