"""Multi-exposure HDR (CSE381 Project 7).

bracket -> linearize (inverse camera curve: gamma guess or Debevec calibration)
-> weighted merge of radiance estimates (lin / t) -> optional ghost removal
-> tone-map (global Reinhard) -> 8-bit.  Lecture 6: codes are NOT proportional to light.
"""
import cv2
import numpy as np


def hat(z):
    """Weight per code: trust mid-tones, distrust near 0 (noise) and 255 (clipping)."""
    z = z.astype(np.float32)
    return np.minimum(z, 255 - z) / 127.5


def lut_codes():
    """The trap: treat codes as if they were light."""
    return (np.arange(256) / 255.0).astype(np.float32)


def lut_gamma(gamma=2.2):
    """Assume a pure gamma curve and undo it."""
    return ((np.arange(256) / 255.0) ** gamma).astype(np.float32)


def calibrate(imgs, times):
    """Debevec & Malik: recover the camera's own response curve from a STATIC bracket.
    Each colour channel's curve is only known up to a scale, so the three are aligned at
    mid-grey (code 128) - otherwise bright areas get a colour cast."""
    resp = cv2.createCalibrateDebevec().process(list(imgs), np.float32(times)).reshape(256, 3)
    resp = resp / resp[128] * resp[128].mean()
    return resp.astype(np.float32)


def to_linear(img, lut):
    if lut.ndim == 1:
        return lut[img]
    return np.stack([lut[img[..., c], c] for c in range(3)], -1)


def merge(imgs, times, lut, deghost=False, ref=None, thresh=0.5):
    """Radiance = weighted mean over exposures of linear(code) / t.
    Ghost removal (stretch): where an exposure and the reference are both well exposed but
    disagree by more than e^thresh (~1.65x), that exposure gets no weight there."""
    n = len(imgs)
    ref = n // 2 if ref is None else ref
    lins = [to_linear(im, lut) / t for im, t in zip(imgs, times)]
    ws = [hat(im) + 1e-4 for im in imgs]
    motion = np.zeros(imgs[0].shape[:2], bool)
    if deghost:
        for k in range(n):
            if k == ref:
                continue
            both = (ws[k].min(-1) > 0.15) & (ws[ref].min(-1) > 0.15)
            ratio = np.abs(np.log((lins[k].mean(-1) + 1e-9) / (lins[ref].mean(-1) + 1e-9)))
            m = cv2.dilate((both & (ratio > thresh)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            ws[k][m] = 1e-6
            motion |= m
    num = sum(w * lin for w, lin in zip(ws, lins))
    return (num / sum(ws)).astype(np.float32), motion


def luminance(E):
    return 0.0722 * E[..., 0] + 0.7152 * E[..., 1] + 0.2126 * E[..., 2]          # BGR


def reinhard(E, key=0.18):
    """Global Reinhard tone curve: scale to the log-average, compress L/(1+L), sRGB-encode."""
    L = luminance(E)
    Lavg = np.exp(np.mean(np.log(L + 1e-9)))
    Lm = key / Lavg * L
    Lwhite = np.percentile(Lm, 99.5)
    Ld = Lm * (1 + Lm / Lwhite ** 2) / (1 + Lm)
    out = np.clip(E * (Ld / (L + 1e-9))[..., None], 0, 1)
    return np.clip(255 * out ** (1 / 2.2), 0, 255).astype(np.uint8)


def mertens(imgs):
    """Exposure fusion (Mertens): blends the 8-bit images directly, no radiance map."""
    f = cv2.createMergeMertens().process(list(imgs))
    return np.clip(f * 255, 0, 255).astype(np.uint8)


def stops_error(E_est, E_true, valid):
    """Median |log2(estimate / truth)| in stops, after removing the unknown global scale."""
    r = np.log2((luminance(E_est) + 1e-9) / (luminance(E_true) + 1e-9))[valid]
    return float(np.median(np.abs(r - np.median(r))))


def clipped_pct(img8):
    g = cv2.cvtColor(img8, cv2.COLOR_BGR2GRAY)
    return float(100 * ((g <= 5) | (g >= 250)).mean())


def detail(img8, E_true, mask):
    """How visible the true texture is in a region: correlation between the output brightness
    and the true log radiance (0 = flat/clipped, 1 = all detail kept)."""
    g = cv2.cvtColor(img8, cv2.COLOR_BGR2GRAY).astype(np.float32)[mask]
    t = np.log(luminance(E_true)[mask] + 1e-9)
    if g.std() < 1e-6 or t.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(g, t)[0, 1])
