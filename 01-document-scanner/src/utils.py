"""Helpers: loading, display, overlays, demo GIF, (searchable) PDF, ID redaction."""
import io
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# Areas to hide on the rectified MSA student card (fractions of width/height:
# x0, y0, x1, y1). Measured on the real card layout. Adjust if a box misses.
MSA_ID_BOXES = [
    (0.03, 0.31, 0.40, 0.48),   # name (2 lines)
    (0.03, 0.48, 0.36, 0.58),   # ID number
    (0.69, 0.31, 0.95, 0.83),   # face photo
    (0.19, 0.79, 0.55, 0.95),   # barcode
]


def load_images(folder):
    """Return [(name, BGR image)] sorted by file name."""
    out = []
    for p in sorted(Path(folder).iterdir()):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        img = cv2.imread(str(p))
        if img is None:
            print(f"skip (unreadable): {p.name}")
            continue
        out.append((p.stem, img))
    return out


def to_rgb(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)     # OpenCV is BGR (Lecture 1)


def show(images, titles=None, cols=4, size=4):
    if not images:
        print("(nothing to show)")
        return
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, size * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for i, img in enumerate(images):
        axes[i].imshow(to_rgb(img))
        if titles:
            axes[i].set_title(titles[i], fontsize=10)
    plt.tight_layout()
    plt.show()


def draw_quad(img, corners, color=(0, 255, 0)):
    out = img.copy()
    t = max(2, img.shape[1] // 300)
    cv2.polylines(out, [corners.astype(np.int32).reshape(-1, 1, 2)], True, color, t)
    for (x, y), label in zip(corners.astype(int), ["TL", "TR", "BR", "BL"]):
        cv2.circle(out, (int(x), int(y)), 3 * t, (0, 0, 255), -1)
        cv2.putText(out, label, (int(x) + 5, int(y) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, (0, 0, 255), t)
    return out


def draw_lines(img, lines, color=(255, 0, 0)):
    """Draw (rho, theta) Hough lines across the whole image."""
    out = img.copy()
    L = 2 * max(img.shape[:2])
    for rho, theta in lines:
        a, b = np.cos(theta), np.sin(theta)
        x0, y0 = a * rho, b * rho
        cv2.line(out, (int(x0 - L * b), int(y0 + L * a)),
                 (int(x0 + L * b), int(y0 - L * a)), color, 2)
    return out


def letterbox(img, size=(640, 480)):
    """Fit any image into a fixed-size white canvas (RGB) — GIF frames must match."""
    W, H = size
    img = to_rgb(img)
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    nw, nh = int(w * s), int(h * s)
    canvas = np.full((H, W, 3), 255, np.uint8)
    y0, x0 = (H - nh) // 2, (W - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas


def make_gif(frames, path, ms=900, size=(640, 480)):
    pil = [Image.fromarray(letterbox(f, size)) for f in frames]
    pil[0].save(path, save_all=True, append_images=pil[1:], duration=ms, loop=0)


def save_pdf(images, path, searchable=False, lang="eng"):
    """All scans -> one PDF. searchable=True adds an OCR text layer (Tesseract)."""
    pages = [Image.fromarray(to_rgb(im)) for im in images]
    if not searchable:
        pages[0].save(path, save_all=True, append_images=pages[1:])
        return
    import pytesseract
    from pypdf import PdfReader, PdfWriter
    writer = PdfWriter()
    for page in pages:
        pdf_bytes = pytesseract.image_to_pdf_or_hocr(page, extension="pdf", lang=lang)
        writer.append(PdfReader(io.BytesIO(pdf_bytes)))
    with open(path, "wb") as f:
        writer.write(f)


def redact(img, boxes, value=128):
    """Cover each fractional box with solid grey (no personal data in the repo)."""
    out = img.copy()
    h, w = out.shape[:2]
    for x0, y0, x1, y1 in boxes:
        out[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = value
    return out
