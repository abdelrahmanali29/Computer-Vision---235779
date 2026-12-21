"""Merge an exposure bracket into an HDR radiance map (.hdr) + a tone-mapped JPEG."""
import argparse
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from src.hdr import calibrate, merge, reinhard, mertens, luminance

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def load(folder):
    paths = sorted(q for q in Path(folder).iterdir() if q.suffix.lower() in IMG_EXTS)
    return paths, [cv2.imread(str(q)) for q in paths]


def main():
    p = argparse.ArgumentParser(description="Multi-exposure HDR fusion")
    p.add_argument("--input", required=True, help="folder with the bracket (file names sorted = darkest to brightest)")
    p.add_argument("--times", required=True, help='exposure times in the same order, e.g. "1/16,1/4,1,4,16"')
    p.add_argument("--calib", default=None,
                   help="folder with a STATIC bracket from the same camera (same times) to calibrate the "
                        "camera curve; recommended when something moves in --input")
    p.add_argument("--deghost", action="store_true", help="drop moving pixels from non-reference exposures")
    p.add_argument("--out", default="results/run")
    a = p.parse_args()

    times = np.float32([float(Fraction(s.strip())) for s in a.times.split(",")])
    paths, imgs = load(a.input)
    if len(paths) != len(times):
        p.error(f"{len(paths)} images but {len(times)} exposure times")
    calib_imgs = load(a.calib)[1] if a.calib else imgs
    if len(calib_imgs) != len(times):
        p.error("--calib bracket must have the same number of exposures")

    lut = calibrate(calib_imgs, times)
    E, motion = merge(imgs, times, lut, deghost=a.deghost)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "radiance.hdr"), E)
    cv2.imwrite(str(out / "tonemapped_reinhard.jpg"), reinhard(E), [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(out / "fused_mertens.jpg"), mertens(imgs), [cv2.IMWRITE_JPEG_QUALITY, 92])

    L = luminance(E)
    lo, hi = np.percentile(L, 0.1), np.percentile(L, 99.9)
    dr = hi / max(lo, 1e-9)
    print(f"{len(imgs)} exposures: {', '.join(q.name for q in paths)}"
          + (f" | camera curve from {a.calib}" if a.calib else " | camera curve from the bracket itself"))
    print(f"merged dynamic range (0.1-99.9 %): {dr:,.0f} : 1 (~{np.log2(dr):.1f} stops)"
          + (f" | moving pixels removed: {100 * motion.mean():.1f}%" if a.deghost else ""))
    print(f"saved {out}/radiance.hdr, tonemapped_reinhard.jpg, fused_mertens.jpg")


if __name__ == "__main__":
    main()
