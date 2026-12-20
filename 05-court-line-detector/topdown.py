"""Court photo(s) -> template overlay + top-down view. Optional clicked foot points
(--points "x,y;x,y") are projected to court metres and drawn on a tactical diagram."""
import argparse
import csv
from pathlib import Path

import cv2

from src.detector import detect_court, annotate, top_down, to_court, tactical

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def main():
    p = argparse.ArgumentParser(description="Sports court line detector & top-down view")
    p.add_argument("--input", required=True, help="image file or folder")
    p.add_argument("--points", default=None, help='foot points in pixels, e.g. "640,500;300,420" (single image)')
    p.add_argument("--out", default="results/run")
    a = p.parse_args()

    src = Path(a.input)
    paths = sorted(q for q in src.iterdir() if q.suffix.lower() in IMG_EXTS) if src.is_dir() else [src]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    for path in paths:
        img = cv2.imread(str(path))
        res = detect_court(img) if img is not None else {"ok": False}
        if not res["ok"]:
            print(f"[FAIL] {path.name}: court lines not found")
            continue
        cv2.imwrite(str(out / f"{path.stem}_overlay.jpg"), annotate(img, res))
        cv2.imwrite(str(out / f"{path.stem}_topdown.jpg"), top_down(img, res["H"]))
        print(f"[ OK ] {path.stem}: template fit {100 * res['score']:.0f}%, halfway used: {res['halfway']}")

        if a.points and len(paths) == 1:
            pts = [[float(v) for v in xy.split(",")] for xy in a.points.split(";")]
            pos = to_court(res["H"], pts)
            cv2.imwrite(str(out / f"{path.stem}_tactical.jpg"), tactical(pos))
            with open(out / f"{path.stem}_positions.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["u_px", "v_px", "X_m", "Y_m"])
                for (u, v), (X, Y) in zip(pts, pos):
                    w.writerow([u, v, round(X, 2), round(Y, 2)])
                    print(f"   ({u:.0f}, {v:.0f}) px -> X = {X:.2f} m, Y = {Y:.2f} m")


if __name__ == "__main__":
    main()
