"""Fruit & produce sizer - command line.

  python size.py calibrate --images data/samples/calib --out results/calib.json
  python size.py measure --calib results/calib.json --input data/samples --out results/run --grade
"""
import argparse
import csv
import glob
import os

import cv2
import numpy as np

from src import calib
from src.sizer import analyse, annotate

EXT = (".jpg", ".jpeg", ".png")


def images_in(folder):
    return sorted(p for p in glob.glob(os.path.join(folder, "*")) if p.lower().endswith(EXT))


def cmd_calibrate(a):
    paths = images_in(a.images)
    imgs = [(os.path.basename(p), cv2.imread(p)) for p in paths]
    cal = calib.calibrate(imgs, tuple(a.pattern), a.square)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    calib.save(cal, a.out)
    K = cal["K"]
    print(f"[ OK ] {len(cal['used'])}/{len(paths)} chessboards found, RMS reprojection error {cal['rms']:.3f} px")
    print(f"       fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} cx={K[0, 2]:.1f} cy={K[1, 2]:.1f} "
          f"dist={np.round(cal['dist'], 4).tolist()} -> {a.out}")


def cmd_measure(a):
    K, dist, _ = calib.load(a.calib)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for p in images_in(a.input):
        name = os.path.splitext(os.path.basename(p))[0]
        img = cv2.imread(p)
        pose, items = analyse(img, K, dist)
        if pose is None:
            print(f"[SKIP] {name}: reference card not found")
            continue
        cv2.imwrite(os.path.join(a.out, name + "_sized.jpg"), annotate(img, pose, items, a.grade))
        for i, it in enumerate(items, 1):
            rows.append([name, i, round(it["length_mm"], 1), round(it["width_mm"], 1), it["grade"] or ""])
        sizes = ", ".join(f'{it["length_mm"]:.0f}x{it["width_mm"]:.0f}' for it in items)
        print(f"[ OK ] {name}: {len(items)} items (mm): {sizes}")
    with open(os.path.join(a.out, "sizes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "item", "length_mm", "width_mm", "colour_grade"])
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Measure produce in mm from one calibrated photo.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="one-time camera calibration from chessboard photos")
    c.add_argument("--images", required=True)
    c.add_argument("--out", default="results/calib.json")
    c.add_argument("--pattern", type=int, nargs=2, default=[9, 6], help="inner corners")
    c.add_argument("--square", type=float, default=25.0, help="square size in mm")
    m = sub.add_parser("measure", help="measure produce next to the reference card")
    m.add_argument("--calib", required=True)
    m.add_argument("--input", required=True)
    m.add_argument("--out", default="results/run")
    m.add_argument("--grade", action="store_true", help="also print the colour (ripeness) grade")
    a = ap.parse_args()
    cmd_calibrate(a) if a.cmd == "calibrate" else cmd_measure(a)


if __name__ == "__main__":
    main()
