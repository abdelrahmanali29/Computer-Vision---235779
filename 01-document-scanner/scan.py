"""Scan one photo or a whole folder from the command line."""
import argparse
import csv
from pathlib import Path

import cv2

from src.scanner import scan, RATIOS
from src.utils import load_images, draw_quad, save_pdf


def main():
    p = argparse.ArgumentParser(description="Automatic Document & ID Scanner")
    p.add_argument("--input", required=True, help="image file or folder")
    p.add_argument("--out", default="results/run")
    p.add_argument("--method", choices=["auto", "contour", "hough"], default="auto")
    p.add_argument("--ratio", choices=list(RATIOS), default=None, help="force a4 / id shape")
    p.add_argument("--pdf", default=None, help="also save all scans into this PDF")
    p.add_argument("--searchable", action="store_true", help="add OCR text layer (Tesseract)")
    args = p.parse_args()

    src = Path(args.input)
    items = load_images(src) if src.is_dir() else [(src.stem, cv2.imread(str(src)))]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, scans = [], []
    for name, img in items:
        if img is None:
            print(f"[SKIP] {name}: cannot read")
            continue
        r = scan(img, method=args.method, ratio=RATIOS.get(args.ratio))
        rows.append({"image": name, "ok": r["ok"], "method": r["method"] or "-"})
        if not r["ok"]:
            print(f"[FAIL] {name}")
            continue
        cv2.imwrite(str(out / f"{name}_corners.jpg"), draw_quad(img, r["corners"]))
        cv2.imwrite(str(out / f"{name}_warped.jpg"), r["warped"])
        cv2.imwrite(str(out / f"{name}_scan.png"), r["binary"])
        scans.append(r["binary"])
        print(f"[ OK ] {name} ({r['method']})")

    with open(out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "ok", "method"])
        writer.writeheader()
        writer.writerows(rows)

    ok = sum(r["ok"] for r in rows)
    print(f"\nCorners found on {ok}/{len(rows)} photos "
          f"({100 * ok / max(1, len(rows)):.0f}%) with method={args.method}")
    if args.pdf and scans:
        save_pdf(scans, args.pdf, searchable=args.searchable)
        print(f"PDF saved: {args.pdf}")


if __name__ == "__main__":
    main()
