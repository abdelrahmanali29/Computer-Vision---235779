"""Count Egyptian coins in one photo or a folder (a bank-size card must be in the photo)."""
import argparse
import csv
from pathlib import Path

import cv2

from src.coins import COINS
from src.counter import count_coins, annotate

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def main():
    p = argparse.ArgumentParser(description="Egyptian coin counter & sorter")
    p.add_argument("--input", required=True, help="image file or folder")
    p.add_argument("--out", default="results/run")
    a = p.parse_args()

    src = Path(a.input)
    paths = sorted(q for q in src.iterdir() if q.suffix.lower() in IMG_EXTS) if src.is_dir() else [src]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in paths:
        img = cv2.imread(str(path))
        res = count_coins(img) if img is not None else {"ok": False}
        if not res["ok"]:
            print(f"[FAIL] {path.name}: reference card not found")
            continue
        counts = {k: sum(c["label"] == k for c in res["coins"]) for k in list(COINS) + ["unknown"]}
        rows.append({"image": path.stem, "coins": len(res["coins"]), "total_egp": round(res["total"], 2), **counts})
        cv2.imwrite(str(out / f"{path.stem}_counted.jpg"), annotate(img, res))
        print(f"[ OK ] {path.stem}: {len(res['coins'])} coins = {res['total']:.2f} EGP  {counts}")

    if rows:
        with open(out / "counts.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved {out}/counts.csv")


if __name__ == "__main__":
    main()
