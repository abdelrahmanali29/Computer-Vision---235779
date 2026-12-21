"""Rectify + clean photos of ID cards / luggage tags; optionally OCR them."""
import argparse
from pathlib import Path

import cv2

from src.pipeline import process, ocr

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def main():
    p = argparse.ArgumentParser(description="ID & luggage-tag rectifier")
    p.add_argument("--input", required=True, help="image file or folder")
    p.add_argument("--out", default="results/run")
    p.add_argument("--ocr", action="store_true", help="run Tesseract on the cleaned card (needs tesseract-ocr)")
    a = p.parse_args()

    src = Path(a.input)
    paths = sorted(q for q in src.iterdir() if q.suffix.lower() in IMG_EXTS) if src.is_dir() else [src]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in paths:
        img = cv2.imread(str(path))
        res = process(img) if img is not None else {"ok": False}
        if not res["ok"]:
            print(f"[FAIL] {path.name}: card not found")
            continue
        _, flat, _, clean, binary = res["stages"]
        cv2.imwrite(str(out / f"{path.stem}_flat.jpg"), flat, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(out / f"{path.stem}_clean.jpg"), clean, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(out / f"{path.stem}_binary.png"), binary)
        print(f"[ OK ] {path.stem}")
        if a.ocr:
            text = ocr(binary)
            (out / f"{path.stem}.txt").write_text(text)
            for line in text.strip().splitlines():
                print("       |", line)


if __name__ == "__main__":
    main()
