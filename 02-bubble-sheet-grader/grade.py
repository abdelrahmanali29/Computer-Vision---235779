"""Grade a folder of bubble-sheet photos, or save a blank printable template."""
import argparse
import csv
from pathlib import Path

import cv2

from src import template as T
from src.grader import grade_sheet, score, item_analysis, annotate

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description="Bubble-sheet exam grader")
    p.add_argument("--template", help="save a blank printable sheet to this path and exit")
    p.add_argument("--input", help="folder of sheet photos")
    p.add_argument("--key", help="text file with the answer key, e.g. BDACE... (20 letters)")
    p.add_argument("--out", default="results/run")
    a = p.parse_args()

    if a.template:
        cv2.imwrite(a.template, T.make_template())
        print("template saved:", a.template)
        return
    if not (a.input and a.key):
        p.error("--input and --key are required (or use --template)")

    key = Path(a.key).read_text().strip().upper()
    if len(key) != T.N_Q:
        p.error(f"the key must have {T.N_Q} letters, got {len(key)}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    scores, all_answers = [], []
    for path in sorted(Path(a.input).iterdir()):
        if path.suffix.lower() not in IMG_EXTS:
            continue
        img = cv2.imread(str(path))
        r = grade_sheet(img) if img is not None else {"ok": False}
        if not r["ok"]:
            print(f"[FAIL] {path.name}: corner markers not found")
            continue
        s, flags = score(r["answers"], key)
        all_answers.append(r["answers"])
        scores.append({"sheet": path.stem, "score": s, "out_of": T.N_Q,
                       "review_questions": " ".join(map(str, flags))})
        cv2.imwrite(str(out / f"{path.stem}_graded.jpg"), annotate(r["sheet"], r["answers"], key))
        print(f"[ OK ] {path.stem}: {s}/{T.N_Q}" + (f"   REVIEW q{flags}" if flags else ""))

    if scores:
        write_csv(out / "scores.csv", scores)
        write_csv(out / "item_analysis.csv", item_analysis(all_answers, key))
        print(f"\nGraded {len(scores)} sheets -> {out}/scores.csv, {out}/item_analysis.csv")


if __name__ == "__main__":
    main()
