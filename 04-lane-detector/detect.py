"""Run the lane detector on a video: writes an annotated video + a per-frame CSV."""
import argparse
import csv
from pathlib import Path

import cv2

from src.lanes import LaneDetector, draw, WARN_M


def main():
    p = argparse.ArgumentParser(description="Ring-road lane detector")
    p.add_argument("--input", required=True, help="video file (e.g. .mp4)")
    p.add_argument("--out", default="results/run")
    p.add_argument("--no-smooth", action="store_true", help="turn temporal smoothing off")
    a = p.parse_args()

    cap = cv2.VideoCapture(a.input)
    if not cap.isOpened():
        p.error(f"cannot open {a.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 15
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.input).stem
    writer, rows = None, []
    det = LaneDetector(smooth=not a.no_smooth)

    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = det.update(frame)
        vis = draw(frame, res)
        if writer is None:
            h, w = vis.shape[:2]
            writer = cv2.VideoWriter(str(out / f"{stem}_lanes.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(vis)
        off = res["offset_m"]
        rows.append({"frame": i, "left": "left" in res["lines"], "right": "right" in res["lines"],
                     "offset_m": "" if off is None else round(off, 3),
                     "warning": off is not None and abs(off) > WARN_M})
        i += 1
    cap.release()
    if writer:
        writer.release()
    if not rows:
        p.error("no frames read")

    with open(out / f"{stem}_lanes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    both = sum(r["left"] and r["right"] for r in rows)
    warns = sum(r["warning"] for r in rows)
    print(f"{i} frames | both lanes found in {both} ({100 * both / i:.0f}%) | departure warnings in {warns} frames")
    print(f"saved {out / (stem + '_lanes.mp4')} and {out / (stem + '_lanes.csv')}")


if __name__ == "__main__":
    main()
