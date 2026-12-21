"""Stitch a folder of overlapping photos (any order) into one panorama."""
import argparse
from pathlib import Path

import cv2

from src.stitch import stitch

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def main():
    p = argparse.ArgumentParser(description="Panorama stitcher")
    p.add_argument("--input", required=True, help="folder with 2+ overlapping photos (any order)")
    p.add_argument("--out", default="results/run")
    p.add_argument("--method", choices=["sift", "orb"], default="sift")
    p.add_argument("--blend", choices=["multiband", "feather", "none"], default="multiband")
    a = p.parse_args()

    paths = sorted(q for q in Path(a.input).iterdir() if q.suffix.lower() in IMG_EXTS)
    imgs = [cv2.imread(str(q)) for q in paths]
    if len(imgs) < 2 or any(im is None for im in imgs):
        p.error("need at least 2 readable images")

    res = stitch(imgs, method=a.method, blend_mode=a.blend)
    if not res["ok"]:
        print("FAILED:", res["reason"])
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"panorama_{a.method}_{a.blend}.jpg"
    cv2.imwrite(str(out / name), res["pano"], [cv2.IMWRITE_JPEG_QUALITY, 90])

    print("order found:", " -> ".join(paths[i].name for i in res["order"]))
    for (i, j), v in res["info"].items():
        print(f"  {paths[i].name} ~ {paths[j].name}: {v['matches']} matches, {v['inliers']} inliers")
    left_out = [paths[i].name for i in range(len(paths)) if i not in res["order"]]
    if left_out:
        print("not connected (left out):", left_out)
    h, w = res["pano"].shape[:2]
    print(f"panorama {w}x{h} px | detect {res['t_detect']:.2f}s, match {res['t_match']:.2f}s, "
          f"warp+blend {res['t_warp_blend']:.2f}s -> {out / name}")


if __name__ == "__main__":
    main()
