# 06 · Landmark & Campus Panorama Stitcher

Stitches overlapping photos — given in **any order** — into one panorama: SIFT features, Lowe's
ratio test, RANSAC homographies, automatic ordering from the pairwise matches, inverse warping onto
one canvas, and **multi-band (Laplacian pyramid) blending**. The matcher is evaluated the way
Lecture 5 asks: a ratio-test ablation, ROC curves and AUC for SIFT vs ORB.

**Why:** every box of the pipeline is a course tool (Lectures 3, 5, 6) — this project shows they
chain into a working, measurable system.

![demo](results/demo.gif)

## Result
**XX**

## How to run
```bash
git clone https://github.com/abdelrahmanali29/Computer-Vision---235779
cd Computer-Vision---235779/06-panorama-stitcher
pip install -r requirements.txt
python panorama.py --input data/samples/campus --out results/run
python panorama.py --input data/samples/campus --method orb --blend feather --out results/run
```
Full walkthrough: `notebook.ipynb` (Google Colab).

## Pipeline (design answer)
**(a) Stages**
1. SIFT keypoints + 128-D descriptors (ORB 256-bit as the fast alternative)
2. Brute-force kNN (k = 2; L2 for SIFT, Hamming for ORB) → Lowe ratio test 0.75
3. RANSAC homography per pair (reprojection threshold 3 px); a pair overlaps if ≥ 25 inliers and ≥ 30 % inlier rate
4. Order (stretch): start at an end image (fewest overlapping partners), step to the neighbour with most inliers
5. Chain homographies to the middle image → canvas from the warped corners → inverse warping (`warpPerspective`)
6. Blending: multi-band (5-level Laplacian pyramids, seam mask blurred per level); feather and hard seam for comparison

**(b) Why each stage**
1. SIFT is invariant to rotation, scale and brightness, so the same point gets the same fingerprint in every photo (Lecture 5).
2. A match is trusted only if it is a "lonely winner"; the ratio test removes most false matches (Lecture 5).
3. A rotating camera gives exactly one homography per pair; RANSAC lets the correct matches outvote the wrong ones (Lecture 6).
4. Neighbouring photos share the most matches, so the inlier counts reveal the order without any file names.
5. Mapping into the middle image keeps the perspective stretch smallest; inverse warping leaves no holes.
6. Low frequencies (exposure) are blended over a wide zone, fine detail over a narrow one, so seams vanish without ghosting (Lecture 3).

**(c) Failure + fix**
- *Failure:* XX
- *Fix:* XX

## Catalog brief → what was done
| Brief item | Done |
|---|---|
| SIFT/ORB detection + matching → ratio test | ✅ `detect`, `knn_pairs`, `ratio_filter` |
| RANSAC homography → inverse warping | ✅ `fit_homography`, `to_reference`, `warp_all` |
| Multi-band or feather blending across 3+ images | ✅ both (+ hard seam), seam-visibility measured |
| Photo series with ~40 % overlap | ✅ 3 series (see *Data*) |
| Stretch: N-image stitching with automatic pairwise-order detection | ✅ shuffled input, `find_order` |
| Lecture 5: ratio-test ablation, ROC / AUC, SIFT vs ORB timing | ✅ see *Result* |

## Data
The photo series are **generated** (`src/scene.py`): a procedural 360° scene (buildings with windows
and signs, trees, clouds, textured ground) is viewed by a camera that **only rotates**, with a slightly
different exposure, vignetting and noise per photo. For pure rotation every pair of photos is related by
H = K·Cⱼᵀ·Cᵢ·K⁻¹, so the true homographies are known and stitch accuracy is measured in pixels.
Series: **campus** (3 photos, ~41 % overlap), **facade** (3 photos of repeated windows — the hard case for
matching), **sweep** (5 photos for N-image stitching). Real photos (turn in place, ~40 % overlap) run
with the same command.

## Files
| File | Role |
|---|---|
| `src/stitch.py` | features, matching, RANSAC, ordering, warping, blending, ROC |
| `src/scene.py` | rotating-camera photo series with true homographies |
| `panorama.py` | command-line stitcher |
| `notebook.ipynb` | Colab walkthrough, evaluation, ablations |

## What I learned
XX

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
