# 06 · Landmark & Campus Panorama Stitcher

Stitches overlapping photos — given in **any order** — into one panorama: SIFT features, Lowe's
ratio test, RANSAC homographies, automatic ordering from the pairwise matches, inverse warping onto
one canvas, and **multi-band (Laplacian pyramid) blending**. The matcher is evaluated the way
Lecture 5 asks: a ratio-test ablation, ROC curves and AUC for SIFT vs ORB.

**Why:** every box of the pipeline is a course tool (Lectures 3, 5, 6) — this project shows they
chain into a working, measurable system.

![demo](results/demo.gif)

## Result
**Shuffled 3- and 5-photo series stitched with the order found automatically · alignment error 2.56 px (campus) and 0.34 px (5-photo sweep) · SIFT ROC AUC 0.977 vs ORB 0.678 · ratio test lifts correct matches from 18 % to 75 %**

**Stitching** (input given shuffled; error = distance between where the estimated and the true homography send the same points):

| Series | Method | Order found | Photos used | Mean / max error | Panorama |
|---|---|---|---|---|---|
| campus (3, ~41 % overlap) | SIFT | ✅ | 3/3 | 2.56 / 4.19 px | 2949×1064 |
| campus | ORB | ✅ | 3/3 | 5.67 / 7.10 px | 3035×1096 |
| sweep (5) | SIFT | ✅ | 5/5 | 0.34 / 0.80 px | 3895×1377 |
| sweep | ORB | ✅ | 5/5 | 4.20 / 9.51 px | 3962×1394 |
| facade (3, repeated windows) | SIFT / ORB | — | refused | — | — |

**Ratio-test ablation** (mean over neighbouring pairs; "correct" = confirmed by the true homography within 3 px):

| Series | Method | Ratio test | Matches | Correct | Homography error |
|---|---|---|---|---|---|
| campus | SIFT | off → **on** | 506 → 114 | 18 % → **75 %** | 2.64 → 2.28 px |
| campus | ORB | off → **on** | 2179 → 209 | 11 % → **55 %** | 390 → 4.94 px |
| sweep | SIFT | off → **on** | 534 → 216 | 39 % → **90 %** | 0.29 → 0.32 px |
| facade | SIFT | off → **on** | 318 → 51 | 5 % → 18 % | 705 → 281 px |

**ROC for the ratio test** (`results/roc.png`): campus — SIFT AUC 0.977, ORB 0.678; facade — SIFT 0.841,
ORB 0.501 (no better than guessing). At 0.75: SIFT keeps 92 % of correct matches with 4 % of wrong ones.

**Speed:** ORB detects ~10× faster (0.018 s vs 0.179 s per image) but SIFT is far more accurate here.

**Blending** (campus; mean brightness jump across the seam, normal neighbouring-pixel change ≈ 1.4):
hard seam 14.5 · feather 2.35 · multi-band 2.70. Both blends hide the seam; feather averages two slightly
misaligned images in the overlap, multi-band keeps fine detail from one (see `results/blend_zoom_*.jpg`).

## How to run
```bash
git clone https://github.com/abdelrahmanali29/Computer-Vision---235779
cd Computer-Vision---235779/06-panorama-stitcher
pip install -r requirements.txt
python panorama.py --input data/samples/campus --out results/run
python panorama.py --input data/samples/campus --method orb --blend feather --out results/run
```
The sample photos are named in shuffled order on purpose: the stitcher finds the order itself.
Full walkthrough: `notebook.ipynb` (Google Colab).

## Pipeline (design answer)
**(a) Stages**
1. SIFT keypoints + 128-D descriptors (ORB 256-bit as the fast alternative)
2. Brute-force kNN (k = 2; L2 for SIFT, Hamming for ORB) → Lowe ratio test 0.75
3. RANSAC homography per pair (threshold 3 px); a pair overlaps only with ≥ 25 inliers and ≥ 30 % inlier rate
4. Order (stretch): start at an end image (fewest overlapping partners), then step to the neighbour sharing most inliers
5. Chain homographies to the middle image → canvas from the warped corners → inverse warping (`warpPerspective`)
6. Blending: multi-band (5-level Laplacian pyramids, seam mask blurred per level); feather and hard seam for comparison

**(b) Why each stage**
1. SIFT is invariant to rotation, scale and brightness, so the same point gets the same fingerprint in every photo (Lecture 5).
2. A match is kept only if it is a "lonely winner"; for ORB this is essential (without it the homography is off by 390 px) (Lecture 5).
3. A camera turning in place gives exactly one homography per pair; RANSAC lets the correct matches outvote the wrong ones, and the inlier gate refuses pairs that don't truly overlap (Lecture 6).
4. Neighbouring photos share the most matches, so inlier counts reveal the order without file names.
5. Mapping into the middle image keeps the perspective stretch smallest; inverse warping leaves no holes.
6. Exposure differences are blended over a wide zone and fine detail over a narrow one, so seams vanish (Lecture 3).

**(c) Failure + fix**
- *Failure (seen in the results):* on the **facade** series of identical windows, only 18 % of SIFT matches (3 % for ORB) are correct even after the ratio test. A wrong window looks exactly like the right one, so RANSAC finds a wrong consensus (homography error 281 px or more). This is the limit Lecture 5 names: repeated structure can still fool the ratio test.
- *What the system does:* the inlier gate (≥ 25 inliers and ≥ 30 % rate) rejects every facade pair, so the stitcher **refuses** rather than producing a wrong panorama.
- *Fix:* include something unique in each overlap (a building edge, a sign, a tree), or constrain matching with the expected motion. When turning in place, matches should shift mostly sideways and barely up or down.
- *Limit of a flat canvas:* beyond about ±70° from the reference photo the picture stretches towards infinity, so the series are kept within that range with the middle photo as the reference. Wider panoramas need a cylindrical projection.

## Catalog brief → what was done
| Brief item | Done |
|---|---|
| SIFT/ORB detection + matching → ratio test | ✅ `detect`, `knn_pairs`, `ratio_filter` |
| RANSAC homography → inverse warping | ✅ `fit_homography`, `to_reference`, `warp_all` |
| Multi-band or feather blending across 3+ images | ✅ both (+ hard seam), seam jump measured |
| Photo series with ~40 % overlap | ✅ 3 series (see *Data*) |
| Stretch: N-image stitching with automatic pairwise-order detection | ✅ shuffled input, order found for 3 and 5 photos |
| Lecture 5: ratio-test ablation, ROC / AUC, SIFT vs ORB timing | ✅ see *Result* |

## Data
The photo series are **generated** (`src/scene.py`): a procedural 360° scene (buildings with windows
and signs, trees, clouds, textured ground) is viewed by a camera that **only rotates**, with a
slightly different exposure, vignetting and noise per photo (saved as JPEG). For pure rotation every
pair of photos is related by H = K·Cⱼᵀ·Cᵢ·K⁻¹, so the true homographies are known (`data/truth.json`).
Series: **campus** (3 photos, ~41 % overlap), **facade** (3 photos of identical windows — the hard case),
**sweep** (5 photos). Real photos (turn in place, ~40 % overlap) run with the same command.

## Files
| File | Role |
|---|---|
| `src/stitch.py` | features, matching, RANSAC, ordering, warping, blending, ROC |
| `src/scene.py` | rotating-camera photo series with true homographies |
| `panorama.py` | command-line stitcher |
| `notebook.ipynb` | Colab walkthrough, evaluation, ablations |

## What I learned
The ratio test matters most for the weaker descriptor: SIFT survives without it because RANSAC cleans up,
but ORB's homography goes 390 px wrong. Repeated windows showed the limit of local descriptors — when
many places look identical, no threshold can tell them apart, so the safest behaviour is to refuse.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
