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

| Series | Method | Ratio test |
