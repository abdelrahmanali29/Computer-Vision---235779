# 05 · Sports Court Line Detector & Top-Down Tactical View

Finds the line markings of a futsal court in a single broadcast-style photo, matches them to the
known court template, and computes the homography from the image to the court in metres. The photo
is then warped into a **top-down view**, and clicked player positions are projected onto a
**tactical diagram** in real court coordinates.

**Why:** coaches and analysts want positions in metres, not pixels — and a court is a plane with a
known layout, so one homography (Lecture 6) turns any stands photo into a measurable map.

![demo](results/demo.gif)

## Result
**Court matched on XX/12 photos · mean corner error XX px · player positions within XX m (median)**

| Lighting | Photos | Court matched | Corner error (px) | Player error (m) |
|---|---|---|---|---|
| normal | 3 | XX | XX | XX |
| uneven | 3 | XX | XX | XX |
| warm | 3 | XX | XX | XX |
| dim | 3 | XX | XX | XX |

## How to run
```bash
git clone https://github.com/abdelrahmanali29/Computer-Vision---235779
cd Computer-Vision---235779/05-court-line-detector
pip install -r requirements.txt
python topdown.py --input data/samples --out results/run
python topdown.py --input data/samples/court_01.jpg --points "XX" --out results/run
```
Full walkthrough: `notebook.ipynb` (Google Colab).

## Pipeline (design answer)
**(a) Stages**
1. Floor: HSV saturation > 60 → largest region → convex hull (dilated) = court area
2. Line mask: saturation < 100 and brightness > 0.5 × local mean (41×41), inside the court area
3. `HoughLines` (ρ = 1 px, θ = 0.5°, votes ≥ 5 % of the width) → merge duplicates → robust (Huber) refit of each line to its mask pixels
4. Template match: near-horizontal lines → bottom-most = near touchline, top-most = far touchline; other lines → left-/right-most = goal lines; a line that maps to X = 20 ± 2 m = halfway line
5. Homography: 4 corners (+ 2 halfway points, least squares) → image px to court metres; check = % of template points that land on white pixels
6. Top-down: warp with the diagram matrix (20 px per metre); clicked foot points → metres → tactical diagram

**(b) Why each stage**
1. Floor paint is saturated while lines, stands and shadows are not, so colour finds the court area first (Lecture 1, HSV).
2. White means unsaturated, and a local brightness test copes with uneven light (Lecture 2, local thresholds).
3. Hough voting finds long straight lines through gaps left by players; the refit fixes Hough's coarse angle steps (Lecture 4).
4. The court layout is known, so position in the image tells which line is which — no learning needed.
5. A court is a plane: 4 point pairs fix the homography, and extra pairs make it least-squares accurate (Lecture 6).
6. The inverse map turns any pixel on the floor into metres, which is what a tactical diagram needs.

**(c) Failure + fix**
- *Failure:* XX
- *Fix:* XX

## Catalog brief → what was done
| Brief item | Done |
|---|---|
| Colour/edge-based line segmentation | ✅ `floor_mask` + `line_mask` (HSV) |
| Hough line detection | ✅ `hough_lines` + robust `refine` |
| Match detected lines to a known court template | ✅ position-based matching + halfway check + template-fit score |
| Homography → warp to top-down view | ✅ `detect_court` → `top_down` |
| Photos of a court from the stands | ✅ 12 photos (see *Data*) |
| Stretch: clicked player positions projected onto the top-down view | ✅ `to_court` + `tactical`; error measured in metres |

## Data
The 12 photos are **rendered** (`src/synth.py`): a futsal court (40 × 20 m, lines 8 cm) is placed in
front of a camera high in the stands with P = K[R|t]; for the floor plane this is exactly the
homography H = K[r₁ r₂ t] (Lecture 6). 3 floor colours (blue, green, orange) × 4 lightings
(normal, uneven, warm, dim), with 6–10 players in red and yellow standing on and around the lines.
Because the camera is known, the true corners and true player positions are known
(`data/truth.json`). Real photos run with the same command.

## Files
| File | Role |
|---|---|
| `src/court.py` | court template in metres + tactical diagram |
| `src/detector.py` | line detection, template matching, homography, top-down view |
| `src/synth.py` | broadcast-photo renderer with ground truth |
| `topdown.py` | command-line tool (photo → overlay, top-down, tactical) |
| `notebook.ipynb` | Colab walkthrough, evaluation |

## What I learned
XX

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
