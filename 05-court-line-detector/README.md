# 05 · Sports Court Line Detector & Top-Down Tactical View

Finds the line markings of a futsal court in a single broadcast-style photo, matches them to the
known court template, and computes the homography from the image to the court in metres. The photo
is then warped into a **top-down view**, and clicked player positions are projected onto a
**tactical diagram** in real court coordinates.

**Why:** coaches and analysts want positions in metres, not pixels — and a court is a plane with a
known layout, so one homography (Lecture 6) turns any stands photo into a measurable map.

![demo](results/demo.gif)

## Result
**Court matched on 12/12 photos · mean corner error 0.48 px · player positions within 3.3 cm (median), 7.6 cm (worst) over 98 players**

| Lighting | Photos | Court matched | Mean corner error |
|---|---|---|---|
| normal | 3 | 3 | 0.50 px |
| uneven | 3 | 3 | 0.45 px |
| warm lamp | 3 | 3 | 0.47 px |
| dim | 3 | 3 | 0.49 px |

All three floor colours (blue, green, orange) work. The halfway line was found and used in all 12 photos,
and the template fit (share of template points on white pixels) was 0.915–1.00.
Per-photo numbers: `results/evaluation.csv`.

*Honest note:* the photos are rendered (see *Data*), and several fixes and the 0.85 template-fit
threshold were chosen after seeing these photos (see *Failure + fix*).

## How to run
```bash
git clone https://github.com/abdelrahmanali29/Computer-Vision---235779
cd Computer-Vision---235779/05-court-line-detector
pip install -r requirements.txt
python topdown.py --input data/samples --out results/run
python topdown.py --input data/samples/court_01.jpg --points "737,366;768,333;434,302;873,339;384,361;893,320;1043,402;531,400;693,322" --out results/run_points
```
`--points` are clicked foot positions in pixels; they come back in metres and on a tactical diagram.
Full walkthrough: `notebook.ipynb` (Google Colab).

## Pipeline (design answer)
**(a) Stages**
1. Floor: the dominant hue and brightness are measured in the image centre → keep pixels with that hue (±12), saturation > 80 and ≥ 50 % of that brightness → largest region → convex hull
2. Line mask: scale the image so the floor reads grey 160 (exposure), then "whiteness" = the darkest of B, G, R → line where whiteness > local mean (41×41) + 25
3. `HoughLines` (ρ = 1 px, θ = 0.5°, votes ≥ 5 % of the width, 60 candidates) → robust (Huber) refit of each line → support = white pixels within 1.5 px
4. Template match: near-horizontal lines → the 2 with most support = touchlines (lower = near); the others → the 3 with most support, left to right → outer two = goal lines; a line that maps to X = 20 ± 2 m = halfway
5. Homography: 4 corners + 2 halfway points (least squares) → image px to court metres; accept only if ≥ 85 % of template points land on white pixels
6. Top-down: warp with the diagram matrix (20 px per metre); clicked foot points → metres → tactical diagram

**(b) Why each stage**
1. Floor paint is one strong colour; measuring it at the centre (where the court always is) keeps the stands out even when a lamp tints them (Lecture 1, HSV).
2. White is bright in all three channels, floor paint is dark in at least one; this survives JPEG colour compression, and exposure scaling keeps dim photos usable (Lectures 2, 6).
3. Hough voting finds long straight lines through gaps left by players; the refit fixes Hough's coarse angles, and support tells a real line from one that only grazes it (Lecture 4).
4. The court layout is known, so the length and position of a line tell which line it is — no learning needed.
5. A court is a plane: 4 point pairs fix the homography and extra pairs make it least-squares accurate; the fit check rejects a wrong match instead of reporting it (Lecture 6).
6. The inverse map turns any floor pixel into metres, which is exactly what a tactical diagram needs.

**(c) Failure + fix**

Each fix below came from a measured failure:
- **Stands counted as floor.** In dark noisy pixels the stands looked saturated, and under a warm lamp they looked orange. *Fix:* measure the floor's hue and brightness at the image centre and require both.
- **Lines lost on blue and orange floors.** JPEG stores colour at half resolution, so the floor colour bled into the thin white lines and raised their saturation above the old "saturation < 100" test. Only green, the least saturated floor, passed. *Fix:* whiteness = the darkest channel.
- **Wrong lines picked.** Thin lines let many slightly tilted Hough lines win by grazing them, and "outermost line" picked those. *Fix:* pick lines by support.
- **Dim photos rejected.** Line contrast fell below the threshold. *Fix:* exposure normalisation on the floor.
- **Wrong matches reported.** Wrong matches scored 0.28 and 0.66 template fit, correct ones 0.915–1.00. *Fix:* the minimum template fit was raised from 0.6 to 0.85.
- *Remaining limits:* all four boundary lines must be visible, and the touchlines must be within ±25° of horizontal (a side-on stands view). Courts painted with several sports' lines, or players in white kits on the lines, would need extra checks. The lowest fit (0.915, orange under a warm lamp) is close to the threshold.

## Catalog brief → what was done
| Brief item | Done |
|---|---|
| Colour/edge-based line segmentation | ✅ `floor_mask` (hue + brightness) + `line_mask` (whiteness) |
| Hough line detection | ✅ `hough_lines` + robust `refine` + support ranking |
| Match detected lines to a known court template | ✅ position/support matching + halfway check + template-fit score |
| Homography → warp to top-down view | ✅ `detect_court` → `top_down`; corner error 0.48 px |
| Photos of a court from the stands | ✅ 12 photos (see *Data*) |
| Stretch: clicked player positions projected onto the top-down view | ✅ `to_court` + `tactical`; 3.3 cm median error |

## Data
The 12 photos are **rendered** (`src/synth.py`): a futsal court (40 × 20 m, lines 8 cm) is placed in
front of a camera 14–18 m high in the stands with P = K[R|t]; for the floor plane this is exactly the
homography H = K[r₁ r₂ t] (Lecture 6). 3 floor colours (blue, green, orange) × 4 lightings
(normal, uneven, warm, dim), with 6–10 players in red and yellow on and around the lines, saved as
JPEG. Because the camera is known, the true corners and true player positions are known
(`data/truth.json`). The catalog suggests photos from a campus court: real photos run with the
same command.

## Files
| File | Role |
|---|---|
| `src/court.py` | court template in metres + tactical diagram |
| `src/detector.py` | line detection, template matching, homography, top-down view |
| `src/synth.py` | broadcast-photo renderer with ground truth |
| `topdown.py` | command-line tool (photo → overlay, top-down, tactical) |
| `notebook.ipynb` | Colab walkthrough, evaluation |

## What I learned
Most of the work was not Hough or the homography but deciding which pixels are "line": JPEG colour
compression, a warm lamp and dim light each broke a different assumption, and each was found by
looking at the masks, not the final score. A known template turns line detection into geometry — once
the right 4 lines are chosen, the homography is accurate to half a pixel.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
