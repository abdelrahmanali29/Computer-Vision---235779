# 04 · Ring-Road Lane Detector with Lane-Departure Warning

A classical, explainable lane-marking detector for Cairo Ring-Road-style dashcam video:
Canny edges inside a trapezoid region of interest, HoughLinesP segments split into left and
right lines by slope, a length-weighted line fit, and temporal smoothing across frames. From
the two lines it estimates how far the car is from the lane centre (in metres) and raises a
**lane-departure warning** above 0.5 m.

**Why:** a regulator can audit every step of this detector line by line, unlike a black-box
CNN — and it runs in real time on a CPU.

![demo](results/demo.gif)

## Result
**Both lane lines within 15 px in 94% of day frames (91% at night) · lane never lost · offset error 3 cm · departure warnings: precision 0.98–1.00, recall 0.97–0.98**

| Clip | Lines correct, smoothing on / off | Lane found on / off | Offset error on / off | Warning precision / recall (on) | Jitter on / off (px/frame) |
|---|---|---|---|---|---|
| day | **94.0%** / 88.0% | 100% / 94.7% | 0.029 / 0.019 m | 1.00 / 0.97 | 1.34 / 2.33 |
| shadows | **94.0%** / 86.7% | 100% / 95.3% | 0.030 / 0.020 m | 0.98 / 0.98 | 1.33 / 2.33 |
| night | **90.7%** / 84.7% | 100% / 92.7% | 0.033 / 0.019 m | 0.98 / 0.97 | 1.15 / 2.01 |
| curve | **82.7%** / 76.7% | 100% / 86.0% | 0.033 / 0.018 m | 0.99 / 0.98 | 1.06 / 1.86 |

"Lines correct" = both lines within 15 px of the true lines at the near row (0.85 H). Smoothing
keeps the lane in every frame, raises warning recall (0.78–0.92 → 0.97–0.98) and halves the jitter;
the price is a slightly larger offset error (~1 cm), because a smoothed line always lags a moving
one. The offset over time for every clip is in `results/offset_plot.png`.

*Honest note:* the clips are rendered (see *Data*), and the smoothing strength was chosen after
seeing these clips (see *Failure + fix*).

## How to run
```bash
git clone https://github.com/abdelrahmanali29/Computer-Vision---235779
cd Computer-Vision---235779/04-lane-detector
pip install -r requirements.txt
python detect.py --input data/samples/day_sample.mp4 --out results/run
python detect.py --input data/samples/day_sample.mp4 --out results/run_nosmooth --no-smooth
```
Full walkthrough: `notebook.ipynb` (Google Colab).

## Pipeline (design answer)
**(a) Stages**
1. Grayscale → Gaussian blur 5×5 → Canny (50 / 150)
2. Trapezoid ROI: full width at the bottom, 35–65 % of the width at 62 % of the height
3. `HoughLinesP` (ρ = 1 px, θ = 1°, 20 votes, min length 20 px, max gap 40 px)
4. Slope filter 0.4 < |slope| < 5; left = negative slope in the left half, right = positive slope in the right half
5. Length-weighted least-squares fit x = a·y + b per side
6. Temporal smoothing: exponential average (α = 0.6); keep the last line for up to 10 missed frames
7. Offset = (image centre − lane centre) / lane width in px × 3.6 m at the bottom row → warning if |offset| > 0.5 m

**(b) Why each stage**
1. Derivatives amplify noise, so blur first; Canny gives thin, connected edges that survive lighting changes better than colour thresholds (Lecture 4).
2. The ROI is domain knowledge: the ego lane can only appear in this trapezoid, which removes the sky, the verge and the next lanes for free (Lecture 4).
3. Hough voting tolerates gaps in dashed lines, clutter and outliers (Lecture 4).
4. In the image the left line leans one way and the right line the other; bridge shadows are near-horizontal and vehicle edges near-vertical, so the slope band rejects both.
5. Fitting x as a function of y stays well-defined for steep lines, and long segments are more trustworthy than short ones.
6. Gaps between dashes or a dark frame should not make the lines vanish or jump: holding and smoothing give stable output.
7. The lane width is known (≈ 3.6 m), so pixels become metres at the bottom row without camera calibration.

**(c) Failure + fix**
- *Failure (seen in the first run):* with strong smoothing (α = 0.3) the drawn lines lagged behind the real ones whenever the car weaved, so the offset and the warning came late. *Fix:* α = 0.6 with a 10-frame hold on missed frames — still about half the jitter of no smoothing, at about 1 cm more offset error.
- *Failure (OpenCV 5):* `HoughLinesP` returns an (N, 4) array in OpenCV 5 instead of (N, 1, 4), and indexing it crashed. *Fix:* `.reshape(-1, 4)` works with both versions.
- *Limit:* each lane line is fitted as a straight line, so on the curve clip only 83 % of frames are within 15 px (94 % on straight roads). *Next fix:* fit a 2nd-order polynomial in a bird's-eye view.

## Catalog brief → what was done
| Brief item | Done |
|---|---|
| Canny edges in a region of interest | ✅ blur 5×5 → Canny 50 / 150 → trapezoid ROI |
| Hough line segments, left / right by slope | ✅ `HoughLinesP` (threshold 20, min length 20, max gap 40), 0.4 < \|slope\| < 5 |
| Stable lane lines over time | ✅ length-weighted fit + exponential smoothing (α = 0.6, 10-frame hold) |
| Lane-departure warning | ✅ offset in metres from the 3.6 m lane width, warning above 0.5 m: precision 0.98–1.00, recall 0.97–0.98 |
| Dashcam video in different conditions | ✅ 4 clips: day, bridge shadows, night, curve (see *Data*) |

## Data
The 4 clips are **generated** (`src/road.py`): a dashcam view (960×540, 15 fps, 10 s each, 600 frames) of a
road with 3.6 m lanes, dashed lines (3 m / 6 m), a car weaving ±0.95 m across its lane at 90 km/h and a lead
car ahead. The four conditions are day, bridge shadows across the road, night (headlights and stronger noise)
and a curve. Because the car's true offset is known in every frame, line accuracy, offset error and the
warning are measured exactly. Real dashcam video works with the same command.

## Files
| File | Role |
|---|---|
| `src/lanes.py` | edges, ROI, Hough, slope split, line fit, smoothing, offset and warning |
| `src/road.py` | dashcam clip generator with ground truth |
| `detect.py` | command-line tool (`--no-smooth` to compare) |
| `notebook.ipynb` | Colab walkthrough, evaluation with and without smoothing |

## What I learned
Smoothing is a trade-off, not a free improvement: too much made the lines lag behind a weaving car, while
the right amount halved the jitter and raised warning recall. A straight-line model is simple and auditable,
but it is exactly what fails on curves.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
