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
**Both lane lines within 15 px in XX% of frames (day) · offset error XX m · departure warnings: precision XX, recall XX**

| Clip | Lines found & correct (smoothing on) | Smoothing off | Offset error (m) | Warning precision / recall |
|---|---|---|---|---|
| day | XX | XX | XX | XX |
| shadows | XX | XX | XX | XX |
| night | XX | XX | XX | XX |
| curve | XX | XX | XX | XX |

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
6. Temporal smoothing: exponential average (α = 0.3); keep the last line for up to 10 missed frames
7. Offset = (image centre − lane centre) / lane width in px × 3.6 m at the bottom row → warning if |offset| > 0.5 m

**(b) Why each stage**
1. Derivatives amplify noise, so blur first; Canny gives thin, connected edges that survive lighting changes better than colour thresholds (Lecture 4).
2. The ROI is domain knowledge: the ego lane can only appear in this trapezoid, which removes the sky, the verge and the next lanes for free (Lecture 4).
3. Hough voting tolerates gaps in dashed lines, clutter and outliers (Lecture 4).
4. In the image the left line leans one way and the right line the other; bridge shadows are near-horizontal and vehicle edges near-vertical, so the slope band rejects both.
5. Fitting x as a function of y stays well-defined for steep lines, and long segments are more trustworthy than short ones.
6. A single bad frame (dashes missing, a shadow) should not make the lines jump: smoothing and holding give stable output.
7. The lane width is known (≈ 3.6 m), so the image needs no camera calibration to turn pixels into metres at the bottom row.

**(c) Failure + fix**
- *Failure:* XX (filled in from the results)
- *Fix:* XX

## Catalog brief → what was done
| Brief item | Done |
|---|---|
| grayscale + blur → Canny → trapezoid ROI → HoughLinesP | ✅ `edge_map`, `roi_mask`, `hough_segments` |
| slope-based left/right separation | ✅ `split_and_fit` |
| temporal smoothing across frames | ✅ `LaneDetector` (EMA + hold) + on/off ablation |
| Dashcam-style driving clips | ✅ 4 clips (see *Data*) |
| Stretch: lane-departure warning (distance from lane centre) | ✅ offset in metres + warning, precision/recall vs truth |
| Stretch: robustness across day/night clips | ✅ per-clip table (day, shadows, night, curve) |

## Data
The 4 clips (10 s, 15 fps, 960×540) are **rendered** (`src/road.py`) with a pinhole camera 1.3 m
above a 3-lane road (x = f·X/Z, Lecture 1): solid edge line, dashed lane lines, asphalt texture,
a car ahead, and our car weaving ±0.95 m inside its lane so real departures happen. Clips: **day**,
**shadows** (bridge shadows across the road), **night** (headlights only) and **curve** (to show the
straight-line model's limit). Because the camera and road are known, the true line positions and
offset are known for every frame. The catalog suggests own footage or a public dataset: any
real dashcam `.mp4` runs with the same command (the ROI may need adjusting to the camera).

## Files
| File | Role |
|---|---|
| `src/lanes.py` | the lane-detection pipeline + departure warning |
| `src/road.py` | dashcam clip renderer with ground truth |
| `detect.py` | command-line detector (video in → annotated video + CSV out) |
| `notebook.ipynb` | Colab walkthrough, evaluation, ablation |

## What I learned
XX

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
