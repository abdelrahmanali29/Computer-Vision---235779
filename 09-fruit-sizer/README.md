# 09 · Fruit & Produce Sizer

Measures fruit and vegetables in real millimetres from one phone photo. The camera is calibrated once with a
chessboard; after that, a small printed reference card on the table tells the program where the table plane
is, the produce is segmented by colour, and each outline is projected back into the 3-D scene to get its
length and width. Tomatoes are also graded green / turning / red by colour.

**Why:** sizing produce by hand with a calliper is slow; size grades decide price. A ruler in the photo is
not enough on its own, because fruit is 3-D and the photo is taken at an angle through a curved lens.

![demo](results/demo.gif)

## Result
**61/61 fruits found and sized to 1.27 mm (1.98 %) mean error, 1.5 % when the phone is within 25° of straight above · calibration RMS 0.09 px, focal length within 0.05 % · tomato ripeness 20/20**

| Stage (61 fruits, length and width) | Mean \|error\| | Mean bias (L / W) | Max \|error\| | L and W within 2 mm |
|---|---|---|---|---|
| card homography only (no calibration) | 3.34 mm (4.97 %) | +5.4 / +4.1 % | 18.7 % | 25 % |
| calibrated, table plane | 6.81 mm (10.29 %) | +11.5 / +9.1 % | 28.3 % | 0 % |
| + mid-height plane | 1.98 mm (3.07 %) | +3.6 / +1.4 % | 19.2 % | 46 % |
| **+ tilt correction (full)** | **1.27 mm (1.98 %)** | −2.2 / −1.6 % | 14.3 % | **59 %** |

| Calibration (15 chessboard photos) | True | Calibrated |
|---|---|---|
| fx / fy (px) | 1100 / 1100 | 1100.60 / 1100.61 |
| cx / cy (px) | 640 / 480 | 639.87 / 480.18 |
| k1 / k2 | −0.100 / 0.020 | −0.0996 / 0.0177 |
| RMS reprojection error | | 0.091 px (Lab 8 target: < 1 px) |

| By fruit (full method) | n | Mean \|error\| | Worst |
|---|---|---|---|
| lemon | 9 | 0.89 % | 2.5 % |
| orange | 7 | 0.92 % | 2.3 % |
| kiwi | 8 | 1.31 % | 3.4 % |
| lime | 8 | 1.38 % | 3.2 % |
| apple | 9 | 2.18 % | 3.6 % |
| tomato | 20 | 3.27 % | 14.3 % |

| By viewing angle | n | Mean \|error\| | Worst |
|---|---|---|---|
| 0–15° | 8 | 1.51 % | 4.1 % |
| 15–25° | 31 | 1.60 % | 4.6 % |
| 25–45° | 22 | 2.70 % | 14.3 % |

Per-fruit measurement table: `results/measurements.csv`.

## How to run
```bash
git clone https://github.com/abdelrahmanali29/Computer-Vision---235779
cd Computer-Vision---235779/09-fruit-sizer
pip install -r requirements.txt
python size.py calibrate --images data/samples/calib --out results/calib.json
python size.py measure --calib results/calib.json --input data/samples --out results/run --grade
```
Full walkthrough: `notebook.ipynb` (Google Colab).

## Pipeline (design answer)
**(a) Stages**
1. Calibration (once): `findChessboardCorners` (9×6, 25 mm) → `cornerSubPix` → `calibrateCamera` with k3 fixed at 0 → K, distortion
2. Table pose: reference card (5×4 inner corners, 20 mm squares) → `solvePnP` → camera position relative to the table
3. Segmentation: HSV saturation, Gaussian 5×5 → cut at min(Otsu, table + 40) → open 5 / close 9 → each outline redrawn half-way between the table's and that fruit's saturation
4. Back-projection: outline pixels → `undistortPoints` → 3-D rays → intersect the plane at the fruit's mid-height (half its width, 3 iterations)
5. Tilt correction: shrink the outline along the viewing direction from √(r² + h²·tan²θ) back to r → `minAreaRect` → length × width
6. Ripeness (tomatoes): median hue inside the fruit → red / turning / green

**(b) Why each stage**
1. One photo can only be turned into millimetres if the camera's focal length and lens distortion are known; Zhang's chessboard method measures them (Lecture 6, Lab 8).
2. Four or more known points on a plane fix the camera pose, so the table plane becomes known in millimetres (Lecture 6).
3. Produce is strongly coloured while the table and card are not, so saturation separates them; the edge of a blurred step lies half-way between its two levels (Lectures 2, 4).
4. Each pixel is a ray through the camera centre (pinhole model); a fruit's outline is its widest part, which sits at mid-height, not on the table (Lecture 6).
5. Seen at an angle, the fruit's height also shows in the outline, stretching it along the viewing direction.
6. Hue is independent of brightness, so shadows and highlights do not change the grade.

**(c) Failures + fixes**
- **Table-plane measurement makes every fruit about 10 % too big.** The outline is about 35 mm above the table. *Fix:* measure on the mid-height plane (10.3 % → 3.1 %).
- **Oblique views stretched the outline** (bias +3.6 %). My first tilt correction used 1/cos θ, which is exact only for a sphere, and it over-shrank flatter fruit (bias −2.5 %). *Fix:* the √(r² + h²·tan²θ) form, which accounts for the fruit's height.
- **Lens model wrong in the image corners (10.1 px).** With k3 free, k2 and k3 cancelled each other inside the area covered by the chessboards (k2 0.0385, true 0.02) but drifted apart where no board had been. *Fix:* fix k3 at 0, the usual choice for a non-wide-angle lens. The error dropped to 0.62 px everywhere.
- **A pale green tomato was missed.** Otsu cut at saturation 114, between the table and the bright fruit, and the tomato (about 105) fell below it. *Fix:* cap the cut at table + 40 and redraw each outline at its own half-way level (60 → 61 found).
- **Still open: flat fruit at steep angles.** One photo cannot show a fruit's height, so the method assumes height = width. Tomatoes are flatter (0.85), which gives −3 % on average and −14 % at 40°. *Practical fix:* hold the phone close to straight above. Within 25°, the mean error is 1.5–1.6 %.

## Catalog brief → what was done
| Brief item | Done |
|---|---|
| One-time camera calibration | ✅ 15 chessboard photos, RMS 0.091 px, focal length within 0.05 % |
| Produce on a plane with a known reference object | ✅ printed 20 mm reference card → `solvePnP` (camera height within 0.30 mm) |
| Segment the produce (Otsu / GrabCut) | ✅ Otsu on saturation, capped, with per-fruit edge refinement: 61/61 found |
| Back-project to real-world size via the calibrated plane | ✅ rays → mid-height plane + tilt correction: 1.27 mm mean error |
| Data: fruit next to a reference card | ✅ 14 scenes, 61 fruits (see *Data*) |
| Stretch: classify ripeness / grade by colour | ✅ tomato green / turning / red: 20/20 |

## Data
All photos are **generated** (`src/synth.py`) by ray-tracing through a known camera (1280×960, f = 1100 px,
barrel distortion k1 = −0.10, k2 = 0.02): 15 chessboard photos at different angles, 10 mixed-produce scenes
(orange, lemon, lime, apple, kiwi) and 4 tomato trays at mixed ripeness, with a reference card, directional
light and cast shadows, saved as JPEG. Fruits are modelled as ellipsoids with real-world sizes. Because the
camera and every fruit are known exactly (`data/truth.json`), the calibration and every size are checked
against the truth. Real photos work with the same commands: print a chessboard and the reference card.

## Files
| File | Role |
|---|---|
| `src/calib.py` | chessboard detection, camera calibration, save/load |
| `src/sizer.py` | card pose, segmentation, back-projection, tilt correction, ripeness grade |
| `src/synth.py` | ray-traced camera, chessboard photos and produce scenes with ground truth |
| `size.py` | command-line tool (`calibrate`, `measure`) |
| `notebook.ipynb` | Colab walkthrough, calibration check, stage ablation, error analysis |

## What I learned
A homography only measures things that lie on the plane. Fruit is 3-D, so real sizes needed the full camera
model: the calibrated rays, the plane through the fruit's middle, and the geometry of the viewing angle. The
last 2 % came down to an assumption one photo cannot check (the fruit's height), so the honest fix was to
measure where it matters and tell the user to shoot from above.

## Built with
Python · OpenCV · NumPy · pandas · Matplotlib — CSE381 Computer Vision, MSA University
