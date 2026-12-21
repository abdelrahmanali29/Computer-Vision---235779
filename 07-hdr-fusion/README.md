# 07 · Multi-Exposure HDR Fusion for Harsh Desert Lighting

Egyptian outdoor scenes combine blinding sun and deep shade in one frame — far more than one exposure
can hold. This tool merges a bracket of exposures into a **high-dynamic-range radiance map** (linearize →
weighted merge) and tone-maps it back to a displayable 8-bit image, with **ghost removal** for things
that move between exposures.

**Why:** one photo of a sunny street either burns out the sky or crushes the shade to black; the merge
recovers both — and it only works if pixels are combined as light, not as codes (Lecture 6).

![demo](results/demo.gif)

## Result
**A ≈ 125,000 : 1 scene merged from 5 exposures with 0.03–0.06 stops error · merging raw codes is ~4× worse (0.125 stops) · ghost removal cuts the error on a walking person 5× (0.384 → 0.075 stops)**

**Linearization ablation** (median |log₂(estimate / true radiance)|, in stops):

| Scene | Exposures | Raw codes (the trap) | Gamma 2.2 guess | Debevec calibrated |
|---|---|---|---|---|
| street | 5 | 0.125 | **0.031** | 0.058 |
| street | 3 | 0.143 | 0.048 | **0.048** |
| courtyard | 5 | 0.127 | **0.031** | 0.033 |
| courtyard | 3 | 0.144 | 0.048 | **0.035** |

**One exposure vs HDR** (clipped = pixels at ≤ 5 or ≥ 250; detail = correlation of output brightness with the true texture):

| Scene | Output | Clipped pixels | Sky detail | Shade detail |
|---|---|---|---|---|
| street | single −2 EV | 8.8 % | 0.99 | 0.33 |
| street | single 0 EV | 8.7 % | 0.97 | 0.65 |
| street | single +2 EV | 52.0 % | 0.11 | 0.90 |
| street | **HDR, 5 exposures, Debevec + Reinhard** | **0.2 %** | **1.00** | **0.86** |
| street | Mertens fusion (5 exposures) | 12.3 % | 0.94 | 0.01 |
| courtyard | single −2 EV | 9.8 % | 0.99 | 0.18 |
| courtyard | single 0 EV | 14.2 % | 0.97 | 0.44 |
| courtyard | single +2 EV | 52.3 % | 0.10 | 0.77 |
| courtyard | **HDR, 5 exposures, Debevec + Reinhard** | **0.6 %** | **1.00** | **0.59** |
| courtyard | Mertens fusion (5 exposures) | 12.7 % | 0.94 | 0.00 |

No single exposure keeps both the sky and the shade; the HDR result does, with almost nothing clipped.
Full table: `results/evaluation.csv`.

## How to run
```bash
git clone https://github.com/abdelrahmanali29/Computer-Vision---235779
cd Computer-Vision---235779/07-hdr-fusion
pip install -r requirements.txt
python hdr_merge.py --input data/samples/street --times "1/16,1/4,1,4,16" --out results/run
python hdr_merge.py --input data/samples/motion --times "1/16,1/4,1,4,16" --calib data/samples/street --deghost --out results/run_motion
```
Full walkthrough: `notebook.ipynb` (Google Colab).

## Pipeline (design answer)
**(a) Stages**
1. Bracket of 5 exposures (−4, −2, 0, +2, +4 EV; a 3-exposure subset also tested)
2. Linearize: recover the camera response with Debevec & Malik (`createCalibrateDebevec`) on a **static** bracket, align the three channel curves at code 128, and invert (raw codes and gamma 2.2 compared)
3. Weighted merge: radiance = Σ w(z)·lin(z)/t ÷ Σ w(z), hat weight w(z) = min(z, 255 − z) / 127.5
4. Ghost removal (stretch): where an exposure and the middle (reference) exposure are both well exposed (weight > 0.15) but differ by more than 1.65× (|ln ratio| > 0.5), that exposure gets no weight; mask dilated 9×9
5. Tone-map: global Reinhard (key 0.18, white = 99.5th percentile) → sRGB gamma → 8-bit; Mertens exposure fusion for comparison

**(b) Why each stage**
1. Each exposure records a different slice of the ≈ 10⁵ : 1 scene range; together they cover it (Lecture 6).
2. Pixel codes are not proportional to light; the camera's curve must be undone before any averaging (Lecture 6).
3. Mid-tones are the most reliable codes; clipped or noise-level codes get little weight.
4. A moving person is in a different place in each exposure; averaging them leaves a transparent "ghost".
5. A display shows only ≈ 10³ : 1, so the radiance range is compressed with a smooth global curve.

**(c) Failure + fix**
- **Calibrating on the scene that moves bent the camera curve.** Running Debevec on the motion bracket treated the walking person as part of the curve, so even the static parts merged with 0.198 stops error. *Fix:* calibrate once on a static bracket from the same camera (`--calib`), then merge the motion bracket with that curve. With ghost removal, the error on the person dropped from 0.384 to 0.075 stops (5×).
- **Colour cast in bright clouds.** Debevec recovers each channel's curve only up to its own scale, so the channels disagreed in the highlights. *Fix:* scale the three curves to agree at code 128.
- **Calibration is not always better than a guess.** On these brackets, gamma 2.2 gives the lowest error with 5 exposures (0.031 vs 0.058 stops), but it clips more (1.0 % vs 0.2 %), and Debevec is equal or better with 3 exposures. A real phone's curve is unknown, so calibration is the safe choice.
- **Limit:** a global tone curve cannot make the courtyard's deep shade as readable as an exposure made for it (shade detail 0.59 vs 0.77 for the +2 EV photo). Mertens fusion keeps the sky but loses the shade almost completely (0.00–0.01). *Next fix:* local tone mapping.

## Catalog brief → what was done
| Brief item | Done |
|---|---|
| Capture a 3–5 exposure bracket | ✅ 5 exposures (3-exposure subset compared) |
| Linearize (undo gamma) | ✅ Debevec calibration (+ gamma 2.2 and raw-code ablation) |
| Weighted merge | ✅ `merge` (hat weights): 0.03–0.06 stops error |
| Tone-map back to 8-bit | ✅ `reinhard` (+ Mertens fusion for comparison) |
| High-contrast outdoor brackets | ✅ 3 scenes, ≈ 125,000 : 1 (see *Data*) |
| Stretch: ghost removal for slight motion | ✅ `merge(..., deghost=True)`: 0.384 → 0.075 stops on the moving person |

## Data
The brackets are **generated** (`src/synth.py`) from scenes with known radiance: sun ≈ 5000, sky ≈ 50–90,
sunlit walls and sand ≈ 20–30, deep shade under an arcade ≈ 0.05–0.12 — about 10⁵ : 1. Each exposure goes
through shot and read noise and a camera curve that is **not** a pure gamma (like a phone), then 8-bit.
Scenes: **street**, **courtyard** (mirrored, darker shade), **motion** (a person walks between exposures).
Because the true radiance is known, merge accuracy is measured in stops. Real brackets (tripod, phone
exposure bracketing) run with the same command.

## Files
| File | Role |
|---|---|
| `src/hdr.py` | linearization, merge, ghost removal, tone mapping, metrics |
| `src/synth.py` | bracket generator with true radiance |
| `hdr_merge.py` | command-line HDR merge (`--calib`, `--deghost`) |
| `notebook.ipynb` | Colab walkthrough, evaluation, ablations |

## What I learned
Merging only works on light, not on pixel codes: averaging raw codes was about 4× worse than undoing the
camera curve first. The calibration itself must come from a static scene — one walking person bent the curve
for the whole image, which is why calibration and merging are separate steps.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
