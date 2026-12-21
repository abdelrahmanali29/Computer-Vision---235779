# 07 · Multi-Exposure HDR Fusion for Harsh Desert Lighting

Egyptian outdoor scenes combine blinding sun and deep shade in one frame — far more than one exposure
can hold. This tool merges a bracket of exposures into a **high-dynamic-range radiance map** (linearize →
weighted merge) and tone-maps it back to a displayable 8-bit image, with **ghost removal** for things
that move between exposures.

**Why:** one photo of a sunny street either burns out the sky or crushes the shade to black; the merge
recovers both — and it only works if pixels are combined as light, not as codes (Lecture 6).

![demo](results/demo.gif)

## Result
**XX**

## How to run
```bash
git clone https://github.com/abdelrahmanali29/Computer-Vision---235779
cd Computer-Vision---235779/07-hdr-fusion
pip install -r requirements.txt
python hdr_merge.py --input data/samples/street --times "1/16,1/4,1,4,16" --out results/run
python hdr_merge.py --input data/samples/motion --times "1/16,1/4,1,4,16" --deghost --out results/run_motion
```
Full walkthrough: `notebook.ipynb` (Google Colab).

## Pipeline (design answer)
**(a) Stages**
1. Bracket of 5 exposures (−4, −2, 0, +2, +4 EV; 3 exposures also tested)
2. Linearize: recover the camera response with Debevec & Malik (`createCalibrateDebevec`) and invert it (gamma 2.2 and raw codes compared)
3. Weighted merge: radiance = Σ w(z)·lin(z)/t ÷ Σ w(z), hat weight w(z) = min(z, 255 − z)
4. Ghost removal (stretch): where an exposure and the middle (reference) exposure are both well exposed but differ by > 1.65×, that exposure gets no weight (9×9 dilation)
5. Tone-map: global Reinhard (key 0.18, white = 99.5th percentile) → sRGB gamma → 8-bit; Mertens exposure fusion for comparison

**(b) Why each stage**
1. Each exposure records a different slice of the ≈ 10⁵ : 1 scene range; together they cover it (Lecture 6).
2. Pixel codes are not proportional to light; the camera's curve must be undone before any averaging (Lecture 6).
3. Mid-tones are the most reliable codes; clipped or noise-level codes get little weight.
4. A moving person is in a different place in each exposure; averaging them leaves a transparent "ghost".
5. A display shows only ≈ 10³ : 1, so the radiance range is compressed with a smooth global curve.

**(c) Failure + fix**
- *Failure:* XX
- *Fix:* XX

## Catalog brief → what was done
| Brief item | Done |
|---|---|
| Capture a 3–5 exposure bracket | ✅ 5 exposures (3-exposure subset compared) |
| Linearize (undo gamma) | ✅ Debevec calibration (+ gamma 2.2 and raw-code ablation) |
| Weighted merge | ✅ `merge` (hat weights) |
| Tone-map back to 8-bit | ✅ `reinhard` (+ Mertens fusion for comparison) |
| High-contrast outdoor brackets | ✅ 3 scenes (see *Data*) |
| Stretch: ghost removal for slight motion | ✅ `merge(..., deghost=True)`, measured on the motion scene |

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
| `hdr_merge.py` | command-line HDR merge |
| `notebook.ipynb` | Colab walkthrough, evaluation, ablations |

## What I learned
XX

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
