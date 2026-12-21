# 08 · Pilgrim ID & Luggage-Tag Rectifier

Rectifies and cleans photos of ID cards and luggage tags taken under harsh, uneven outdoor light (a
Hajj/Umrah crowd-logistics scenario) so the text becomes readable: the card is found and flattened with a
homography, then an ISP-style correction (white balance + CLAHE + local threshold) removes colour casts,
shadows and low contrast before OCR.

**Why:** in bright sun a tag photo has a hard shadow across it, glare on the laminate and a blue cast in
the shade — exactly where OCR fails. Every correction step here is judged by how much it improves OCR.

![demo](results/demo.gif)

## Result
**Cards found 16/16 (corner error 1.89 px) · OCR character error 0.48 → 0.175 (raw photo → full pipeline) · names read 31 % → 88 %, ID/tag numbers 25 % → 63 %**

| Stage (16 photos) | Mean CER | Median CER | Numbers read exactly | Names read exactly |
|---|---|---|---|---|
| raw photo | 0.481 | 0.405 | 25 % | 31 % |
| rectified | 0.366 | 0.264 | 56 % | 75 % |
| + white balance | 0.352 | 0.227 | 56 % | 75 % |
| + CLAHE | 0.361 | 0.244 | 56 % | 75 % |
| **+ local threshold (full)** | **0.175** | **0.112** | **63 %** | **88 %** |

| Lighting | CER rectified → full | Numbers read rectified → full |
|---|---|---|
| hard shadow | 0.664 → **0.075** | 25 % → **100 %** |
| shadow + glare | 0.376 → **0.102** | 50 % → **75 %** |
| glare | 0.175 → **0.068** | 50 % → 50 % |
| dim backlight | 0.247 → 0.457 (worse) | 100 % → 25 % (worse) |

CER = character error rate (edits ÷ true characters; 0 = perfect), Tesseract 5.3.4.

## How to run
```bash
git clone https://github.com/abdelrahmanali29/Computer-Vision---235779
cd Computer-Vision---235779/08-id-tag-rectifier
pip install -r requirements.txt          # + sudo apt-get install tesseract-ocr
python rectify.py --input data/samples --out results/run
python rectify.py --input data/samples --out results/run --ocr
```
Full walkthrough: `notebook.ipynb` (Google Colab).

## Pipeline (design answer)
**(a) Stages**
1. Card: Canny (40 / 120) → dilate → largest contour whose convex hull simplifies to 4 corners
2. Homography from the 4 corners → `warpPerspective` to a flat card 1000 px wide
3. White balance: white patch — scale each channel so its 95th percentile (the paper) is neutral
4. CLAHE on the LAB lightness channel (clip 2.0, 8×8 tiles)
5. Local mean threshold (41×41, C = 15) → 3×3 median to remove specks
6. Tesseract (`--psm 6`), keeping words with confidence ≥ 50 → character error rate against the printed text

**(b) Why each stage**
1. The card border is the strongest closed outline in the photo; the convex hull ignores small gaps (Lecture 4).
2. A card is a plane, so 4 corners give one homography that removes the perspective (Lecture 6).
3. The paper is known to be white, so its colour is the colour of the light; dividing it out removes the cast (Lecture 6).
4. CLAHE raises contrast locally, so text in the shade and in the sun both get usable contrast.
5. A local threshold follows the shadow edge, where one global threshold (as OCR engines use) blacks out the shaded half; the median filter is the right tool for isolated specks (Lecture 2).
6. Words read from noise come with low confidence, so filtering them keeps the output clean.

**(c) Failure + fix**
- **Junk text (first run).** Without the median filter and the confidence filter, Tesseract "read" specks along the shadow edge and in the photo box and printed junk lines. The CER after thresholding was 0.441, worse than without it. *Fix:* the 3×3 median and words with confidence ≥ 50 brought it to 0.175.
  - *Trade-off:* the confidence filter also drops some uncertain numbers. Numbers read fell from 87.5 % in the first run to 63 %.
- **Dim backlight.** Brightening a dim photo also brightens its noise, and the threshold turns that noise into specks. Here plain OCR on the rectified card is better (CER 0.247, numbers 100 %). *Next fix:* OCR both the cleaned image and the thresholded one and keep the more confident reading, or denoise before thresholding.
- **Glare.** Glare clips the text to pure white. Clipped pixels hold no information, so no correction can bring them back (Lecture 6). *Fix:* tilt the card, or merge two exposures (Project 7).
- **White balance and CLAHE alone barely change OCR** (0.366 → 0.352 → 0.361), because Tesseract works on brightness. Their value is as preparation for the local threshold.

## Catalog brief → what was done
| Brief item | Done |
|---|---|
| Homography rectification (as in Project 1) | ✅ `find_card` + `rectify`: 16/16 cards, 1.89 px corner error |
| White balance | ✅ `white_balance` (white patch on the paper) |
| Local contrast enhancement (CLAHE) | ✅ `clahe` |
| Before any OCR step | ✅ + local threshold + median (`binarize`) |
| ID/tag-style photos under harsh, mixed outdoor lighting | ✅ 16 photos (see *Data*) |
| Stretch: Tesseract OCR + character accuracy | ✅ CER per stage and per lighting + exact-number reads |

## Data
The 16 photos are **generated** (`src/cards.py`): pilgrim ID cards and luggage tags with **invented**
names and numbers (no personal data), printed at real card sizes, placed on asphalt at an angle and lit by
harsh light — a hard shadow with blue skylight next to warm sun, glare on the laminate, both, or dim
backlight. Because the true corners and the true printed text are known (`data/truth.json`),
rectification and OCR are measured exactly. Real photos run with the same command.

## Files
| File | Role |
|---|---|
| `src/pipeline.py` | card detection, rectification, white balance, CLAHE, binarization, OCR, CER |
| `src/cards.py` | card/tag generator with harsh lighting and ground truth |
| `rectify.py` | command-line tool |
| `notebook.ipynb` | Colab walkthrough, evaluation, stage ablation |

## What I learned
Each correction step only counts if the final reader benefits: white balance and CLAHE did little alone
but made the local threshold work across a hard shadow (CER 0.66 → 0.08). Clean-up has costs too — the
confidence filter that removed junk also dropped some real numbers, and dim photos needed the opposite.

## Built with
Python · OpenCV · NumPy · Tesseract — CSE381 Computer Vision, MSA University
