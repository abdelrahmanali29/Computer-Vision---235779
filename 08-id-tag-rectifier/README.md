# 08 · Pilgrim ID & Luggage-Tag Rectifier

Rectifies and cleans photos of ID cards and luggage tags taken under harsh, uneven outdoor light (a
Hajj/Umrah crowd-logistics scenario) so the text becomes reliably readable: the card is found and
flattened with a homography, then an ISP-style correction (white balance + CLAHE + local threshold)
removes colour casts, shadows and low contrast before OCR.

**Why:** in bright sun a tag photo has a hard shadow across it, glare on the laminate and a blue cast in
the shade — exactly the conditions where OCR fails. Every correction step here is measured by how much
it improves OCR.

![demo](results/demo.gif)

## Result
**XX**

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
5. Local mean threshold (41×41, C = 15) → black text on white
6. Tesseract (`--psm 6`) → character error rate against the printed text

**(b) Why each stage**
1. The card border is the strongest closed outline in the photo; the convex hull ignores small gaps (Lecture 4).
2. A card is a plane, so 4 corners give one homography that removes the perspective (Lecture 6).
3. The paper is known to be white, so its colour is the colour of the light — dividing it out removes the cast (Lecture 6).
4. CLAHE raises contrast locally, so text in the shadow and text in the sun both get usable contrast.
5. A local threshold follows the shadow edge; one global threshold (as OCR engines use) would black out the shaded half (Lecture 2).
6. OCR accuracy is the real goal, so each stage is judged by it.

**(c) Failure + fix**
- *Failure:* XX
- *Fix:* XX

## Catalog brief → what was done
| Brief item | Done |
|---|---|
| Homography rectification (as in Project 1) | ✅ `find_card` + `rectify` |
| White balance | ✅ `white_balance` (white patch on the paper) |
| Local contrast enhancement (CLAHE) | ✅ `clahe` |
| Before any OCR step | ✅ + local binarization (`binarize`) |
| ID/tag-style photos under harsh, mixed outdoor lighting | ✅ 16 photos (see *Data*) |
| Stretch: Tesseract OCR + character accuracy | ✅ CER per stage + exact-number reads |

## Data
The 16 photos are **generated** (`src/cards.py`): pilgrim ID cards and luggage tags with **invented**
names and numbers (no personal data), printed at real card sizes, placed on asphalt at an angle and lit by
harsh light — a hard shadow with blue skylight next to warm sun, glare on the laminate, both, or dim
backlight. Because the true corners and the true printed text are known, rectification and OCR accuracy
are measured exactly. Real photos run with the same command.

## Files
| File | Role |
|---|---|
| `src/pipeline.py` | card detection, rectification, white balance, CLAHE, binarization, OCR, CER |
| `src/cards.py` | card/tag generator with harsh lighting and ground truth |
| `rectify.py` | command-line tool |
| `notebook.ipynb` | Colab walkthrough, evaluation, stage ablation |

## What I learned
XX

## Built with
Python · OpenCV · NumPy · Tesseract — CSE381 Computer Vision, MSA University
