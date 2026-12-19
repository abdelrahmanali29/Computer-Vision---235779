# 01 · Automatic Document & ID Scanner

Turns a phone photo of a page or an ID card, taken at an angle, into a flat, clean
"scanned" image — the CamScanner problem. The 4 page corners are found automatically
(contours first, Hough-line intersections as a fallback), the page is flattened with a
homography, and adaptive thresholding gives a clean black-and-white scan. A whole folder
can be exported as one **searchable PDF**.

**Why:** students and the department need flat, readable digital copies of notes and
documents (including Arabic course material). Every step is a classical, explainable tool
from CSE381 Weeks 2–6 — no training data needed.

![demo](results/demo.gif)

## Result
**Corners within 20 px of the true position on 27/30 photos (90%) — median corner error 1.6 px**
(all 20 documents, 7/10 ID-card photos).

| Method (corners found) | Documents (20) | ID card (10) | All (30) |
|---|---|---|---|
| Contour only | 20 | 9 | 29 |
| Hough only | 19 | 5 | 24 |
| **Auto (contour → Hough)** | **20** | **9** | **29** |

Hough alone is weak on the ID card: the card is small in the frame, so its short edges
are too short to collect enough votes. That is why the contour method runs first and
Hough is only the fallback.

## How to run
```bash
git clone https://github.com/abdelrahmanali29/Computer-Vision---235779
cd Computer-Vision---235779/01-document-scanner
pip install -r requirements.txt
python scan.py --input data/samples --out results/run
python scan.py --input data/samples --out results/run --pdf results/run/scans.pdf --searchable   # needs tesseract-ocr installed
```
Full walkthrough with every intermediate image: `notebook.ipynb` (Google Colab).

## Pipeline (design answer)
**(a) Stages**
1. Resize to 800 px wide → grayscale → Gaussian blur 5×5
2. Canny (50 / 150) + 3×3 dilation
3. Largest convex contour that simplifies to 4 points (`approxPolyDP`, ε = 2 % of perimeter)
4. Fallback: `HoughLines` (votes ≥ 25 % of the short side) → 2 strongest lines per direction → 4 intersections
5. Order corners TL, TR, BR, BL → homography from 4 points → `warpPerspective` (optional fixed A4 / ID-card ratio)
6. Adaptive Gaussian threshold (block 21, C = 10)

**(b) Why each stage**
1. Derivatives amplify noise, so we blur first; a fixed working size keeps all thresholds consistent (Lectures 2, 4).
2. The page border is a strong intensity step, which Canny turns into thin connected edges; dilation closes small gaps.
3. A page is the biggest 4-sided shape in the frame, so contour simplification finds it directly.
4. Hough voting still works when the border is broken by shadow or a finger, because each edge pixel votes and gaps cost only a few votes (Lecture 4).
5. A page is a plane, so one homography maps it to a rectangle; 4 corner points are exactly the minimum needed (Lecture 6).
6. A local threshold copes with uneven light across the page, which one global threshold cannot do (Lecture 2).

**(c) Failure + fix**
- *Failure (seen in the results):* glare on the laminated ID card (`id_08`) and dim light (`id_09`) weaken the card border, so the corners are missed or land off the card. A white page on a light table has the same effect.
- *Fix:* shoot on a dark, plain surface, tilt the card to move the glare and avoid dim light. The Hough fallback recovers broken borders on large pages, and `scan(img, corners=[...])` accepts 4 manual points as a last resort.

## Catalog brief → what was done
| Brief item | Done |
|---|---|
| Canny → contour/corners → homography → warpPerspective → adaptive threshold | ✅ `src/scanner.py` |
| Photos at varied angles & lighting (30–50) | ✅ 30 test photos (see *Data*) |
| Stretch: corners without clicks via Hough-line intersection | ✅ `find_quad_hough` + ablation table |
| Stretch: batch a folder into a searchable PDF | ✅ `results/scans.pdf` — 20 pages with an OCR text layer (Tesseract) |

## Data & privacy
The 30 test photos are **generated in the notebook (Cell 4)** from 4 rendered A4 pages and one real
ID-card image, warped onto table-like backgrounds with random perspective, rotation, uneven /
tungsten / shadow / dim / glare lighting, clutter, a covered corner, blur and noise. Because the
true corners are known (`data/ground_truth.json`), accuracy is measured exactly in pixels.
The catalog asks for self-captured photos: real phone photos can be dropped into `data/raw/` and
run through the same notebook.

Raw photos stay out of git (`data/raw/` is ignored); `data/samples/` holds 3 document photos for the
run commands. ID-card results are **redacted** (face, name, ID number, barcode), following the
course's "no personal data" rule.

## Files
| File | Role |
|---|---|
| `src/scanner.py` | the pipeline |
| `src/utils.py` | loading, drawing, GIF, PDF, redaction |
| `scan.py` | command-line runner |
| `notebook.ipynb` | Colab walkthrough, test-photo generator, ablation, results |

## What I learned
Finding the page is the hard part, not flattening it: once the 4 corners are right, one homography
does the rest. Comparing contour and Hough on the same photos showed why the order matters — Hough
rescues broken borders on big pages but needs long edges, so it struggles on a small card.

## Built with
Python · OpenCV · NumPy · Tesseract — CSE381 Computer Vision, MSA University
