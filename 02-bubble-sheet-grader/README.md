# 02 · Automated Bubble-Sheet Exam Grader

Grades multiple-choice answer sheets from a phone photo. Four black corner markers are
found and the photo is warped onto the known template with a homography; every bubble is
then located by its contour, its ink ratio is measured, and each question is read as a
letter, BLANK, MULTI (two marks) or AMBIG (half mark). Scores go to `scores.csv`, per-question
statistics to `item_analysis.csv`, and unclear questions are **flagged for manual review**
instead of being silently mis-graded.

**Why:** marking quizzes by hand is slow and error-prone; the department can mark at scale
with a printed sheet and a phone, using only classical, auditable steps from CSE381 Weeks 2–6.

![demo](results/demo.gif)

## Result
**Read 398/400 answers correctly (99.5%) on 20 sheets** · caught 13/15 double or half marks for review · 0 false flags · corner markers found on 20/20 sheets.

| Lighting | Sheets | Answers read correctly |
|---|---|---|
| normal | 4 | 78/80 |
| uneven | 4 | 80/80 |
| shadow | 4 | 80/80 |
| tungsten lamp | 4 | 80/80 |
| dim | 4 | 80/80 |

Item analysis (`results/item_analysis.csv`, `results/facility.png`): facility per question ranged
from 0.50 to 0.90 on this class.

## How to run
```bash
git clone https://github.com/abdelrahmanali29/Computer-Vision---235779
cd Computer-Vision---235779/02-bubble-sheet-grader
pip install -r requirements.txt
python grade.py --template results/blank_sheet.png          # printable sheet
python grade.py --input data/samples --key data/answer_key.txt --out results/run
```
Full walkthrough: `notebook.ipynb` (Google Colab).

## Pipeline (design answer)
**(a) Stages**
1. Downscale to 1000 px → gray → Gaussian blur 5×5 → adaptive threshold (block 51, C = 10)
2. Corner markers: contours that are square (4 vertices at ε = 2 %), solid (≥ 90 % of hull), the right size → keep the 4 outermost
3. Homography: 4 marker centres → known template positions → `warpPerspective` to 1240×1754
4. Adaptive **mean** threshold on the flat sheet (block 75, C = 25, inverted) after a 3×3 Gaussian blur
5. Bubbles: external contours with area 0.5–1.6 × π(R+1)² and circularity ≥ 0.7, snapped to the nearest template bubble (within R)
6. Fill ratio: fraction of ink pixels inside a disc of radius 0.75 R
7. Decision: ratio ≥ 0.55 = marked, 0.30–0.55 = unclear → one mark = its letter; two or more = MULTI; an unclear one = AMBIG; none = BLANK
8. Score against the key (MULTI / AMBIG never score) → `scores.csv`; facility per question → `item_analysis.csv`

**(b) Why each stage**
1. Markers are found on a small, blurred copy so paper texture and noise don't create false contours; a local threshold copes with uneven light (Lecture 2).
2. Square, solid, right-sized contours are what printed markers look like, so other marks are rejected (Lecture 4).
3. The sheet is a plane, so 4 marker centres give one homography that maps every photo onto the same template (Lecture 6).
4. A threshold on the flat sheet separates ink from paper under shadows and coloured light; a large mean window is needed so a filled bubble is compared with the paper around it, not with itself (Lecture 2).
5. Detecting the real bubble positions corrects small warp errors before measuring (Lecture 4).
6. Measuring inside the printed outline stops the outline itself from counting as a mark.
7. Two thresholds separate clear marks from half marks, so unclear answers go to a human instead of being guessed.
8. Facility shows which questions were too easy or too hard for the class.

**(c) Failure + fix**
- **Filled bubbles read as empty (first run, about 55 % correct).** With a Gaussian-weighted adaptive threshold, the window was smaller than a filled bubble. The bubble's dark interior was compared with itself, so only its rim survived and the fill ratio stayed low. *Fix:* a **mean** threshold with a 75 px block, large enough to be dominated by paper. The whole mark comes out as ink: 398/400 (99.5 %).
- **Still open:** 2 of 15 double / half marks were not flagged, and 2 answers on normal-light sheets were misread. Light pencil in dim light sits close to the thresholds. *Next fix:* tune `FILLED` / `FAINT` on more validation sheets, and ask students to use a dark pen.

## Catalog brief → what was done
| Brief item | Done |
|---|---|
| Homography rectification using corner markers | ✅ `find_markers` + `rectify`: markers found on 20/20 sheets |
| Adaptive threshold, bubble contours, fill ratio | ✅ `binarize`, `detect_bubbles`, `fill_ratios`: 398/400 answers correct |
| Score against an answer key + item analysis | ✅ `scores.csv`, `item_analysis.csv` (facility 0.50–0.90) |
| Answer-sheet template | ✅ designed in code (`src/template.py`), 20 test sheets |
| Flag multiple / ambiguous marks for review | ✅ MULTI / AMBIG, orange boxes: 13/15 caught, 0 false flags |

## Data
The answer-sheet template is designed in code (`src/template.py`). The 20 test sheets are **generated**
(`src/synth.py`): simulated students of different skill fill 20 questions (A–E) in pen or pencil, including
blanks (3 %), double marks (3 %) and half marks (4 %). Each sheet is photographed at an angle (rotation up to
±8°, perspective) under one of five lights: normal, uneven, a hard shadow, a tungsten lamp and dim. Because
every true answer is known, accuracy is measured exactly. Real sheets work with the same commands.

## Files
| File | Role |
|---|---|
| `src/template.py` | sheet layout: markers, bubble positions, blank template |
| `src/grader.py` | markers, rectification, threshold, bubbles, fill ratios, decisions, scoring, item analysis |
| `src/synth.py` | test-sheet generator with ground truth |
| `grade.py` | command-line tool |
| `notebook.ipynb` | Colab walkthrough, evaluation, item analysis |

## What I learned
The threshold window has to be larger than the thing being measured: a Gaussian window smaller than a bubble
turned every filled bubble into a hollow ring and dropped accuracy to about 55 %. Flagging unclear answers
for a human is better than guessing, because one wrong automatic mark costs a student more than a manual check.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
