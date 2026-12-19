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
**Read XX/400 answers correctly (XX%) on 20 sheets** · flagged XX/XX double or half marks · XX false flags.

| Lighting | Sheets | Answers read correctly |
|---|---|---|
| normal | 4 | XX |
| uneven | 4 | XX |
| shadow | 4 | XX |
| tungsten lamp | 4 | XX |
| dim | 4 | XX |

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
4. Adaptive threshold on the flat sheet (block 51, C = 25, inverted)
5. Bubble contours: bubble-sized area, circularity ≥ 0.7, snapped to the nearest template bubble
6. Fill ratio = ink fraction inside a disc of 0.75 R
7. Decision: ≥ 0.55 = marked; 0.30–0.55 = unclear → one mark = letter, 2+ marks = MULTI, unclear = AMBIG, none = BLANK
8. Compare with the key → score per student; facility per question (share answering correctly)

**(b) Why each stage**
1. A local threshold copes with shadows across the sheet, which a single global threshold cannot (Lecture 2).
2. The markers are the only large solid squares on the page, so shape tests find them without any clicks.
3. The sheet is a plane, so one homography from 4 points maps every bubble to a known position (Lecture 6).
4. A high C keeps real pen/pencil marks and drops paper texture and noise.
5. Contour detection corrects small warp errors, because each bubble's real centre is used.
6. Measuring inside the printed outline means the outline and the letter do not count as a mark.
7. Two thresholds (like Canny's hysteresis) separate clear marks from half marks, so unclear cases go to a human.
8. Facility shows which questions were too easy or too hard; it is the standard item-analysis number.

**(c) Failure + fix**
- *Failure:* light pencil in dim light drops below the ink threshold and reads as BLANK. A marker that is covered or outside the frame stops the whole sheet.
- *Fix:* ask for dark pen, keep all 4 markers in the frame, and tune `FILLED`/`FAINT` on a few validation sheets. Flagging sends borderline answers to a human instead of guessing.

## Catalog brief → what was done
| Brief item | Done |
|---|---|
| Homography-rectify using 4 corner markers | ✅ `find_markers` + `rectify` |
| Adaptive threshold → bubble contours → fill ratio | ✅ `binarize`, `detect_bubbles`, `fill_ratios` |
| Answer key → per-student score + item analysis (facility) | ✅ `scores.csv`, `item_analysis.csv` |
| Self-designed template, 10–20 filled sheets | ✅ template in `src/template.py`; 20 sheets (see *Data*) |
| Stretch: flag multiple / ambiguous marks for review | ✅ MULTI / AMBIG, orange boxes in the graded images |

## Data
The template is designed in code (`python grade.py --template ...` prints it). The 20 filled
sheets are **generated** (`src/synth.py`): simulated students of different skill fill the sheet
in pen or pencil, with some blanks, double marks and half marks, and each sheet is "photographed"
at an angle under normal, uneven, shadow, tungsten or dim light. Because every mark is known,
reading accuracy is measured exactly. Real sheets can be printed, filled and graded with the
same commands.

## Files
| File | Role |
|---|---|
| `src/template.py` | sheet layout + printable template |
| `src/grader.py` | the grading pipeline |
| `src/synth.py` | test-sheet generator with ground truth |
| `grade.py` | command-line grader |
| `notebook.ipynb` | Colab walkthrough, evaluation, item analysis |

## What I learned
XX

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
