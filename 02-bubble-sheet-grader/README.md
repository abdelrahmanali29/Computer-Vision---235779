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
4. Adaptive **mean** threshold on the flat sheet (block
