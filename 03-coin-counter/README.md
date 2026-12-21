# 03 · Egyptian Coin Counter & Sorter

Counts and sorts Egyptian coins from one overhead photo and reports the total in EGP.
A bank-size card in the frame gives the scale (pixels per mm) and a neutral grey reference; coins
are found with HoughCircles, each radius is refined on the coin's edge, and every coin is sorted
by its **diameter in mm** plus a **colour check** (silver / gold / two-tone).

**Why:** counting a pile of coins is a classic, fully explainable vision task — and Egyptian
coins differ by only 2 mm, so it needs real measurement, not just "big vs small".

![demo](results/demo.gif)

## Result
**Exact total on 15/15 photos** · detected 165/165 coins, 0 false detections ·
denomination accuracy **100% with size + colour vs 70.3% with size only** · mean diameter error 0.49 mm.

| Lighting | Photos | Coins sorted correctly |
|---|---|---|
| normal | 3 | 34/34 |
| uneven | 3 | 37/37 |
| tungsten lamp | 3 | 37/37 |
| shadow | 3 | 26/26 |
| dim | 3 | 31/31 |

Size-only ablation: every error (49/49) is a new 21 mm 1-pound coin read as 25 piastres —
the two coins have the same diameter, so only colour can separate them.

*Honest note:* these numbers are on generated photos (see *Data*), and the exposure fix below was
chosen after seeing them; real photos are the true test.

## How to run
```bash
git clone https://github.com/abdelrahmanali29/Computer-Vision---235779
cd Computer-Vision---235779/03-coin-counter
pip install -r requirements.txt
python count.py --input data/samples --out results/run
```
Photograph coins from straight above on a plain surface, with any bank/ID-size card in the frame.
Full walkthrough: `notebook.ipynb` (Google Colab).

## Coins
| Code | Coin | Diameter | Colour |
|---|---|---|---|
| `25PT` | 25 piastres (2008+) | 21 mm | silver (nickel-plated steel) |
| `50PT` | 50 piastres (2007+) | 23 mm | gold (brass-plated steel) |
| `1EGP` | 1 pound (2005+) | 25 mm | bimetallic: gold centre, silver ring |
| `1EGP_new` | 1 pound (2026) | 21 mm | gold (brass-plated steel) |

## Pipeline (design answer)
**(a) Stages**
1. Reference card: Otsu threshold → largest 4-sided contour with aspect 85.60 / 53.98 → px per mm from both sides
2. White balance + exposure: scale each channel so the card reads grey level 200 (white-patch)
3. Gray → Gaussian blur 9×9 (σ = 2) → `HoughCircles` (gradient method, Canny high = 100, accumulator = 30; radius limits and `minDist` from px/mm)
4. Refine each radius: strongest Sobel edge along 72 rays → median
5. Diameter (mm) = 2r / (px per mm)
6. Colour: median HSV saturation in the centre (< 0.45 r) and the ring (0.72–0.92 r); > 60 = gold
7. Denomination: silver → 25 PT; gold centre + silver ring → 1 EGP; all gold → 21 mm new 1 EGP / 23 mm 50 PT → sum the values

**(b) Why each stage**
1. Coins differ by only 2 mm, so pixels must be converted to millimetres; a known object in the frame does it whatever the camera height.
2. The card is a known neutral grey: dividing by its colour removes a lamp's cast (silver would look gold), and scaling it to a fixed level fixes dim exposure (Lecture 6).
3. Blur removes texture and noise so only coin rims vote; Hough voting still finds touching or partly shadowed coins (Lecture 4).
4. Hough's radius is coarse (a few pixels ≈ 1 mm here); the median of 72 edge positions is far more precise.
5. Millimetres can be compared directly with the official coin sizes.
6. Saturation separates brass from nickel independently of brightness (Lecture 1, HSV).
7. Size and colour together separate all four coins; size alone cannot tell 25 PT from the new 1 EGP.

**(c) Failure + fix**
- *Failure (seen in the first run):* in dim photos only 15/31 coins were found. The rims were too weak to pass HoughCircles' internal Canny threshold, so they never voted.
- *Fix:* the card was already used for white balance, so it now also sets the exposure (card scaled to grey 200). After that, dim photos read 31/31.
- *Remaining limits:* diameters read about 0.5 mm small (the edge search lands on the inner side of the dark reeded rim). This is harmless with 2 mm between sizes, but worth calibrating on real coins. Worn or dirty brass loses saturation, and glare on shiny coins can hide a rim. Stacked (overlapping) coins were not tested. The card must be in the frame and not in deep shadow.

## Catalog brief → what was done
| Brief item | Done |
|---|---|
| Gaussian blur → HoughCircles | ✅ `detect_coins` |
| Radius-based binning calibrated against a reference object in frame | ✅ card → px/mm → diameter in mm (`find_card`, `refine_radius`): mean diameter error 0.49 mm |
| Count the coins and report the total value | ✅ exact total on 15/15 photos, 165/165 coins found, 0 false detections |
| Photos of mixed coins with a reference object | ✅ 15 photos, 5 lighting conditions, 3 with touching coins (see *Data*) |
| Extra (beyond the brief): colour check | ✅ silver / gold / two-tone from saturation: 100 % vs 70.3 % with size only |

## Data
The 15 photos are **generated** (`src/synth.py`): 5–15 Egyptian coins per photo (25 PT, 50 PT, 1 EGP and the
new 21 mm 1 EGP, at their real diameters and metal colours, with reeded rims, numerals and soft shadows) on a
dark surface, photographed from above at a random scale of 6.0–7.5 px/mm (camera height), with a bank-size
card rotated up to ±20°. Lighting cycles through normal, uneven, a tungsten lamp, a hard shadow and dim; the
last 3 photos have coins touching edge to edge. Because every coin's position, size and type are known,
counting and sorting are measured exactly. Real photos work with the same command.

## Files
| File | Role |
|---|---|
| `src/coins.py` | coin specifications (diameter, metal, value) and card size |
| `src/counter.py` | card detection, white balance / exposure, HoughCircles, radius refinement, colour check, denomination |
| `src/synth.py` | coin-photo generator with ground truth |
| `count.py` | command-line tool |
| `notebook.ipynb` | Colab walkthrough, evaluation, size-only ablation |

## What I learned
A measurement problem needs a scale in the photo: with only 2 mm between coin sizes, the card's px/mm mattered
more than any detector setting. Size alone was not enough either — the new 21 mm pound is the same size as 25
piastres, so colour had to decide (70.3 % → 100 %).

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
