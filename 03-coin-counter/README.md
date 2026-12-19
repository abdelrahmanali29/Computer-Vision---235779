# 03 · Egyptian Coin Counter & Sorter

Counts and sorts Egyptian coins from one overhead photo and reports the total in EGP.
A bank-size card in the frame gives the scale (pixels per mm) and a white reference; coins are
found with HoughCircles, each radius is refined on the coin's edge, and every coin is sorted
by its **diameter in mm** plus a **colour check** (silver / gold / two-tone).

**Why:** counting a pile of coins is a classic, fully explainable vision task — and Egyptian
coins differ by only 2 mm, so it needs real measurement, not just "big vs small".

![demo](results/demo.gif)

## Result
**Exact total on XX/15 photos** · detected XX/XX coins (XX false detections) ·
denomination accuracy **XX% with size + colour vs XX% with size only** · mean diameter error XX mm.

| Lighting | Photos | Coins sorted correctly |
|---|---|---|
| normal | 3 | XX |
| uneven | 3 | XX |
| tungsten lamp | 3 | XX |
| shadow | 3 | XX |
| dim | 3 | XX |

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

The new 1-pound coin is the same size as 25 piastres, so size alone cannot separate them — that
is why the colour check is needed.

## Pipeline (design answer)
**(a) Stages**
1. Reference card: Otsu threshold → largest 4-sided contour with aspect 85.60 / 53.98 → px per mm from both sides
2. White balance: scale each channel so the card is neutral grey (white-patch)
3. Gray → Gaussian blur 9×9 (σ = 2) → `HoughCircles` (gradient method; radius limits and `minDist` from px/mm)
4. Refine each radius: strongest Sobel edge along 72 rays → median
5. Diameter (mm) = 2r / (px per mm)
6. Colour: median HSV saturation in the centre (< 0.45 r) and the ring (0.72–0.92 r); > 60 = gold
7. Denomination: silver → 25 PT; gold centre + silver ring → 1 EGP; all gold → 21 mm new 1 EGP / 23 mm 50 PT → sum the values

**(b) Why each stage**
1. Coins differ by only 2 mm, so pixels must be converted to millimetres; a known object in the frame does it whatever the camera height.
2. Under a warm lamp silver looks gold; the card is known to be neutral, so dividing by its colour removes the cast (Lecture 6, white balance).
3. Blur removes texture and noise so only coin rims vote; Hough voting still finds touching or partly shadowed coins (Lecture 4).
4. Hough's radius is coarse (a few pixels ≈ 1 mm here); the median of 72 edge positions is far more precise.
5. Millimetres can be compared directly with the official coin sizes.
6. Saturation separates brass from nickel independently of brightness, so it works in shadow and dim light (Lecture 1, HSV).
7. Size and colour together separate all four coins; size alone cannot tell 25 PT from the new 1 EGP.

**(c) Failure + fix**
- *Failure:* XX (filled in from the results)
- *Fix:* XX

## Catalog brief → what was done
| Brief item | Done |
|---|---|
| Gaussian blur → HoughCircles | ✅ `detect_coins` |
| Radius-based binning calibrated against a reference object in frame | ✅ card → px/mm → diameter in mm (`find_card`, `refine_radius`) |
| Total value | ✅ `count_coins` → `results/counts.csv` |
| Photos of coins on a plain background, varied counts and arrangements | ✅ 15 photos, 5–15 coins each, 3 with touching coins (see *Data*) |
| Stretch: colour/texture check for similar-sized denominations | ✅ saturation-based silver/gold/bimetal check + size-only ablation |

## Data
The 15 test photos are **generated** (`src/synth.py`): coins are drawn at their real relative
diameters and metal colours (with light from one side, reeded edges, a numeral and soft
shadows), scattered on a table with a grey bank-size card, under normal, uneven, tungsten,
shadow and dim light; the last 3 photos have coins touching each other. The coins do not copy
the real coin designs. Because every coin's position and type is known, detection and sorting
are measured exactly. Real photos work with the same command.

## Files
| File | Role |
|---|---|
| `src/coins.py` | coin sizes, colours, values; card size |
| `src/counter.py` | the counting pipeline |
| `src/synth.py` | test-photo generator with ground truth |
| `count.py` | command-line counter |
| `notebook.ipynb` | Colab walkthrough, evaluation, ablation |

## What I learned
XX

## Sources (coin specifications)
- [Egyptian pound — Wikipedia](https://en.wikipedia.org/wiki/Egyptian_pound) (25 PT, 1 EGP 2005)
- [Egypt 50 piastres 2007–2025 — uCoin](https://en.ucoin.net/coin/egypt-50-piastres-2007-2025/?tid=5222)
- [1 Pound 2026 — Numista](https://numista.com/577922)

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
