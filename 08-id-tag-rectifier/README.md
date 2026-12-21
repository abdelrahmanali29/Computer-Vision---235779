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
| dim backlight | 0.247 → 0.457 ⚠️ | 100
