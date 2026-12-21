# 07 · Multi-Exposure HDR Fusion for Harsh Desert Lighting

Egyptian outdoor scenes combine blinding sun and deep shade in one frame — far more than one exposure
can hold. This tool merges a bracket of exposures into a **high-dynamic-range radiance map** (linearize →
weighted merge) and tone-maps it back to a displayable 8-bit image, with **ghost removal** for things
that move between exposures.

**Why:** one photo of a sunny street either burns out the sky or crushes the shade to black; the merge
recovers both — and it only works if pixels are combined as light, not as codes (Lecture 6).

![demo](results/demo.gif)

## Result
**A ≈ 125,000 : 1 scene merged from 5 exposures with 0.03–0.06 stops error · merging raw codes is ~4× worse (0.125 stops) · ghost removal cuts the error on a walking person 5× (0.384 → 0.075 stops)**

**Linearization ablation** (median |log₂(estimate / true radiance)|, in stops):

| Scene | Exposures | Raw codes (the trap) | Gamma 2.2 guess | Debevec calibrated |
|---|---|---|---|---|
| street | 5 | 0.125 | **0.031** | 0.058 |
| street | 3 | 0.143 | 0.048 | **0.048** |
| courtyard | 5 | 0.127 | **0.031** | 0.033 |
| courtyard | 3 | 0.144 | 0.048 | **0.035** |

**One exposure vs HDR** (clipped = pixels at ≤ 5 or ≥ 250; detail = correlation of output brightness with the true texture):

| Scene | Output |
