# 10 · Crop Leaf-Disease Classifier

Classifies tomato leaf photos into 9 diseases + healthy, and compares two approaches on the same test set: a
classical baseline (hand-made colour and texture features + kNN) and transfer learning (an ImageNet-trained
MobileNetV2 kept frozen, with only a new final layer trained). A small Gradio web demo runs both.

**Why:** early, cheap disease identification from a phone photo helps farmers act before a crop is lost.
The interesting question is how much a pretrained network gains over features designed by hand, and where
both fail.

![demo](results/demo.gif)

## Result
**MobileNetV2 transfer learning 92.5 % vs kNN baseline 79.2 % on 596 held-out PlantVillage tomato photos (+13.3 points; macro F1 0.925 vs 0.790)**

| Model (test set, 596 photos, 10 classes) | Accuracy | Macro precision | Macro recall | Macro F1 | Errors |
|---|---|---|---|---|---|
| kNN baseline (colour + texture) | 79.2 % | 0.791 | 0.793 | 0.790 | 124 |
| **MobileNetV2, frozen + new head** | **92.5 %** | **0.926** | **0.925** | **0.925** | **45** |

| kNN ablation (k chosen on validation) | k | Test accuracy |
|---|---|---|
| colour + texture, not scaled | 3 | 55.0 % |
| texture only | 9 | 58.6 % |
| colour only | 9 | 73.0 % |
| colour + texture, scaled (final) | 1 | 79.2 % |

| Class | kNN precision / recall | MobileNetV2 precision / recall |
|---|---|---|
| bacterial spot | 0.812 / 0.867 | 0.917 / 0.917 |
| early blight | 0.681 / 0.533 | 0.844 / 0.900 |
| healthy | 0.983 / 0.950 | 0.968 / 1.000 |
| late blight | 0.724 / 0.700 | 0.932 / 0.917 |
| leaf mold | 0.823 / 0.850 | 0.966 / 0.933 |
| mosaic virus | 0.812 / 0.929 | 0.965 / 0.982 |
| septoria spot | 0.703 / 0.750 | 0.949 / 0.933 |
| spider mites | 0.694 / 0.717 | 0.883 / 0.883 |
| target spot | 0.846 / 0.733 | 0.850 / 0.850 |
| yellow leaf curl | 0.831 / 0.900 | 0.982 / 0.933 |

Most confused pairs (both models): target spot ↔ spider mites, early blight ↔ late blight.
Confusion matrices: `results/confusion_matrices.png`.

## How to run
```bash
git clone https://github.com/abdelrahmanali29/Computer-Vision---235779
cd Computer-Vision---235779/10-leaf-disease-classifier
pip install -r requirements.txt
python classify.py --input data/samples --models results/models
python app.py                       # Gradio web demo
```
Training and evaluation (downloads the PlantVillage tomato folders): `notebook.ipynb` (Google Colab, T4 GPU).

## Pipeline (design answer)
**(a) Stages**
1. Data: PlantVillage tomato, 10 classes, up to 400 photos each (3,973), stratified split 70 / 15 / 15 (2,781 / 596 / 596)
2. Leaf mask: Otsu on HSV saturation → largest blob, filled
3. Classical features (58): HSV histograms (18 / 8 / 8 bins) + LAB mean / std on the leaf; LBP (uniform, P = 8, R = 1, 10 bins); GLCM contrast / homogeneity / energy / correlation (distances 1 and 3, 4 angles, 32 grey levels)
4. kNN: StandardScaler → kNN (distance-weighted), k from {1, 3, 5, 7, 9, 15, 25} chosen on validation (k = 1)
5. MobileNetV2 (ImageNet weights), frozen; 224 × 224 ImageNet-normalised input → 1280-number feature per photo
6. New head: one linear layer 1280 → 10 (12,810 trained parameters; 2.2 M frozen), Adam lr 1e-3, weight decay 1e-4, batch 128, 150 epochs, best validation epoch kept (130, 92.3 %)
7. Test set: accuracy, macro precision / recall / F1, per-class precision / recall, confusion matrices

**(b) Why each stage**
1. A stratified split with a capped class size keeps every disease equally represented, so accuracy is not driven by the largest class; the test set is used once, at the end.
2. The leaf is more saturated than the plain background, so the same Otsu-on-saturation mask as in Project 9 keeps background pixels out of the features.
3. Diseases show as colour changes (yellowing, brown lesions) and texture (spots, mould), so the features describe exactly those.
4. kNN measures plain distances, so every feature must be on the same scale; k is a hyper-parameter, so it is chosen on validation, not test (Lecture 7).
5. A network trained on 1.2 M ImageNet photos has already learned edges, spots and textures; reusing it needs no large dataset (Lecture 7).
6. Training only the last layer on frozen features takes seconds and cannot overfit the backbone on 2,781 photos.
7. Accuracy alone hides which classes fail; precision / recall per class and the confusion matrix show it (Lecture 7).

**(c) Failures + fixes**
- **Unscaled kNN: 55.0 %.** GLCM contrast values run into the hundreds while histogram values are fractions, so one feature decided every distance. *Fix:* StandardScaler, which gave 79.2 %.
- **Look-alike diseases.** Target spot vs spider mites and early vs late blight both show small dark spots and brown patches. Hand-made features cannot separate them well (early blight recall 0.53). *Fix:* MobileNetV2 features roughly halve these confusions (early blight recall 0.90). The remaining errors are mostly these same pairs.
- **Outside the training data: confident and wrong.** In the Gradio demo, a web photo of a **healthy** tomato sprig (several leaflets, pure white background) was classified **late blight** by both models, by MobileNetV2 with 98 % confidence. Every PlantVillage photo is one leaflet on a grey lab background, so this photo is unlike anything in training, and the confidence score is meaningless there. *Next fix:* train on field photos with real backgrounds (e.g. the PlantDoc dataset) and add background augmentation. The demo states that it is for lab-style photos.

## Catalog brief → what was done
| Brief item | Done |
|---|---|
| Classical baseline: colour / texture features + kNN | ✅ 58 features, scaled kNN: 79.2 % (with ablation) |
| MobileNetV2 transfer learning (frozen backbone + new head) | ✅ 92.5 % with 12,810 trained parameters |
| PlantVillage-style public dataset | ✅ PlantVillage tomato, 10 classes, 3,973 photos |
| Report the accuracy delta | ✅ +13.3 points on the same 596 test photos |
| Confusion matrix + precision / recall (Lecture 7) | ✅ both models, per class |
| Stretch: Gradio demo | ✅ `app.py`, run live in Colab; not deployed to Hugging Face Spaces |

## Data
Photos come from the public **PlantVillage** dataset (Mohanty, Hughes & Salathé, "Using deep learning for
image-based plant disease detection", *Frontiers in Plant Science* 7, 2016, doi:10.3389/fpls.2016.01419;
repository: github.com/spMohanty/PlantVillage-Dataset). Only the 10 tomato folders are downloaded, by the
notebook; the dataset is **not** stored in this repo. Of 18,160 tomato photos, up to 400 per class are
used (mosaic virus has only 373). `results/split.csv` lists exactly which photos went into train / val / test.
`data/samples/` holds 10 test-set leaves (one per class) for the command-line tool and the demo.

## Files
| File | Role |
|---|---|
| `src/data.py` | partial download of the tomato folders, class names, capped stratified split |
| `src/features.py` | leaf mask, colour features, LBP + GLCM texture features |
| `src/deep.py` | frozen MobileNetV2 feature extractor, new head training, save / load |
| `classify.py` | command-line tool: both models on a folder of photos |
| `app.py` | Gradio web demo (stretch) |
| `results/models/` | trained kNN (`knn.joblib`) and head (`head.pt`) |
| `notebook.ipynb` | Colab walkthrough: data, both models, evaluation, demo |

## What I learned
A network pretrained on everyday photos beat hand-designed colour and texture features by 13 points while
training only 12,810 numbers, and both made their mistakes on the same look-alike diseases. But 92 % on lab
photos said nothing about real use: a healthy leaf from the web was called late blight with 98 % confidence,
so test accuracy only holds for photos like the test set.

## Built with
Python · PyTorch · torchvision · scikit-learn · scikit-image · OpenCV · Gradio — CSE381 Computer Vision, MSA University
