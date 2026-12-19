# Computer Vision Portfolio — CSE381 (MSA University)

Ten computer-vision projects from the CSE381 Capstone & Portfolio Project Catalog,
built with Python + OpenCV and run on Google Colab. Each folder is self-contained:
its own README (what, why, demo, how to run, key result), `requirements.txt`,
code in `src/`, and a Colab notebook.

| # | Project | Tier | Main techniques | Key result | Status |
|---|---|---|---|---|---|
| 01 | [Document & ID Scanner](01-document-scanner) | 1 | Canny, contours, Hough, homography, adaptive threshold | 27/30 corners within 20 px (median 1.6 px) | ✅ done |
| 02 | [Bubble-Sheet Exam Grader](02-bubble-sheet-grader) | 1 | homography, adaptive threshold, contours | 398/400 answers read correctly (99.5%), 0 false flags | ✅ done |
| 03 | [Egyptian Coin Counter & Sorter](03-coin-counter) | 1 | reference card scale, HoughCircles, HSV colour check | exact total on 15/15 photos, 165/165 coins sorted (size only: 70%) | ✅ done |
|04 | Ring-Road Lane Detector | 1 | Canny, ROI mask, HoughLinesP, temporal smoothing | – | planned |
| 05 | Sports Court Line Detector & Top-Down View | 1 | colour mask, Hough, homography | – | planned |
| 06 | Landmark & Campus Panorama Stitcher | 1 | SIFT/ORB, ratio test, RANSAC, blending | – | planned |
| 07 | Multi-Exposure HDR Fusion | 2 | linearization, weighted merge, tone mapping | – | planned |
| 08 | ID & Luggage-Tag Rectifier | 2 | homography, white balance, CLAHE, OCR | – | planned |
| 09 | Fruit & Produce Sizer | 2 | camera calibration, segmentation, metric measurement | – | planned |
| 10 | Crop Leaf-Disease Classifier | 3 | kNN baseline, MobileNetV2 transfer learning | – | planned |

## Repo rules followed
README per project · exact versions in `requirements.txt` · `.gitignore` (no datasets/caches) ·
≥ 2 code files per project · MIT license · no keys, passwords or personal data (ID images are redacted).

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University (Prof. Ghada Abdelhady)
