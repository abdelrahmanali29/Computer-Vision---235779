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
| 04 | [Ring-Road Lane Detector](04-lane-detector) | 1 | Canny, trapezoid ROI, HoughLinesP, slope split, temporal smoothing | lines correct in 83–94% of frames, departure-warning recall 0.97–0.98 | ✅ done |
| 05 | [Sports Court Line Detector & Top-Down View](05-court-line-detector) | 1 | HSV segmentation, HoughLines, template matching, homography | court matched 12/12, corner error 0.48 px, players within 3.3 cm | ✅ done |
| 06 | [Landmark & Campus Panorama Stitcher](06-panorama-stitcher) | 1 | SIFT/ORB, ratio test, RANSAC, multi-band blending | 3- and 5-photo series stitched (order auto-found), error 2.56 / 0.34 px, SIFT AUC 0.977 | ✅ done |
| 07 | [Multi-Exposure HDR Fusion](07-hdr-fusion) | 2 | Debevec response, weighted merge, ghost removal, Reinhard tone-mapping | 125,000:1 scene merged to 0.03–0.06 stops error; ghost error cut 5× | ✅ done |
| 08 | [Pilgrim ID & Luggage-Tag Rectifier](08-id-tag-rectifier) | 2 | homography, white balance, CLAHE, local threshold, Tesseract OCR | 16/16 cards rectified; OCR error 0.48 → 0.175, names read 31% → 88% | ✅ done |
| 09 | [Fruit & Produce Sizer](09-fruit-sizer) | 2 | chessboard calibration, solvePnP, Otsu segmentation, plane back-projection | calibration RMS 0.09 px; 61/61 fruits sized to 1.3 mm (2.0 %) mean error; ripeness 20/20 | ✅ done |
| 10 | [Crop Leaf-Disease Classifier](10-leaf-disease-classifier) | 3 | colour/texture features + kNN, MobileNetV2 transfer learning, Gradio | MobileNetV2 92.5% vs kNN 79.2% on 596 test leaves (+13.3 points) | ✅ done |
## Repo rules followed
README per project · exact versions in `requirements.txt` · `.gitignore` (no datasets/caches) ·
≥ 2 code files per project · MIT license · no keys, passwords or personal data (ID images are redacted).

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University (Prof. Ghada Abdelhady)
