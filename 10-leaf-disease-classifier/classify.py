"""Tomato leaf-disease classifier - command line (both models).

  python classify.py --input data/samples --models results/models
"""
import argparse
import csv
import glob
import os

import cv2
import joblib

from src.deep import backbone, embed, load_head, predict_head
from src.features import features

EXT = (".jpg", ".jpeg", ".png")


def main():
    ap = argparse.ArgumentParser(description="Predict tomato leaf disease with MobileNetV2 and the kNN baseline.")
    ap.add_argument("--input", required=True, help="folder of leaf photos")
    ap.add_argument("--models", default="results/models")
    ap.add_argument("--out", default="results/run")
    a = ap.parse_args()

    knn = joblib.load(os.path.join(a.models, "knn.joblib"))["model"]
    head, classes = load_head(os.path.join(a.models, "head.pt"))
    paths = sorted(p for p in glob.glob(os.path.join(a.input, "*")) if p.lower().endswith(EXT))
    probs = predict_head(head, embed(paths, backbone()))

    os.makedirs(a.out, exist_ok=True)
    rows = []
    for p, prob in zip(paths, probs):
        k = knn.predict(features(cv2.imread(p))[None])[0]
        i = int(prob.argmax())
        name = os.path.basename(p)
        print(f"[ OK ] {name:24s} MobileNetV2: {classes[i]} ({prob[i]:.0%}) | kNN: {k}")
        rows.append([name, classes[i], round(float(prob[i]), 3), k])
    with open(os.path.join(a.out, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "mobilenetv2", "confidence", "knn"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
