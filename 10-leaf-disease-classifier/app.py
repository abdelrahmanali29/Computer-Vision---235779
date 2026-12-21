"""Gradio demo (stretch): upload a tomato leaf photo -> disease prediction from both models.

  python app.py          (or, in Colab: from app import demo; demo.launch())
"""
import glob
import os

import cv2
import gradio as gr
import joblib
import numpy as np

from src.deep import backbone, embed, load_head, predict_head
from src.features import features

MODELS = os.environ.get("MODELS", "results/models")
KNN = joblib.load(os.path.join(MODELS, "knn.joblib"))["model"]
HEAD, CLASSES = load_head(os.path.join(MODELS, "head.pt"))
NET = backbone()
EXAMPLES = sorted(glob.glob("data/samples/*.jpg"))


def predict(img):
    if img is None:
        return {}, ""
    prob = predict_head(HEAD, embed([img], NET))[0]
    bgr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    k = KNN.predict(features(bgr)[None])[0]
    return {c: float(p) for c, p in zip(CLASSES, prob)}, f"kNN baseline (colour + texture): {k}"


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="tomato leaf photo"),
    outputs=[gr.Label(num_top_classes=3, label="MobileNetV2 (transfer learning)"),
             gr.Textbox(label="classical baseline")],
    title="Tomato leaf-disease classifier",
    description="Trained on lab-style PlantVillage photos (one leaf, plain background). "
                "Field photos with clutter are outside what it has seen.",
    examples=EXAMPLES or None,
)

if __name__ == "__main__":
    demo.launch()
