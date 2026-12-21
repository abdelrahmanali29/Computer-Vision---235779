"""PlantVillage tomato leaves: download only the needed folders, cap each class, stratified split."""
import glob
import os
import subprocess

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

REPO = "https://github.com/spMohanty/PlantVillage-Dataset.git"
CROP = "Tomato"
EXT = (".jpg", ".jpeg", ".png")
SHORT = {
    "Bacterial_spot": "bacterial spot", "Early_blight": "early blight", "Late_blight": "late blight",
    "Leaf_Mold": "leaf mold", "Septoria_leaf_spot": "septoria spot",
    "Spider_mites Two-spotted_spider_mite": "spider mites", "Target_Spot": "target spot",
    "Tomato_Yellow_Leaf_Curl_Virus": "yellow leaf curl", "Tomato_mosaic_virus": "mosaic virus",
    "healthy": "healthy",
}


def download(root="datasets/plantvillage", crop=CROP):
    """Partial clone: fetch only raw/color/<crop>___* (a few hundred MB instead of the 2 GB repo)."""
    color = os.path.join(root, "raw", "color")
    if glob.glob(os.path.join(color, f"{crop}___*")):
        return color
    subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", "--depth", "1", REPO, root], check=True)
    subprocess.run(["git", "-C", root, "config", "core.sparseCheckout", "true"], check=True)
    with open(os.path.join(root, ".git", "info", "sparse-checkout"), "w") as f:
        f.write(f"/raw/color/{crop}___*/\n")
    subprocess.run(["git", "-C", root, "checkout", "master"], check=True)
    return color


def short(folder):
    key = folder.split("___", 1)[1]
    return SHORT.get(key, key.replace("_", " ").strip().lower())


def build_index(color_dir, crop=CROP, per_class=400, seed=10):
    """Up to `per_class` random photos per class, split 70 / 15 / 15 (stratified)."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in sorted(glob.glob(os.path.join(color_dir, f"{crop}___*"))):
        files = sorted(f for f in os.listdir(d) if f.lower().endswith(EXT))
        pick = rng.choice(len(files), size=min(per_class, len(files)), replace=False)
        for i in sorted(pick):
            rows.append(dict(path=os.path.join(d, files[i]), label=short(os.path.basename(d))))
    df = pd.DataFrame(rows)
    tr, rest = train_test_split(df.index, test_size=0.30, stratify=df.label, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=df.label[rest], random_state=seed)
    df["split"] = "train"
    df.loc[va, "split"] = "val"
    df.loc[te, "split"] = "test"
    return df
