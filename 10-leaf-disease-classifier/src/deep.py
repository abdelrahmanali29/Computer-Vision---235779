"""Transfer learning: frozen MobileNetV2 (ImageNet) as a feature extractor + a new linear head."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def backbone():
    """MobileNetV2 without its ImageNet classifier: outputs one 1280-number vector per image. Frozen."""
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    m.classifier = nn.Identity()
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval().to(device())


def _load(x):
    return x.convert("RGB") if isinstance(x, Image.Image) else Image.open(x).convert("RGB")


@torch.no_grad()
def embed(items, model, batch=64):
    """items: file paths or PIL images -> (N, 1280) features."""
    out = []
    for i in range(0, len(items), batch):
        x = torch.stack([TF(_load(p)) for p in items[i:i + batch]]).to(device())
        out.append(model(x).cpu())
    return torch.cat(out).numpy()


def train_head(Xtr, ytr, Xva, yva, n_classes, epochs=150, lr=1e-3, wd=1e-4, seed=0):
    """Train only the new layer; keep the epoch with the best validation accuracy."""
    torch.manual_seed(seed)
    head = nn.Linear(Xtr.shape[1], n_classes)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=wd)
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.long)
    Xv, yv = torch.tensor(Xva, dtype=torch.float32), torch.tensor(yva, dtype=torch.long)
    best, best_state, hist = -1.0, None, []
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(Xt))
        for j in range(0, len(Xt), 128):
            idx = perm[j:j + 128]
            loss = F.cross_entropy(head(Xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            tr_loss = F.cross_entropy(head(Xt), yt).item()
            va_loss = F.cross_entropy(head(Xv), yv).item()
            va_acc = (head(Xv).argmax(1) == yv).float().mean().item()
        hist.append((ep + 1, tr_loss, va_loss, va_acc))
        if va_acc > best:
            best, best_state = va_acc, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head.eval(), hist


@torch.no_grad()
def predict_head(head, X):
    return F.softmax(head(torch.tensor(X, dtype=torch.float32)), 1).numpy()


def save_head(head, classes, path):
    torch.save({"state": head.state_dict(), "classes": list(classes), "dim": head.in_features}, path)


def load_head(path):
    d = torch.load(path, map_location="cpu")
    head = nn.Linear(d["dim"], len(d["classes"]))
    head.load_state_dict(d["state"])
    return head.eval(), d["classes"]
