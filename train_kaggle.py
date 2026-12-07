# =====================================================================
# WEEK 3 — TRAINING v2: better images, bigger resolution, rare grades
# Run this on Kaggle with "Save Version -> Save & Run All (Commit)".
#
# What changed vs v1 (and why — see the error analysis of week 2):
#   1. Preprocessing: crop the black border + "Ben Graham" contrast
#      normalization  -> dark / off-color photos look alike
#   2. 384 px instead of 224 px  -> small lesions stay visible
#   3. Class weights in the loss  -> rare grades 3 and 4 count more
#   4. More epochs + cosine learning-rate schedule + mixed precision
#   5. Full medical report at the end (sensitivity, specificity, AUC)
#
# Kaggle setup: APTOS competition data, GPU T4 x2, Internet On.
# Output: retina_model_v2.pth  (download it from the Output tab)
# =====================================================================

import os
import glob
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm
from PIL import Image, ImageFilter, ImageDraw
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (cohen_kappa_score, accuracy_score,
                             confusion_matrix, roc_auc_score)

INPUT_ROOT = os.environ.get("INPUT_ROOT", "/kaggle/input")
CACHE_DIR = os.environ.get("CACHE_DIR", "/kaggle/temp/cache384")
OUTPUT_PATH = os.environ.get("OUTPUT_PATH", "/kaggle/working/retina_model_v2.pth")

IMAGE_SIZE = 384
EPOCHS = int(os.environ.get("EPOCHS", 10))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 16))
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 4))
LEARNING_RATE = 2e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Running on:", DEVICE)

found = glob.glob(f"{INPUT_ROOT}/**/train.csv", recursive=True)
print("train.csv found at:", found)
if not found:
    raise SystemExit("Data not found: add the APTOS competition with 'Add Input'.")
DATA_DIR = os.path.dirname(found[0])


# ---------------------------------------------------------------------
# 1. Preprocessing (the SAME function is used in app.py)
# ---------------------------------------------------------------------
def crop_to_square(image, threshold=10):
    """Remove the black border around the eye and pad to a square."""
    arr = np.asarray(image.convert("RGB"))
    mask = arr.mean(axis=2) > threshold
    if mask.any():
        rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
        arr = arr[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = arr.shape[:2]
    side = max(h, w)
    square = np.zeros((side, side, 3), dtype=np.uint8)
    top, left = (side - h) // 2, (side - w) // 2
    square[top:top + h, left:left + w] = arr
    return Image.fromarray(square)


def ben_graham(image, size):
    """Normalize lighting: subtract a blurred copy to highlight local details."""
    image = image.resize((size, size), Image.LANCZOS)
    blurred = image.filter(ImageFilter.GaussianBlur(radius=size / 30))
    a = np.asarray(image, dtype=np.float32)
    b = np.asarray(blurred, dtype=np.float32)
    out = np.clip(4 * a - 4 * b + 128, 0, 255).astype(np.uint8)
    # keep only the round retina (remove edge artifacts)
    circle = Image.new("L", (size, size), 0)
    margin = int(size * 0.07)
    ImageDraw.Draw(circle).ellipse((margin, margin, size - margin, size - margin), fill=255)
    gray = Image.new("RGB", (size, size), (128, 128, 128))
    return Image.composite(Image.fromarray(out), gray, circle)


def preprocess(image, size=IMAGE_SIZE):
    return ben_graham(crop_to_square(image), size)


# ---------------------------------------------------------------------
# 2. Preprocess every image ONCE and cache it (much faster training)
# ---------------------------------------------------------------------
df = pd.read_csv(f"{DATA_DIR}/train.csv")
print(df["diagnosis"].value_counts().sort_index())
os.makedirs(CACHE_DIR, exist_ok=True)


class CacheBuilder(Dataset):
    def __len__(self):
        return len(df)

    def __getitem__(self, i):
        idc = df.iloc[i]["id_code"]
        out = f"{CACHE_DIR}/{idc}.png"
        if not os.path.exists(out):
            preprocess(Image.open(f"{DATA_DIR}/train_images/{idc}.png")).save(out)
        return 0


start = time.time()
for _ in DataLoader(CacheBuilder(), batch_size=32, num_workers=NUM_WORKERS):
    pass
print(f"Preprocessing done in {time.time() - start:.0f}s")

# ---------------------------------------------------------------------
# 3. Same 80/20 split as v1 (random_state=42) -> fair comparison
# ---------------------------------------------------------------------
train_df, test_df = train_test_split(
    df, test_size=0.2, stratify=df["diagnosis"], random_state=42
)

normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(180, fill=128),   # a retina has no "up"
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    normalize,
])
test_transform = transforms.Compose([transforms.ToTensor(), normalize])


class RetinaImages(Dataset):
    def __init__(self, table, transform):
        self.table = table.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        row = self.table.iloc[i]
        image = Image.open(f"{CACHE_DIR}/{row['id_code']}.png").convert("RGB")
        return self.transform(image), int(row["diagnosis"])


train_loader = DataLoader(RetinaImages(train_df, train_transform),
                          batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, drop_last=True)
test_loader = DataLoader(RetinaImages(test_df, test_transform),
                         batch_size=32, shuffle=False, num_workers=NUM_WORKERS)

# ---------------------------------------------------------------------
# 4. Model + weighted loss (rare grades count more)
# ---------------------------------------------------------------------
PRETRAINED = os.environ.get("PRETRAINED", "1") == "1"   # ImageNet weights (needs Internet On)
model = timm.create_model("efficientnet_b0", pretrained=PRETRAINED, num_classes=5).to(DEVICE)

counts = np.bincount(train_df["diagnosis"], minlength=5)
weights = np.sqrt(counts.sum() / counts)          # softened inverse frequency
weights = weights / weights.mean()
print("Class weights:", np.round(weights, 2))
loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE))

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
use_amp = DEVICE == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)


def predict_all():
    model.eval()
    probs = []
    with torch.no_grad():
        for images, _ in test_loader:
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(images.to(DEVICE))
            probs.append(torch.softmax(logits.float(), dim=1).cpu())
    return torch.cat(probs).numpy()


y_true = test_df["diagnosis"].to_numpy()

# ---------------------------------------------------------------------
# 5. Training loop
# ---------------------------------------------------------------------
best_kappa = -1
for epoch in range(1, EPOCHS + 1):
    start = time.time()
    model.train()
    total = 0.0
    for images, grades in train_loader:
        images, grades = images.to(DEVICE), grades.to(DEVICE)
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", enabled=use_amp):
            loss = loss_fn(model(images), grades)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item()
    scheduler.step()

    y_pred = predict_all().argmax(axis=1)
    acc = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    print(f"Epoch {epoch}/{EPOCHS} | loss {total / len(train_loader):.3f} | "
          f"test acc {acc:.1%} | kappa {kappa:.3f} | {time.time() - start:.0f}s")
    if kappa > best_kappa:
        best_kappa = kappa
        torch.save(model.state_dict(), OUTPUT_PATH)

# ---------------------------------------------------------------------
# 6. Final report with the BEST model (compare with v1!)
# ---------------------------------------------------------------------
model.load_state_dict(torch.load(OUTPUT_PATH, map_location=DEVICE))
probs = predict_all()
y_pred = probs.argmax(axis=1)
GRADES = ["0 No DR", "1 Mild", "2 Moderate", "3 Severe", "4 Prolif."]

print("\n================ FINAL REPORT (best epoch) ================")
print(f"Accuracy: {accuracy_score(y_true, y_pred):.1%}   (v1: 76.5%)")
print(f"Kappa:    {cohen_kappa_score(y_true, y_pred, weights='quadratic'):.3f}   (v1: 0.831)")
cm = confusion_matrix(y_true, y_pred, labels=range(5))
print("\nConfusion matrix (rows = truth, columns = prediction):")
print(pd.DataFrame(cm, index=GRADES, columns=GRADES))
v1_recall = [95.0, 44.6, 78.5, 25.6, 30.5]
print("\nRecall per grade:")
for k in range(5):
    print(f"  {GRADES[k]:<11} {cm[k, k] / max(cm[k].sum(), 1):6.1%}   (v1: {v1_recall[k]}%)")

truth = y_true >= 2
risk = probs[:, 2:].sum(axis=1)
pred = risk >= 0.5
tp, fn = np.sum(pred & truth), np.sum(~pred & truth)
tn, fp = np.sum(~pred & ~truth), np.sum(pred & ~truth)
print("\nReferable DR (grade >= 2):")
print(f"  Sensitivity: {tp / (tp + fn):.1%}   (v1: 87.2%)   missed: {fn} (v1: 38)")
print(f"  Specificity: {tn / (tn + fp):.1%}   (v1: 92.2%)")
print(f"  AUC:         {roc_auc_score(truth, risk):.3f}   (v1: 0.972)")
print(f"\nSaved: {OUTPUT_PATH}")
