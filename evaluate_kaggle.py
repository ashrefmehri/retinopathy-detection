# =====================================================================
# EVALUATING THE MODEL (v2): where exactly does it make mistakes?
# Run this on Kaggle (GPU), in a NEW notebook.
#
# Kaggle setup:
#   1. New notebook from the APTOS competition page (Code -> New Notebook)
#   2. Right panel -> "Upload" -> upload your retina_model_v2.pth
#      (Kaggle turns it into a small private dataset)
#   3. Session options -> Accelerator -> GPU T4 x2
#   4. Paste this code and run it (no need for Save Version: it's fast)
#
# It uses the SAME 80/20 split and the SAME preprocessing (crop +
# Ben Graham, 384 px) as train_kaggle.py (random_state=42),
# so the test images are ones the model never saw during training.
# =====================================================================

import os
import glob
import numpy as np
import pandas as pd
import torch
import timm
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter, ImageDraw
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, cohen_kappa_score,
                             accuracy_score, roc_auc_score)

INPUT_ROOT = os.environ.get("INPUT_ROOT", "/kaggle/input")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/kaggle/working")
IMAGE_SIZE = 384
GRADES = ["0 No DR", "1 Mild", "2 Moderate", "3 Severe", "4 Proliferative"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------
# 1. Find the data and the model automatically
# ---------------------------------------------------------------------
csv_files = glob.glob(f"{INPUT_ROOT}/**/train.csv", recursive=True)
model_files = glob.glob(f"{INPUT_ROOT}/**/retina_model_v2.pth", recursive=True)
print("train.csv:", csv_files)
print("model:", model_files)
if not csv_files:
    raise SystemExit("APTOS data not found: add the competition with 'Add Input'.")
if not model_files:
    raise SystemExit("retina_model_v2.pth not found: upload it with 'Upload' in the right panel.")
DATA_DIR = os.path.dirname(csv_files[0])

# ---------------------------------------------------------------------
# 2. Rebuild exactly the same test set as during training
# ---------------------------------------------------------------------
df = pd.read_csv(f"{DATA_DIR}/train.csv")
_, test_df = train_test_split(
    df, test_size=0.2, stratify=df["diagnosis"], random_state=42
)
test_df = test_df.reset_index(drop=True)
print(f"Test images: {len(test_df)}")

# Preprocessing — identical to train_kaggle.py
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



transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class RetinaImages(Dataset):
    def __init__(self, table):
        self.table = table

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        row = self.table.iloc[i]
        path = f"{DATA_DIR}/train_images/{row['id_code']}.png"
        return transform(preprocess(Image.open(path))), int(row["diagnosis"])


loader = DataLoader(RetinaImages(test_df), batch_size=32, shuffle=False, num_workers=2)

# ---------------------------------------------------------------------
# 3. Load the model and predict every test image
# ---------------------------------------------------------------------
model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=5)
model.load_state_dict(torch.load(model_files[0], map_location=DEVICE))
model = model.to(DEVICE).eval()

all_probs = []
with torch.no_grad():
    for images, _ in loader:
        all_probs.append(torch.softmax(model(images.to(DEVICE)), dim=1).cpu())
probs = torch.cat(all_probs).numpy()          # [n_images, 5]
y_true = test_df["diagnosis"].to_numpy()
y_pred = probs.argmax(axis=1)

# ---------------------------------------------------------------------
# 4. Global scores
# ---------------------------------------------------------------------
print("\n=== GLOBAL SCORES ===")
print(f"Accuracy:                {accuracy_score(y_true, y_pred):.1%}")
print(f"Quadratic kappa:         {cohen_kappa_score(y_true, y_pred, weights='quadratic'):.3f}")
off_by_more_than_one = np.mean(np.abs(y_true - y_pred) > 1)
print(f"Wrong by 2+ grades:      {off_by_more_than_one:.1%}")

# ---------------------------------------------------------------------
# 5. Confusion matrix: rows = doctor's grade, columns = model's grade
# ---------------------------------------------------------------------
cm = confusion_matrix(y_true, y_pred, labels=range(5))
print("\n=== CONFUSION MATRIX (rows = truth, columns = prediction) ===")
print(pd.DataFrame(cm, index=GRADES, columns=GRADES))

print("\n=== PER GRADE: how many of each grade the model found (recall) ===")
for k in range(5):
    total = cm[k].sum()
    print(f"{GRADES[k]:<16} {cm[k, k]:>4} / {total:<4} = {cm[k, k] / max(total, 1):.1%}")

fig, ax = plt.subplots(figsize=(7, 6))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(5), GRADES, rotation=30, ha="right")
ax.set_yticks(range(5), GRADES)
ax.set_xlabel("Model prediction")
ax.set_ylabel("Doctor's grade (truth)")
ax.set_title("Confusion matrix — APTOS test set")
for i in range(5):
    for j in range(5):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png", dpi=150)
plt.show()

# ---------------------------------------------------------------------
# 6. The medical question: "should this patient see an ophthalmologist?"
#    Referable = grade 2 or more (the usual screening threshold)
# ---------------------------------------------------------------------
def screening_scores(threshold_grade, name):
    truth = y_true >= threshold_grade
    risk = probs[:, threshold_grade:].sum(axis=1)   # P(grade >= threshold)
    pred = risk >= 0.5
    tp = np.sum(pred & truth)
    tn = np.sum(~pred & ~truth)
    fp = np.sum(pred & ~truth)
    fn = np.sum(~pred & truth)
    print(f"\n=== {name} (grade >= {threshold_grade}) ===")
    print(f"Sensitivity (sick patients detected):  {tp / (tp + fn):.1%}  ({tp}/{tp + fn})")
    print(f"Specificity (healthy correctly cleared): {tn / (tn + fp):.1%}  ({tn}/{tn + fp})")
    print(f"Missed sick patients (false negatives):  {fn}")
    print(f"Unnecessary referrals (false positives): {fp}")
    print(f"AUC: {roc_auc_score(truth, risk):.3f}")
    return risk


referable_risk = screening_scores(2, "REFERABLE DR")
screening_scores(1, "ANY DR")

# ---------------------------------------------------------------------
# 7. The most dangerous mistakes: sick patients the model called healthy
# ---------------------------------------------------------------------
missed = test_df[(y_true >= 2) & (referable_risk < 0.5)].copy()
missed["predicted"] = y_pred[missed.index]
missed["risk"] = referable_risk[missed.index]
print(f"\n=== MISSED REFERABLE CASES: {len(missed)} ===")
print(missed.sort_values("risk").head(10).to_string(index=False))
missed.to_csv(f"{OUTPUT_DIR}/missed_cases.csv", index=False)

# ---------------------------------------------------------------------
# 8. Look at the 12 worst misses with your own eyes
# ---------------------------------------------------------------------
worst = missed.sort_values("risk").head(12)
if len(worst):
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, row) in zip(axes.flat, worst.iterrows()):
        ax.imshow(Image.open(f"{DATA_DIR}/train_images/{row['id_code']}.png"))
        ax.set_title(f"{row['id_code']}\ntruth: {row['diagnosis']}  |  model: {row['predicted']}"
                     f"\nrisk: {row['risk']:.0%}", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/worst_misses.png", dpi=100)
    plt.show()

print("\nSaved: confusion_matrix.png, missed_cases.csv and worst_misses.png in the Output tab.")
