# =====================================================================
# TRAINING A DIABETIC RETINOPATHY DETECTION MODEL
# Run this on Kaggle (free GPU), not on your PC.
#
# Kaggle setup:
#   1. Create a new Notebook on kaggle.com
#   2. "Add Input" -> search "aptos2019-blindness-detection" -> add it
#   3. Session options -> Accelerator -> GPU T4 x2, Internet -> On
#   4. Paste this code into a cell
#   5. Use "Save Version" -> "Save & Run All (Commit)"
#   6. When finished, download "retina_model.pth" from the Output tab
# =====================================================================

# !pip install -q timm      # uncomment if timm is not installed

import os
import glob
import pandas as pd
import torch
import torch.nn as nn
import timm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import cohen_kappa_score, accuracy_score

# ---------------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------------
# Automatically find where Kaggle mounted the competition data
found = glob.glob("/kaggle/input/**/train.csv", recursive=True)
print("train.csv found at:", found)
if not found:
    raise SystemExit("Data not found: add the APTOS competition "
                     "with 'Add Input' in the right panel.")
DATA_DIR = os.path.dirname(found[0])

IMAGE_SIZE = 224          # images are resized to 224 x 224 pixels
EPOCHS = 4                # the best score usually comes around epoch 3
BATCH_SIZE = 32           # number of images processed at the same time
LEARNING_RATE = 1e-4      # the "η" in the gradient descent formula
OUTPUT_PATH = "/kaggle/working/retina_model.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Running on:", DEVICE)

# ---------------------------------------------------------------------
# 2. Data: each image + its grade given by a doctor (0 to 4)
# ---------------------------------------------------------------------
df = pd.read_csv(f"{DATA_DIR}/train.csv")   # columns: id_code, diagnosis
print(df["diagnosis"].value_counts().sort_index())

# Keep 20% of the images that the model will NEVER see during training:
# this is the test set used to measure the real score.
train_df, test_df = train_test_split(
    df, test_size=0.2, stratify=df["diagnosis"], random_state=42
)

# Small random variations (flip, rotation, brightness) during training
# help the model generalize instead of memorizing.
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class RetinaImages(Dataset):
    def __init__(self, table, transform):
        self.table = table.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        row = self.table.iloc[i]
        path = f"{DATA_DIR}/train_images/{row['id_code']}.png"
        image = Image.open(path).convert("RGB")
        return self.transform(image), int(row["diagnosis"])


train_loader = DataLoader(RetinaImages(train_df, train_transform),
                          batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
test_loader = DataLoader(RetinaImages(test_df, test_transform),
                         batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

# ---------------------------------------------------------------------
# 3. Model: EfficientNet-B0 pretrained on millions of everyday photos
#    (transfer learning). Only the last layer is replaced so that it
#    outputs 5 scores (grades 0 to 4).
# ---------------------------------------------------------------------
model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=5)
model = model.to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"Number of trainable parameters: {n_params:,}")

loss_fn = nn.CrossEntropyLoss()   # loss = -log(P(correct grade))
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)


def evaluate():
    model.eval()
    true_labels, predictions = [], []
    with torch.no_grad():
        for images, grades in test_loader:
            scores = model(images.to(DEVICE))
            predictions += scores.argmax(1).cpu().tolist()
            true_labels += grades.tolist()
    acc = accuracy_score(true_labels, predictions)
    # Quadratic weighted kappa: the official metric of this competition.
    # Closer to 1 = closer to the doctors' opinion.
    kappa = cohen_kappa_score(true_labels, predictions, weights="quadratic")
    return acc, kappa


# ---------------------------------------------------------------------
# 4. Training loop: predict -> measure the error -> correct the weights
# ---------------------------------------------------------------------
best_kappa = -1
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    for images, grades in train_loader:
        images, grades = images.to(DEVICE), grades.to(DEVICE)

        scores = model(images)            # 1. the model guesses
        loss = loss_fn(scores, grades)    # 2. measure the error

        optimizer.zero_grad()
        loss.backward()                   # 3. compute the gradients
        optimizer.step()                  # 4. W = W - η × gradient

        total_loss += loss.item()

    acc, kappa = evaluate()
    print(f"Epoch {epoch}/{EPOCHS} | mean loss {total_loss/len(train_loader):.3f}"
          f" | test accuracy {acc:.1%} | kappa {kappa:.3f}")

    if kappa > best_kappa:   # keep only the best version
        best_kappa = kappa
        torch.save(model.state_dict(), OUTPUT_PATH)

print(f"Done. Best kappa: {best_kappa:.3f}")
print(f"Download '{os.path.basename(OUTPUT_PATH)}' from the Output tab.")
