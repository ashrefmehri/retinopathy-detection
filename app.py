# =====================================================================
# LOCAL APP: upload a retina photo -> the model predicts the grade
# Runs on your PC (no GPU needed).
#
# Setup (once):
#   pip install -r requirements.txt
#
# Run:
#   1. Put "retina_model.pth" (downloaded from Kaggle) in this folder
#   2. python app.py
#   3. Open http://127.0.0.1:7860 in your browser
#
# WARNING: learning project only. This model is not clinically
# validated and must never be used to diagnose anyone.
# =====================================================================

import torch
import timm
import gradio as gr
from torchvision import transforms

MODEL_PATH = "retina_model.pth"
IMAGE_SIZE = 224
GRADES = [
    "0 - No retinopathy",
    "1 - Mild",
    "2 - Moderate",
    "3 - Severe",
    "4 - Proliferative",
]

# Rebuild the same architecture, then load the learned weights
model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=5)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()   # inference mode: weights are frozen

# Exactly the same preprocessing as the test set on Kaggle
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def predict(image):
    if image is None:
        return {}
    x = transform(image.convert("RGB")).unsqueeze(0)   # image -> numbers
    with torch.no_grad():
        scores = model(x)                          # the big formula
        probs = torch.softmax(scores, dim=1)[0]    # scores -> percentages
    return {GRADES[k]: float(probs[k]) for k in range(5)}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Fundus photo"),
    outputs=gr.Label(num_top_classes=5, label="Model prediction"),
    title="Diabetic Retinopathy Detection (prototype)",
    description="Learning project. Not for real medical diagnosis.",
)

if __name__ == "__main__":
    demo.launch()
