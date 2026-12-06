# =====================================================================
# LOCAL APP v0.2: upload a retina photo -> predicted grade,
# a traffic-light recommendation and a Grad-CAM heatmap.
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

import numpy as np
import torch
import torch.nn.functional as F
import timm
import gradio as gr
from PIL import Image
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

# ---------------------------------------------------------------------
# 1. Load the model (same architecture + learned weights)
# ---------------------------------------------------------------------
model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=5)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ---------------------------------------------------------------------
# 2. Grad-CAM: "where did the model look?"
#    We listen to the last convolution layer (conv_head) and keep:
#      - its output (the feature maps = what each filter detected)
#      - its gradient (how much each filter mattered for the decision)
# ---------------------------------------------------------------------
captured = {}


def save_feature_maps(module, inputs, output):
    captured["maps"] = output
    if output.requires_grad:
        output.register_hook(lambda grad: captured.__setitem__("grads", grad))


model.conv_head.register_forward_hook(save_feature_maps)


def make_heatmap(image, x, target_grade):
    """Return the original photo with the important regions in red."""
    model.zero_grad()
    scores = model(x)
    scores[0, target_grade].backward()        # which regions pushed this grade up?

    maps = captured["maps"][0]                 # [channels, 7, 7]
    grads = captured["grads"][0]               # [channels, 7, 7]
    weights = grads.mean(dim=(1, 2))           # importance of each filter
    cam = torch.relu((weights[:, None, None] * maps).sum(dim=0))
    cam = cam / (cam.max() + 1e-8)             # scale to 0..1

    # Resize the small 7x7 map to the photo size
    w, h = image.size
    cam = F.interpolate(cam[None, None], size=(h, w), mode="bilinear",
                        align_corners=False)[0, 0].detach().numpy()

    # Keep only the most important regions (ignore the weak background)
    cam = np.clip((cam - 0.4) / 0.6, 0, 1)

    # Blend with a "heat" color: yellow for medium, red for the hottest spots
    photo = np.asarray(image, dtype=np.float32) / 255.0
    heat = np.zeros_like(photo)
    heat[..., 0] = 1.0                        # red channel
    heat[..., 1] = 1.0 - cam                  # less green = redder
    alpha = 0.7 * cam[..., None]
    blended = photo * (1 - alpha) + heat * alpha
    return Image.fromarray((blended * 255).astype(np.uint8))


# ---------------------------------------------------------------------
# 3. Traffic-light recommendation
# ---------------------------------------------------------------------
def recommendation(grade, confidence):
    if grade == 0:
        text = "🟢 **No signs of retinopathy detected.** Routine screening in 12 months."
    elif grade == 1:
        text = "🟡 **Mild signs detected.** Follow-up and better diabetes control recommended."
    elif grade == 2:
        text = "🔴 **Moderate retinopathy.** Refer to an ophthalmologist."
    elif grade == 3:
        text = "🔴 **Severe retinopathy — URGENT.** Refer to an ophthalmologist as soon as possible."
    else:
        text = "🔴 **Proliferative retinopathy — URGENT.** Refer to an ophthalmologist as soon as possible."
    text += f"\n\nPredicted grade: **{GRADES[grade]}** (confidence {confidence:.0%})"
    if confidence < 0.7:
        text += "\n\n⚠️ Low confidence: a specialist should review this image."
    text += "\n\n_Prototype only — not a medical diagnosis._"
    return text


# ---------------------------------------------------------------------
# 4. Full analysis: image -> probabilities, message, heatmap
# ---------------------------------------------------------------------
def analyze(image):
    if image is None:
        return {}, "Please upload a fundus photo.", None
    image = image.convert("RGB")
    x = transform(image).unsqueeze(0)

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    grade = int(probs.argmax())

    heatmap = make_heatmap(image, x, grade)
    message = recommendation(grade, float(probs[grade]))
    label = {GRADES[k]: float(probs[k]) for k in range(5)}
    return label, message, heatmap


# ---------------------------------------------------------------------
# 5. Web interface
# ---------------------------------------------------------------------
with gr.Blocks(title="Diabetic Retinopathy Detection") as demo:
    gr.Markdown("# Diabetic Retinopathy Detection (prototype)\n"
                "Learning project. Not for real medical diagnosis.")
    with gr.Row():
        with gr.Column():
            photo = gr.Image(type="pil", label="Fundus photo")
            button = gr.Button("Analyze", variant="primary")
            result = gr.Markdown()
        with gr.Column():
            heatmap = gr.Image(label="Where the model looked (Grad-CAM)")
            probabilities = gr.Label(num_top_classes=5, label="Probabilities")

    button.click(analyze, inputs=photo, outputs=[probabilities, result, heatmap])

if __name__ == "__main__":
    demo.launch()
