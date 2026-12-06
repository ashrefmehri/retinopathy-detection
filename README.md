# Diabetic Retinopathy Detection with AI (prototype)

A learning project: a computer vision model (EfficientNet-B0, PyTorch) that classifies a retinal fundus photo into the 5 grades of diabetic retinopathy, with a simple web interface (Gradio).

> ⚠️ Educational prototype, not clinically validated. Do not use for real medical diagnosis.

## Why
Diabetic retinopathy is a leading cause of preventable blindness. Early screening saves vision, but many regions lack eye specialists. AI-assisted screening can help prioritize the patients who need urgent care.

## Demo
![Demo](screenshots/demo.png)

The app shows the predicted grade, a traffic-light recommendation (🟢 / 🟡 / 🔴) and a Grad-CAM heatmap highlighting the regions that drove the prediction. When the model is less than 70% confident, it warns that a specialist should review the image.

## Results
- Dataset: [APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection) (3,662 labeled images)
- Model: EfficientNet-B0 (transfer learning), ~4M parameters, 224×224 input
- Quadratic weighted kappa on a held-out 20% test set: **0.83–0.87** depending on the run
- Test accuracy: ~77–80%

## Grades
| Grade | Meaning |
|---|---|
| 0 | No retinopathy |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative |

## Project structure
| File | Purpose |
|---|---|
| `train_kaggle.py` | Training script (run in a Kaggle notebook with a GPU) |
| `app.py` | Local Gradio app: upload a photo, get the predicted grade, a recommendation and a Grad-CAM heatmap |
| `requirements.txt` | Python dependencies for the app |

## How to use
1. **Train** on Kaggle: create a notebook, add the APTOS competition data, enable GPU + Internet, paste `train_kaggle.py`, then *Save Version → Save & Run All*. Download `retina_model.pth` from the Output tab.
2. **Run locally**:
   ```
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   python app.py
   ```
3. Open http://127.0.0.1:7860 and upload a retinal fundus photo.

The trained weights and the APTOS images are not included in this repository (competition data rules).

## Next steps
- Sensitivity / specificity and confusion matrix evaluation
- External validation on another dataset (e.g. Messidor-2, IDRiD)
- Better preprocessing (crop around the eye, remove the black border) and higher image resolution

## Author
Achref Mehri — [github.com/ashrefmehri](https://github.com/ashrefmehri)
