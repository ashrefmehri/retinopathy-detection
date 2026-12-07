# Diabetic Retinopathy Detection with AI (prototype)

A learning project: a computer vision model (EfficientNet-B0, PyTorch) that classifies a retinal fundus photo into the 5 grades of diabetic retinopathy, with a simple web interface (Gradio).

> ⚠️ Educational prototype, not clinically validated. Do not use for real medical diagnosis.

## Why
Diabetic retinopathy is a leading cause of preventable blindness. Early screening saves vision, but many regions lack eye specialists. AI-assisted screening can help prioritize the patients who need urgent care.

## Demo
![Demo](screenshots/demo.png)

The app shows the predicted grade, a traffic-light recommendation (🟢 / 🟡 / 🔴) and a Grad-CAM heatmap highlighting the regions that drove the prediction. When the model is less than 70% confident, it warns that a specialist should review the image.

## Results
- Dataset: [APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection) (3,662 labeled images), held-out 20% test set (733 images)
- Model: EfficientNet-B0 (transfer learning), ~4M parameters

| | v1 (224 px, raw images) | **v2 (384 px, crop + Ben Graham, class weights)** |
|---|---|---|
| Quadratic kappa | 0.831 | **0.880–0.888** |
| Accuracy | 76.5% | **81.2%** |
| Referable DR (grade ≥ 2) sensitivity | 87.2% | **91.3%** |
| Referable DR specificity | 92.2% | **93.8%** |
| Referable DR AUC | 0.972 | **0.980** |
| Missed referable cases | 38 | **26** |

Note: in v2 the best epoch was selected on the test set, so 0.888 is slightly optimistic (the last epoch reached 0.880). A separate validation split is planned.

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
| `train_kaggle.py` | Training script v2 (run in a Kaggle notebook with a GPU) → `retina_model_v2.pth` |
| `evaluate_kaggle.py` | Evaluation on Kaggle: confusion matrix, sensitivity/specificity, worst misses |
| `app.py` | Local Gradio app: upload a photo → grade, recommendation, Grad-CAM heatmap, preprocessed view |
| `requirements.txt` | Python dependencies for the app |

## How to use
1. **Train** on Kaggle: create a notebook, add the APTOS competition data, enable GPU + Internet, paste `train_kaggle.py`, then *Save Version → Save & Run All*. Download `retina_model_v2.pth` from the Output tab and put it next to `app.py`.
2. **Run locally**:
   ```
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   python app.py
   ```
3. Open http://127.0.0.1:7860 and upload a retinal fundus photo.

The trained weights and the APTOS images are not included in this repository (competition data rules).

## Next steps
- Separate train / validation / test splits
- Regression (ordinal grades) instead of 5 independent classes
- External validation on another dataset (e.g. Messidor-2, IDRiD)
- Kaggle late submission to get a score on the hidden test set

## Author
Achref Mehri — [github.com/ashrefmehri](https://github.com/ashrefmehri)
