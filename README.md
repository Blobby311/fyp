# Detecting Inauthentic Images

**Photo-edited and AI-generated image detection with compression robustness evaluation**

Final Year Project (FYP2), BSc (Hons) Computer Science, University of Technology Sarawak (UTS).
Author: Chyellene Xavience Chong (BCS24020020)

A ViT-Base/16 classifier labels an uploaded image as **Authentic**, **Photo-Edited** or **AI-Generated**, shows a Grad-CAM heatmap of where the model looked, and exports a PDF report. The model is also evaluated across JPEG compression levels.

<!-- Add a screenshot of the Streamlit app here: ![App screenshot](docs/screenshot.png) -->

## Objectives

1. To develop and fine-tune a deep learning model based on Vision Transformer (ViT-Base/16) capable of classifying images into three forensic categories (authentic, photo-edited, and AI-generated synthetic) trained on carefully curated multi-source datasets.
2. To design and implement a degradation-robust evaluation pipeline that systematically assesses model detection performance across multiple JPEG compression quality levels, complemented by Gradient-weighted Class Activation Mapping (GradCAM) heatmap visualization for spatially-localized model explainability, with results exportable as structured PDF forensic reports via ReportLab.
3. To evaluate the overall performance of the proposed model using Macro F1-score, AUC-ROC, and confusion matrix analysis across all three image classes and compression quality levels, and to benchmark the system against selected similar works.

## Tech stack

| Tool | Role |
|---|---|
| Python, PyTorch | Training and inference |
| ViT-Base/16 (Hugging Face) | The image classifier |
| pytorch-grad-cam | Grad-CAM heatmaps that show which regions drove a prediction |
| OpenCV, Albumentations | Image loading, cropping and augmentation |
| scikit-learn, NumPy, Pandas, Matplotlib | Metrics (Macro F1, AUC-ROC, confusion matrix) and plots |
| Streamlit | Web interface for upload, results and download |
| ReportLab | PDF forensic report |

## Results (main model)

Held-out test set (2,788 images, grouped split checked for near-duplicates):

| Metric | Value |
|---|---|
| Macro F1 | 0.794 |
| AUC-ROC | 0.931 |

Macro F1 under JPEG compression: QF 100 = 0.794, QF 90 = 0.790, QF 75 = 0.793, QF 50 = 0.781.

### Limitations

- On the unseen So-Fake-OOD benchmark, accuracy drops sharply, so performance outside the training distribution is limited.
- Training was limited by available GPU memory and compute.
- Video, audio, face-swap detection and real-time cloud deployment are out of scope.

## Installation and usage

```bash
git clone https://github.com/Blobby311/fyp.git
cd fyp
pip install -r requirements.txt
```

1. Download the model weights from the Hugging Face model repo: **(add link)**.
2. Place the file as `vit_fyp_best.pth` in the project folder.
3. Run the app:

```bash
streamlit run app.py
```

## Datasets and credits

CASIA, IMD2020, GenImage and So-Fake (Set and OOD). Please follow each dataset's own licence and citation requirements. Datasets and weights are not stored in this repository.