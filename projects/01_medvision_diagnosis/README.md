# MedVision-AI: Chest X-ray Diagnosis & Brain-Tumour Segmentation

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![FastAPI](https://img.shields.io/badge/FastAPI-service-009688) ![tests](https://img.shields.io/badge/tests-37%20passing-brightgreen)

The diagnosis module of **MedVision-AI**, a five-member medical image analysis project at IGDTUW (CSE-AI). I was the **ML engineer for diagnosis**: data pipeline, both models, evaluation, explainability and the inference functions behind the API. Team repository: [Komal467-ai/MedVision-AI](https://github.com/Komal467-ai/MedVision-AI).

> Research prototype for learning purposes. Not a medical device; not for clinical use.

## Results (held-out test sets)

**Pneumonia classification — EfficientNet-B0 (ImageNet-pretrained, fine-tuned)**

| Accuracy | AUROC | F1 | Precision | Recall (sensitivity) | Specificity | Test images |
|---:|---:|---:|---:|---:|---:|---:|
| **96.95%** | **0.995** | **0.979** | 98.6% | 97.2% | 96.2% | 886 |

Decision threshold 0.404, tuned on the validation set (at the default 0.5: 96.4% accuracy, 96.5% recall). Confusion matrix: 229/238 normal and 630/648 pneumonia images correct.

**Tumour segmentation — U-Net (trained from scratch)**

| Mean Dice | Mean IoU | Dice on tumour-containing slices | Test slices |
|---:|---:|---:|---:|
| **0.821** | **0.792** | 0.59 | 600 |

Raw numbers: [`results/cnn_test_metrics.json`](results/cnn_test_metrics.json), [`results/unet_test_metrics.json`](results/unet_test_metrics.json), [`results/classification_report.txt`](results/classification_report.txt). Trained on a Kaggle T4 GPU, November 2026.

| Grad-CAM explanations | ROC curve | Segmentation overlays |
|---|---|---|
| ![](results/gradcam_samples.png) | ![](results/roc_curve.png) | ![](results/segmentation_overlay.png) |

## What I built

- **Leak-free data split.** The dataset's official validation folder has only 16 images, so all images are re-split 70/15/15 **by patient**, never by image, so no patient appears in both training and test (`src/data/dataset.py`, with a test that checks for leakage).
- **Classifier.** EfficientNet-B0 with a new head; AdamW, cosine LR, class-weighted cross-entropy for the 1:2.7 normal/pneumonia imbalance, mixed precision; checkpoint chosen on validation AUROC; threshold tuned on validation only.
- **Explainability.** Grad-CAM heatmaps show which lung regions drove each prediction (`src/diagnosis/gradcam.py`).
- **Segmentation.** U-Net with skip connections, Dice + BCE loss, Dice/IoU metrics per image (`src/diagnosis/unet.py`, `losses.py`).
- **Serving.** Thread-safe, CPU-friendly inference functions plus a FastAPI service returning predictions, probabilities and base64 heatmaps (`src/diagnosis/inference.py`, `api/main.py`).
- **Tests.** 37 offline tests on synthetic data: transforms, model shapes, checkpoints, metrics, Grad-CAM hooks, tiny-batch overfitting, train/evaluate smoke runs and the API contract.

## Limitations (read before trusting the numbers)

- **Dataset bias.** The chest X-rays are paediatric (ages 1–5) from a single hospital, so performance on adult X-rays or other hospitals is unknown and probably lower.
- **Label noise.** Labels come from clinicians' reads of the original dataset and are not independently verified; very high accuracy on this benchmark is common and does not mean clinical readiness.
- **Segmentation on small tumours.** The 0.821 mean Dice includes slices with no tumour, where an empty prediction scores perfectly. On slices that actually contain tumour, Dice is 0.59, which is the figure to improve.
- **Binary task.** Bacterial vs. viral pneumonia and other findings are not separated.

Next steps: external validation on an adult dataset (e.g. RSNA Pneumonia), calibration analysis, and a tumour-only segmentation metric as the selection criterion.

## Run it

```bash
pip install -r requirements.txt
pytest -q                                  # 37 tests, CPU, ~10 s, no data needed

# training (GPU; or open the notebooks on Kaggle)
python -m src.diagnosis.train_classifier --data_root <chest_xray> --epochs 5
python -m src.diagnosis.evaluate --ckpt models/best_cnn.pth --data_root <chest_xray> --tune_threshold
python -m src.diagnosis.gradcam  --ckpt models/best_cnn.pth --data_root <chest_xray>
python -m src.diagnosis.train_unet --seg_root <lgg-mri-segmentation/kaggle_3m> --epochs 25
python -m src.diagnosis.evaluate_unet --ckpt models/best_unet.pth --img_dir <images> --mask_dir <masks>

# API (needs trained weights in ./models)
uvicorn api.main:app --reload             # docs at http://127.0.0.1:8000/docs
```

Datasets (Kaggle): *Chest X-Ray Images (Pneumonia)*, Kermany et al. (2018), and *LGG MRI Segmentation*, Buda et al. (2019). Model weights are not stored in git.

## Code

```
src/data/dataset.py            patient-level split, PyTorch datasets and loaders
src/preprocessing/             Albumentations pipelines, image loading
src/diagnosis/classifier.py    EfficientNet-B0 classifier
src/diagnosis/train_classifier.py, evaluate.py, gradcam.py
src/diagnosis/unet.py, losses.py, train_unet.py, evaluate_unet.py
src/diagnosis/inference.py     functions used by the API
api/main.py                    FastAPI service
notebooks/                     Kaggle-ready training notebooks
results/                       metrics JSON and figures from the training run
```
