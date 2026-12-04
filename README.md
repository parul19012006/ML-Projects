# Parul Gupta — Machine Learning Projects

[![tests](https://github.com/parul19012006/ML-Projects/actions/workflows/tests.yml/badge.svg)](https://github.com/parul19012006/ML-Projects/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-f7931e)

B.Tech CSE (AI) student at **IGDTUW, Delhi**, working on deep learning for medical imaging, computer vision and Indian-language NLP. All my projects are in this one repository. The featured ones run end to end, include automated tests, and report numbers produced by their own code.

[LinkedIn](https://linkedin.com/in/parul-gupta-831191288) · parul19012006@gmail.com

## Contents

| # | Project | Area | Status |
|---|---|---|---|
| 1 | [MedVision-AI: medical image diagnosis](#1-medvision-ai-medical-image-diagnosis--segmentation) | Medical imaging, CV | ⭐ Main project · 37 tests |
| 2 | [Custom CNN vs. ImageNet transfer learning](#2-custom-cnn-vs-imagenet-transfer-learning) | Computer vision | Reproducible pipeline · 4 tests |
| 3 | [Hinglish sentiment & language-mix analyzer](#3-hinglish-sentiment--language-mix-analyzer) | NLP | Reproducible pipeline · 6 tests |
| 4 | [HealthLens: life expectancy & mortality](#4-healthlens-life-expectancy--mortality-prediction) | Data science | Notebooks |
| 5 | [QR asset management app](#5-qr-asset-management-app) | App | Streamlit app |
| 6 | [DRDO: adversarial machine learning](#6-drdo-adversarial-machine-learning) | ML security | Report + slides |
| — | [Coursework](#coursework) | Practice | Notebooks |

---

## 1. MedVision-AI: Medical Image Diagnosis & Segmentation

📁 [`projects/01_medvision_diagnosis`](projects/01_medvision_diagnosis) · PyTorch · EfficientNet-B0 · U-Net · Grad-CAM · FastAPI

The diagnosis module of a five-member medical imaging project at IGDTUW. I was the ML engineer for diagnosis: data pipeline, both models, evaluation, explainability and the inference API.

| Task | Model | Test result |
|---|---|---|
| Pneumonia detection (chest X-ray) | EfficientNet-B0, ImageNet-pretrained, fine-tuned | **96.95% accuracy · 0.995 AUROC · 0.979 F1** (98.6% precision, 97.2% recall) on 886 images |
| Brain-tumour segmentation (MRI) | U-Net, Dice + BCE loss | **0.821 mean Dice · 0.792 IoU** on 600 slices |

- Patient-level 70/15/15 split, so no patient appears in both training and test, with a test that checks for leakage
- Grad-CAM heatmaps show which lung regions drove each prediction
- FastAPI service returns the prediction, probabilities and heatmap
- Limitations stated openly: children's X-rays from a single hospital; Dice falls to 0.59 on slices that contain tumour

| Grad-CAM | ROC curve | Segmentation |
|---|---|---|
| ![](projects/01_medvision_diagnosis/results/gradcam_samples.png) | ![](projects/01_medvision_diagnosis/results/roc_curve.png) | ![](projects/01_medvision_diagnosis/results/segmentation_overlay.png) |

➡️ [Full README](projects/01_medvision_diagnosis/README.md)

---

## 2. Custom CNN vs. ImageNet Transfer Learning

📁 [`projects/02_scene_classification`](projects/02_scene_classification) · PyTorch · ResNet-18 · [Open in Colab](https://colab.research.google.com/github/parul19012006/ML-Projects/blob/main/projects/02_scene_classification/notebooks/run_experiment.ipynb)

Built during the E&ICT Academy, IIT Roorkee summer training (2026). Compares a 4-block CNN trained from scratch (~1.44M trainable parameters) with a frozen ImageNet ResNet-18 (132,870 trainable parameters) and a partly fine-tuned ResNet-18, on 6-class Intel scene images (~17,000).

- Same data, splits and settings for every model: augmentation, AdamW, LR scheduling, best-validation checkpoint
- Reports accuracy, macro F1, confusion matrices, training time and inference speed
- **Adversarial robustness:** an FGSM attack at ε = 1–8/255 measures how quickly each model breaks (follows on from my DRDO work)
- Results come from running the Colab notebook (≈15 min on a free GPU) and are written to `results/RESULTS.md`

➡️ [Full README](projects/02_scene_classification/README.md)

---

## 3. Hinglish Sentiment & Language-Mix Analyzer

📁 [`projects/03_hinglish_sentiment`](projects/03_hinglish_sentiment) · scikit-learn · Flask · [Open in Colab](https://colab.research.google.com/github/parul19012006/ML-Projects/blob/main/projects/03_hinglish_sentiment/notebooks/run_experiment.ipynb)

Sentiment analysis for Hinglish, Hindi typed in Roman script and mixed with English (*"Yaar ye movie bahut amazing thi!"*).

- Trained on **SemEval-2020 SentiMix**: ~17,000 labelled Hinglish tweets
- Word + character TF-IDF with Logistic Regression and Linear SVM; character n-grams handle spelling variants like *bahut / bohot / bhot*
- A trained **word-level Hindi/English tagger** measures how code-mixed each sentence is
- Flask web app with a JSON API
- Results come from running the Colab notebook (≈3 min, CPU) and are written to `results/RESULTS.md`

➡️ [Full README](projects/03_hinglish_sentiment/README.md)

---

## 4. HealthLens: Life Expectancy & Mortality Prediction

📁 [`projects/04_healthlens_life_expectancy`](projects/04_healthlens_life_expectancy) · Pandas · Random Forest · XGBoost · Keras

Analysis of the WHO Life Expectancy dataset (2,938 rows, 193 countries, 2000–2015): data cleaning, exploratory analysis, and models that predict adult mortality and infant deaths.

| Target | Best model | R² |
|---|---|---|
| Adult mortality | Random Forest | 0.576 |

Known issues are listed in the project README (for example, the neural-network notebook does not yet train its model).

➡️ [Full README](projects/04_healthlens_life_expectancy/README.md)

---

## 5. QR Asset Management App

📁 [`projects/05_qr_asset_management`](projects/05_qr_asset_management) · Streamlit · OpenCV · pyzbar

A Streamlit dashboard for tracking company assets: it generates QR codes for assets, scans them with a webcam, and shows asset value, status, employees, vendors and maintenance costs from an Excel dataset.

```bash
cd projects/05_qr_asset_management
pip install -r Requirements.txt
streamlit run app.py
```

---

## 6. DRDO: Adversarial Machine Learning

📁 [`projects/06_drdo_adversarial_ml`](projects/06_drdo_adversarial_ml) · Internship, Jun–Aug 2025

A 22-page technical report on how machine-learning models can be fooled by small, deliberate input changes:

- Attacks: FGSM, PGD, Carlini & Wagner, black-box and transfer attacks
- Defences: adversarial training, input preprocessing, certified defences
- Robustness evaluation using IBM's Adversarial Robustness Toolbox
- A hands-on FGSM experiment is in project 2 (`robustness.py`)

➡️ [Full README](projects/06_drdo_adversarial_ml/README.md)

---

## Coursework

📁 [`coursework/`](coursework): practice notebooks from ML and deep-learning courses, covering regression, logistic regression, gradient descent, neural networks (MNIST, breast cancer), EDA (churn, liver disease, housing, diabetes, stock prices) and an LLM chatbot.

---

## Run the tests

```bash
git clone https://github.com/parul19012006/ML-Projects.git && cd ML-Projects
pip install -r requirements.txt     # CPU-only: install torch from https://download.pytorch.org/whl/cpu first
make test
```

Tests use small synthetic data, need no downloads or GPU, and finish in about a minute. GitHub Actions runs them on every push.

## Skills

**Deep learning:** PyTorch, CNNs, transfer learning (ResNet, EfficientNet), U-Net segmentation, Grad-CAM, adversarial robustness (FGSM), mixed precision
**ML & NLP:** scikit-learn, XGBoost, TF-IDF + linear models, code-mixed text, leakage-free (patient-level) splits
**Engineering:** FastAPI, Flask, Streamlit, pytest, GitHub Actions, reproducible Colab / Kaggle pipelines
