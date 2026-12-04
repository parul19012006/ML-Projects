# Natural Scene Classification: Custom CNN vs. ImageNet Transfer Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/parul19012006/ML-Projects/blob/main/projects/02_scene_classification/notebooks/run_experiment.ipynb)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)

Does a network trained from scratch hold up against ImageNet features on a mid-sized dataset? This project trains both on the same data, splits and settings and compares accuracy, training cost, speed and robustness to adversarial noise.

Built during the **Summer Training Programme on Data Science, ML & Agentic AI, E&ICT Academy, IIT Roorkee** (Jun–Aug 2026), and rebuilt as a fully reproducible pipeline.

## Results

> Every number here comes from `results/metrics.json`, written by `train.py`. Run the Colab notebook (≈15 min on a free T4) and paste `results/RESULTS.md` below.

| Model | Trainable params | Train time | Test acc | Macro F1 | ms / image |
|---|---:|---:|---:|---:|---:|
| Custom CNN (from scratch) | 1,439,270 | *run notebook* | *run notebook* | *run notebook* | *run notebook* |
| ResNet-18, frozen backbone | 132,870 | *run notebook* | *run notebook* | *run notebook* | *run notebook* |
| ResNet-18, layer4 fine-tuned | 8,526,598 | *run notebook* | *run notebook* | *run notebook* | *run notebook* |

Figures saved to `results/`: training curves, a confusion matrix per model, and FGSM robustness curves.

## Dataset

[Intel Image Classification](https://www.kaggle.com/datasets/puneet6008/intel-image-classification): 150×150 RGB photos in six classes (buildings, forest, glacier, mountain, sea, street).

| Split | Images |
|---|---:|
| Train (85% of `seg_train`, seeded) | 11,929 |
| Validation (15% of `seg_train`, not augmented) | 2,105 |
| Test (`seg_test`, untouched until the end) | 3,000 |

## Method

| | Custom CNN | ResNet-18 transfer |
|---|---|---|
| Backbone | 4 conv blocks (32→64→128→256, BatchNorm + ReLU, max-pool), adaptive avg-pool 4×4 | ImageNet-pretrained ResNet-18, frozen (optionally unfreeze `layer4`) |
| Head | Dropout 0.4 → Linear 4096→256 → ReLU → Dropout 0.3 → Linear 256→6 | Linear 512→256 → ReLU → Dropout 0.3 → Linear 256→6 |

Shared settings: random flip, ±15° rotation and colour jitter on training images only; ImageNet normalisation; AdamW (lr 1e-3, weight decay 1e-4); ReduceLROnPlateau on validation accuracy (patience 2, factor 0.5); 10 epochs; best-validation checkpoint is the one tested; mixed precision on GPU; seed 42.

**Robustness check (`robustness.py`):** an untargeted FGSM attack in pixel space at ε = 1, 2, 4 and 8 / 255, reporting test accuracy at each budget. It builds on my DRDO study of adversarial attacks (`../06_drdo_adversarial_ml`).

## Run it

```bash
pip install -r requirements.txt
python train.py --download --models custom_cnn resnet18 resnet18_ft   # or --data_root <folder>
python robustness.py --download --models custom_cnn resnet18 resnet18_ft
pytest -q                                                              # offline tests, CPU, ~10 s
```

## Code

```
scene/
├── data.py      dataset download, seeded train/val split, transforms
├── models.py    CustomCNN, ResNet-18 transfer variants, parameter counting
├── engine.py    training loop (AMP, checkpointing), evaluation, timing
└── plots.py     confusion matrices, training curves, robustness plot
train.py         trains every model and writes results/
robustness.py    FGSM evaluation of saved checkpoints
tests/           end-to-end test on a synthetic dataset
notebooks/run_experiment.ipynb   one-click Colab / Kaggle run
```

## Note on the earlier version

The first version of this project (August 2026 report, kept in `archive/`) defined the two models but had no training or evaluation code, so its figures could not be reproduced. This version replaces it with a complete pipeline; the results table above is the reference.
