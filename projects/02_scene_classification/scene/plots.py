"""Figures written to results/."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PRETTY = {"custom_cnn": "Custom CNN", "resnet18": "ResNet-18 (frozen)", "resnet18_ft": "ResNet-18 (layer4 fine-tuned)"}


def confusion_matrix_png(cm: list[list[int]], classes: list[str], title: str, path: str | Path) -> None:
    cm = np.asarray(cm)
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=40, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=7.5,
                    color="white" if norm[i, j] > 0.6 else "#1d2433")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def training_curves_png(histories: dict[str, dict], path: str | Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, h in histories.items():
        ep = range(1, len(h["val_acc"]) + 1)
        label = PRETTY.get(name, name)
        line, = axes[0].plot(ep, h["val_acc"], marker="o", label=f"{label} (val)")
        axes[0].plot(ep, h["train_acc"], ls="--", color=line.get_color(), alpha=0.6, label=f"{label} (train)")
        axes[1].plot(ep, h["val_loss"], marker="o", color=line.get_color(), label=f"{label} (val)")
        axes[1].plot(ep, h["train_loss"], ls="--", color=line.get_color(), alpha=0.6, label=f"{label} (train)")
    axes[0].set_title("Accuracy")
    axes[1].set_title("Cross-entropy loss")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def robustness_png(results: dict[str, dict], path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for name, r in results.items():
        eps = [float(e) for e in r["fgsm"]]
        ax.plot([e * 255 for e in eps], [r["fgsm"][k] for k in r["fgsm"]], marker="o",
                label=PRETTY.get(name, name))
    ax.set_xlabel("FGSM perturbation ε (pixel levels out of 255)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Robustness to FGSM adversarial attack")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
