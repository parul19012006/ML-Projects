"""Adversarial robustness check (FGSM) for the trained scene models.

Connects to the DRDO adversarial-ML study: the same idea, now measured on real models.
Run after train.py:

    python robustness.py --download            # or --data_root /path/to/data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from scene.data import IMAGENET_MEAN, IMAGENET_STD, download_intel, make_loaders
from scene.engine import get_device
from scene.models import MODEL_NAMES, build_model
from scene.plots import robustness_png

HERE = Path(__file__).resolve().parent
EPSILONS = (0.0, 1 / 255, 2 / 255, 4 / 255, 8 / 255)


def fgsm_accuracy(model: nn.Module, loader, device, eps: float, max_batches: int | None = None) -> float:
    """Accuracy under an untargeted FGSM attack with an L-inf budget of `eps` in [0, 1] pixel space."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    model.eval().to(device)
    correct = n = 0
    for b, (x, y) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        pixels = (x * std + mean).clamp(0, 1)  # undo normalisation so eps is in pixel units
        if eps > 0:
            pixels.requires_grad_(True)
            loss = nn.functional.cross_entropy(model((pixels - mean) / std), y)
            grad, = torch.autograd.grad(loss, pixels)
            pixels = (pixels + eps * grad.sign()).clamp(0, 1).detach()
        with torch.no_grad():
            correct += (model((pixels - mean) / std).argmax(1) == y).sum().item()
        n += y.size(0)
    return correct / max(n, 1)


def main(argv=None) -> dict:
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data_root")
    src.add_argument("--download", action="store_true")
    p.add_argument("--models", nargs="+", default=["custom_cnn", "resnet18"], choices=MODEL_NAMES)
    p.add_argument("--ckpt_dir", default=str(HERE / "checkpoints"))
    p.add_argument("--out", default=str(HERE / "results"))
    p.add_argument("--max_batches", type=int, default=None, help="limit for quick checks")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--img_size", type=int, default=150, help="must match train.py")
    args = p.parse_args(argv)

    root = download_intel() if args.download else Path(args.data_root)
    loaders = make_loaders(root, batch_size=64, size=args.img_size, num_workers=args.workers)
    device = get_device()
    results = {}
    for name in args.models:
        model = build_model(name, len(loaders.classes), pretrained=False)
        model.load_state_dict(torch.load(Path(args.ckpt_dir) / f"{name}_best.pth", map_location=device))
        results[name] = {"fgsm": {f"{e:.5f}": fgsm_accuracy(model, loaders.test, device, e, args.max_batches)
                                  for e in EPSILONS}}
        print(name, {f"{float(k) * 255:.0f}/255": f"{v:.3f}" for k, v in results[name]["fgsm"].items()})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "robustness.json").write_text(json.dumps(results, indent=2))
    robustness_png(results, out / "robustness_fgsm.png")
    return results


if __name__ == "__main__":
    main()
