"""The two models being compared: a CNN trained from scratch and an ImageNet-pretrained ResNet-18."""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models


def _block(cin: int, cout: int, pool: bool) -> nn.Sequential:
    layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class CustomCNN(nn.Module):
    """Four conv blocks (32-64-128-256) + a two-layer classifier head."""

    def __init__(self, num_classes: int = 6):
        super().__init__()
        self.features = nn.Sequential(
            _block(3, 32, pool=True),
            _block(32, 64, pool=True),
            _block(64, 128, pool=True),
            _block(128, 256, pool=False),
            nn.AdaptiveAvgPool2d(4),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def resnet18_transfer(num_classes: int = 6, pretrained: bool = True, finetune_layer4: bool = False) -> nn.Module:
    """ResNet-18 with a frozen ImageNet backbone and a new trainable head.

    With ``finetune_layer4=True`` the last residual stage is also unfrozen
    (an optional third experiment: partial fine-tuning).
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.resnet18(weights=weights)
    for p in net.parameters():
        p.requires_grad = False
    if finetune_layer4:
        for p in net.layer4.parameters():
            p.requires_grad = True
    net.fc = nn.Sequential(
        nn.Linear(net.fc.in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )
    return net


MODEL_NAMES = ("custom_cnn", "resnet18", "resnet18_ft")


def build_model(name: str, num_classes: int = 6, pretrained: bool = True) -> nn.Module:
    if name == "custom_cnn":
        return CustomCNN(num_classes)
    if name == "resnet18":
        return resnet18_transfer(num_classes, pretrained)
    if name == "resnet18_ft":
        return resnet18_transfer(num_classes, pretrained, finetune_layer4=True)
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")


def count_params(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
