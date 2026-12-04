"""Offline end-to-end checks on a tiny synthetic dataset (CPU, no downloads)."""
import json

import numpy as np
import pytest
import torch
from PIL import Image

from scene.models import CustomCNN, build_model, count_params

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]


@pytest.fixture(scope="module")
def fake_intel(tmp_path_factory):
    root = tmp_path_factory.mktemp("intel")
    rng = np.random.default_rng(0)
    for split, n in (("seg_train", 12), ("seg_test", 4)):
        for ci, c in enumerate(CLASSES):
            d = root / split / split / c
            d.mkdir(parents=True)
            for i in range(n):
                # class-dependent colour so the task is learnable
                base = np.zeros((40, 40, 3), np.uint8) + np.uint8(ci * 40)
                img = np.clip(base + rng.integers(0, 30, base.shape), 0, 255).astype(np.uint8)
                Image.fromarray(img).save(d / f"{i}.jpg")
    return root


def test_param_counts():
    assert count_params(CustomCNN())["trainable"] == 1_439_270
    r = count_params(build_model("resnet18", pretrained=False))
    assert r["trainable"] == 132_870  # only the new head is trainable
    ft = count_params(build_model("resnet18_ft", pretrained=False))
    assert ft["trainable"] > r["trainable"]


@pytest.mark.parametrize("name", ["custom_cnn", "resnet18"])
def test_forward_shape(name):
    m = build_model(name, pretrained=False).eval()
    assert m(torch.randn(2, 3, 150, 150)).shape == (2, 6)


def test_train_and_robustness_end_to_end(fake_intel, tmp_path):
    import robustness
    import train

    out, ck = tmp_path / "results", tmp_path / "ckpt"
    summary = train.main(["--data_root", str(fake_intel), "--epochs", "2", "--batch_size", "16",
                          "--img_size", "64", "--workers", "0", "--no_pretrained",
                          "--out", str(out), "--ckpt_dir", str(ck)])
    assert set(summary["models"]) == {"custom_cnn", "resnet18"}
    assert summary["run"]["sizes"]["test"] == 24
    for f in ("metrics.json", "RESULTS.md", "training_curves.png",
              "confusion_matrix_custom_cnn.png", "confusion_matrix_resnet18.png"):
        assert (out / f).exists(), f
    m = json.loads((out / "metrics.json").read_text())
    assert 0.0 <= m["models"]["custom_cnn"]["test"]["accuracy"] <= 1.0

    res = robustness.main(["--data_root", str(fake_intel), "--ckpt_dir", str(ck), "--out", str(out),
                           "--workers", "0", "--img_size", "64"])
    for name in ("custom_cnn", "resnet18"):
        # eps = 0 must reproduce the clean test accuracy exactly
        assert res[name]["fgsm"]["0.00000"] == pytest.approx(m["models"][name]["test"]["accuracy"])
        assert len(res[name]["fgsm"]) == 5
    assert (out / "robustness_fgsm.png").exists()
