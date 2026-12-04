"""Training, evaluation and reporting helpers."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int = 42) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module,
              optimizer: torch.optim.Optimizer | None = None, scaler=None) -> tuple[float, float]:
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    use_amp = device.type == "cuda"
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += y.size(0)
    return total_loss / max(n, 1), correct / max(n, 1)


def fit(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, device: torch.device,
        epochs: int = 10, lr: float = 1e-3, weight_decay: float = 1e-4, ckpt_path: str | Path = "best.pth",
        log=print) -> dict:
    """Train with AdamW + ReduceLROnPlateau, keeping the checkpoint with the best validation accuracy."""
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.5)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best_acc, best_epoch = -1.0, 0
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, device, criterion, optimizer, scaler)
        va_loss, va_acc = run_epoch(model, val_loader, device, criterion)
        scheduler.step(va_acc)
        for k, v in zip(history, (tr_loss, tr_acc, va_loss, va_acc, optimizer.param_groups[0]["lr"])):
            history[k].append(v)
        flag = ""
        if va_acc > best_acc:
            best_acc, best_epoch = va_acc, epoch
            torch.save(model.state_dict(), ckpt_path)
            flag = "  <- best"
        log(f"epoch {epoch:2d}/{epochs}  train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
            f"val loss {va_loss:.4f} acc {va_acc:.4f}{flag}")
    return {"history": history, "best_val_acc": best_acc, "best_epoch": best_epoch,
            "train_seconds": time.perf_counter() - t0}


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval().to(device)
    criterion = nn.CrossEntropyLoss(reduction="sum")
    ys, preds, loss_sum = [], [], 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += criterion(logits.float(), y).item()
        ys.append(y.cpu().numpy())
        preds.append(logits.argmax(1).cpu().numpy())
    y_true, y_pred = np.concatenate(ys), np.concatenate(preds)
    return y_true, y_pred, loss_sum / max(len(y_true), 1)


@torch.no_grad()
def inference_ms_per_image(model: nn.Module, device: torch.device, size: int = 150, batch: int = 32,
                           reps: int = 5) -> float:
    model.eval().to(device)
    x = torch.randn(batch, 3, size, size, device=device)
    model(x)  # warm-up
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000 / (reps * batch)


def test_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    labels = list(range(len(classes)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "per_class": classification_report(y_true, y_pred, labels=labels, target_names=classes,
                                           output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "n_test": int(len(y_true)),
    }


def save_json(obj: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(obj, indent=2))
