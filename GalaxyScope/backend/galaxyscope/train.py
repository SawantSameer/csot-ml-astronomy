"""Train the Week-3 GalaxyCNN and write `galaxy_model.pth` + `galaxy_model.json` (model card).

Two data sources:
  * --data-dir galaxy_data   an ImageFolder with train/ val/ test/ (your Week-1 Galaxy Zoo 2 output)
  * (default)                procedural galaxies from galaxyscope.synthetic (demo / CI / offline)

    python -m galaxyscope.train --epochs 8
    python -m galaxyscope.train --data-dir /path/to/galaxy_data --epochs 10
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from .cnn import DEFAULT_CLASSES, GalaxyCNN, preprocess
from .config import get_settings
from .synthetic import render_image


def synthetic_split(n_per_class: int, seed: int) -> TensorDataset:
    xs, ys = [], []
    for ci, cls in enumerate(DEFAULT_CLASSES):
        for i in range(n_per_class):
            xs.append(preprocess(render_image(cls, seed=seed * 1_000_003 + ci * 100_003 + i)))
            ys.append(ci)
    return TensorDataset(torch.stack(xs), torch.tensor(ys))


def evaluate(model: nn.Module, loader: DataLoader, criterion, device: str):
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss_sum += criterion(out, y).item() * x.size(0)
            p = out.argmax(1)
            correct += (p == y).sum().item()
            n += x.size(0)
            preds += p.cpu().tolist()
            targets += y.cpu().tolist()
    return loss_sum / n, correct / n, preds, targets


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--per-class", type=int, default=400, help="synthetic images per class (train)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=None, help="weights path (default: $GALAXY_WEIGHTS)")
    args = ap.parse_args(argv)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    cfg = get_settings()
    out = args.out or cfg.weights_path
    meta_out = out.with_suffix(".json")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.data_dir:
        from torchvision.datasets import ImageFolder

        train_ds: Dataset = ImageFolder(args.data_dir / "train", transform=preprocess)
        val_ds: Dataset = ImageFolder(args.data_dir / "val", transform=preprocess)
        test_ds: Dataset = ImageFolder(args.data_dir / "test", transform=preprocess)
        classes, source = train_ds.classes, "Galaxy Zoo 2 (ImageFolder)"
    else:
        train_ds = synthetic_split(args.per_class, args.seed)
        val_ds = synthetic_split(max(args.per_class // 4, 20), args.seed + 1)
        test_ds = synthetic_split(max(args.per_class // 4, 20), args.seed + 2)
        classes, source = DEFAULT_CLASSES, "synthetic (procedural demo galaxies, NOT real data)"

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64)
    test_loader = DataLoader(test_ds, batch_size=64)

    model = GalaxyCNN(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        tr = running / len(train_loader.dataset)
        vl, va, _, _ = evaluate(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": round(tr, 4), "val_loss": round(vl, 4), "val_acc": round(va, 4)})
        print(f"epoch {epoch:2d}/{args.epochs}  train {tr:.4f}  val {vl:.4f}  val_acc {va:.3f}")

    _, test_acc, preds, targets = evaluate(model, test_loader, criterion, device)
    k = len(classes)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(targets, preds):
        cm[t, p] += 1

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    meta = {
        "classes": classes,
        "trained_on": source,
        "test_accuracy": round(test_acc, 4),
        "majority_baseline": round(float(cm.sum(1).max() / cm.sum()), 4),
        "confusion_matrix": cm.tolist(),
        "history": history,
        "n_train": len(train_ds),
        "input_size": 64,
    }
    meta_out.write_text(json.dumps(meta, indent=2))
    print(f"test accuracy {test_acc:.3f}  ->  {out}")
    return meta


if __name__ == "__main__":
    main()
