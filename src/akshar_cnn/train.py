"""Train the isolated-character CNN.

Usage:
    python -m akshar_cnn.train [--manifest data/manifest.csv] \
        [--epochs 20] [--image-size 64] [--output-dir runs/exp1] ...

Writes to the output directory:
    best.pt       checkpoint with the best validation accuracy
    last.pt       checkpoint from the final epoch
    metrics.json  resolved config, per-epoch history, best val accuracy,
                  and test metrics (evaluated with best.pt weights) when
                  the manifest has a test split

Loss is cross-entropy, optimiser is AdamW. Accuracy alone is not the
whole evaluation: metrics.json also contains the validation confusion
matrix and per-class accuracy.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .checkpoint import load_checkpoint, save_checkpoint
from .cli import ensure_utf8_stdout
from .config import TrainConfig
from .dataset import CharDataset, count_splits
from .model import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available; falling back to CPU.")
        return torch.device("cpu")
    return resolved


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        batch = labels.size(0)
        total_loss += loss.item() * batch
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch
    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device, num_classes: int) -> dict:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    confusion = [[0] * num_classes for _ in range(num_classes)]
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            batch = labels.size(0)
            total_loss += loss.item() * batch
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += batch
            for true_label, predicted in zip(labels.tolist(), predictions.tolist()):
                confusion[true_label][predicted] += 1
    per_class_accuracy = []
    for i in range(num_classes):
        class_total = sum(confusion[i])
        per_class_accuracy.append(confusion[i][i] / class_total if class_total else None)
    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "confusion_matrix": confusion,
        "per_class_accuracy": per_class_accuracy,
    }


def add_args(parser, config: TrainConfig) -> None:
    parser.add_argument("--manifest", default=config.manifest)
    parser.add_argument("--output-dir", default=config.output_dir)
    parser.add_argument("--image-size", type=int, default=config.image_size)
    parser.add_argument("--batch-size", type=int, default=config.batch_size)
    parser.add_argument("--epochs", type=int, default=config.epochs)
    parser.add_argument("--learning-rate", type=float, default=config.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=config.weight_decay)
    parser.add_argument("--dropout", type=float, default=config.dropout)
    parser.add_argument("--seed", type=int, default=config.seed)
    parser.add_argument("--num-workers", type=int, default=config.num_workers)
    parser.add_argument(
        "--device", default=config.device, help='"auto" (default), "cpu", or "cuda"'
    )
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=config.augment,
        help="mild rotation/shift augmentation on train split",
    )


def config_from_args(args) -> TrainConfig:
    return TrainConfig(**vars(args))


def main(argv=None) -> Path:
    ensure_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_args(parser, TrainConfig())
    args = parser.parse_args(argv)
    config = config_from_args(args)

    set_seed(config.seed)
    device = resolve_device(config.device)
    print(f"Device: {device}")

    splits = count_splits(config.manifest)
    train_set = CharDataset(
        config.manifest, "train", image_size=config.image_size, augment=config.augment
    )
    val_set = CharDataset(config.manifest, "val", image_size=config.image_size)
    class_to_idx = train_set.class_to_idx
    num_classes = len(class_to_idx)
    print(f"Classes ({num_classes}): {train_set.idx_to_class}")
    print(f"Samples: train={len(train_set)}, val={len(val_set)}, test={splits.get('test', 0)}")

    def make_loader(dataset, shuffle):
        return DataLoader(
            dataset, batch_size=config.batch_size, shuffle=shuffle, num_workers=config.num_workers
        )

    train_loader = make_loader(train_set, shuffle=True)
    val_loader = make_loader(val_set, shuffle=False)

    model = build_model(num_classes, dropout=config.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_val_accuracy = -1.0

    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val = evaluate(model, val_loader, criterion, device, num_classes)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
        }
        history.append(record)
        print(
            f"epoch {epoch}/{config.epochs}  train_loss={train_loss:.4f} "
            f"train_acc={train_acc:.4f}  val_loss={val['loss']:.4f} "
            f"val_acc={val['accuracy']:.4f}"
        )

        save_checkpoint(
            output_dir / "last.pt", model, class_to_idx, config.to_dict(), epoch, record
        )
        if val["accuracy"] > best_val_accuracy:
            best_val_accuracy = val["accuracy"]
            save_checkpoint(
                output_dir / "best.pt", model, class_to_idx, config.to_dict(), epoch, record
            )

    results = {
        "config": config.to_dict(),
        "class_to_idx": class_to_idx,
        "history": history,
        "best_val_accuracy": best_val_accuracy,
        "test": None,
    }

    if splits.get("test", 0):
        # Score the test split with the selected (best-val) weights, not
        # whatever the final epoch happened to produce.
        best = load_checkpoint(output_dir / "best.pt", device=device)
        model.load_state_dict(best["model_state"])
        test_set = CharDataset(config.manifest, "test", image_size=config.image_size)
        test_metrics = evaluate(
            model, make_loader(test_set, shuffle=False), criterion, device, num_classes
        )
        results["test"] = test_metrics
        print(
            f"Test (best.pt): loss={test_metrics['loss']:.4f} "
            f"accuracy={test_metrics['accuracy']:.4f}"
        )

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(
        f"Wrote {output_dir / 'best.pt'}, {output_dir / 'last.pt'}, {output_dir / 'metrics.json'}"
    )
    return output_dir


if __name__ == "__main__":
    main()
