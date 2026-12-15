"""Checkpoint save/load shared by train.py and predict.py.

A checkpoint is a single .pt file containing everything needed to reuse
the model later: weights, the class_to_idx mapping from training, the
resolved config (image size, dropout, ...), epoch, and metrics at the
time of saving. `best.pt` = lowest val loss / highest val accuracy so
far; `last.pt` = final epoch.
"""

from pathlib import Path

import torch

from .model import build_model

FORMAT_VERSION = 1


def save_checkpoint(path, model, class_to_idx, config: dict, epoch: int, metrics: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": FORMAT_VERSION,
            "model_state": model.state_dict(),
            "class_to_idx": dict(class_to_idx),
            "config": dict(config),
            "epoch": epoch,
            "metrics": metrics,
        },
        path,
    )
    return path


def load_checkpoint(path, device="cpu") -> dict:
    checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
    if checkpoint.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format: {checkpoint.get('format_version')!r} "
            f"(expected {FORMAT_VERSION}) in {path}"
        )
    return checkpoint


def build_model_from_checkpoint(checkpoint) -> torch.nn.Module:
    config = checkpoint.get("config", {})
    model = build_model(
        num_classes=len(checkpoint["class_to_idx"]),
        dropout=float(config.get("dropout", 0.3)),
    )
    model.load_state_dict(checkpoint["model_state"])
    return model
