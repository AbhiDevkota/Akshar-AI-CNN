"""Predict one isolated character image from a checkpoint.

Usage:
    python -m akshar_cnn.predict --checkpoint runs/exp1/best.pt \
        --image path/to/character.png [--top-k 3]
"""

import argparse

import torch

from .checkpoint import build_model_from_checkpoint, load_checkpoint
from .cli import ensure_utf8_stdout
from .dataset import load_image_tensor
from .train import resolve_device


def predict_image(model, idx_to_class, image_path, image_size: int, device, top_k: int = 3):
    """Return [(label, probability), ...] sorted by probability, best first."""
    image = load_image_tensor(image_path, image_size).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        probabilities = torch.softmax(model(image), dim=1)[0]
    ranked = probabilities.argsort(descending=True).tolist()
    k = max(1, min(top_k, len(ranked)))
    return [(idx_to_class[i], probabilities[i].item()) for i in ranked[:k]]


def main(argv=None):
    ensure_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, help="e.g. runs/exp1/best.pt")
    parser.add_argument("--image", required=True, help="one cropped handwritten character image")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device=device)
    class_to_idx = checkpoint["class_to_idx"]
    idx_to_class = {i: label for label, i in class_to_idx.items()}
    config = checkpoint.get("config", {})
    image_size = int(config.get("image_size", 64))

    model = build_model_from_checkpoint(checkpoint).to(device)
    predictions = predict_image(
        model, idx_to_class, args.image, image_size, device, top_k=args.top_k
    )
    for label, probability in predictions:
        print(f"{label}\t{probability:.4f}")
    return predictions


if __name__ == "__main__":
    main()
