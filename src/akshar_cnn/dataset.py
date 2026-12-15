"""Dataset for the isolated-character classifier.

Data contract (see data/README.md):
  * Images live in data/raw/<label>/<image>, e.g. data/raw/क/001.png
  * make_manifest.py turns that tree into data/manifest.csv with columns
    path,label,split. Paths in the manifest are relative to the
    manifest's own directory (or absolute).
  * This module loads one split ("train" / "val" / "test") at a time.

class_to_idx is built from every label in the manifest, sorted, so the
mapping is identical across splits and reproducible between runs. The
mapping is saved in each checkpoint and must be reused at prediction time.
"""

import csv
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str
    split: str


def load_manifest(manifest_path):
    """Read a manifest CSV. Returns (samples, class_to_idx, manifest_dir)."""
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. "
            "Create one with: python -m akshar_cnn.make_manifest"
        )
    manifest_dir = manifest_path.parent
    samples = []
    with manifest_path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"path", "label", "split"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"{manifest_path} must have columns path,label,split; got {reader.fieldnames}"
            )
        for row in reader:
            rel = Path(row["path"].strip())
            path = rel if rel.is_absolute() else manifest_dir / rel
            samples.append(
                Sample(path=path, label=row["label"].strip(), split=row["split"].strip())
            )
    if not samples:
        raise ValueError(f"Manifest {manifest_path} has no rows.")
    labels = sorted({s.label for s in samples})
    class_to_idx = {label: i for i, label in enumerate(labels)}
    return samples, class_to_idx, manifest_dir


def count_splits(manifest_path):
    """Counter of samples per split, without loading any images."""
    samples, _class_to_idx, _dir = load_manifest(manifest_path)
    return Counter(s.split for s in samples)


def resize_pad(image: Image.Image, size: int) -> Image.Image:
    """Resize preserving aspect ratio, pad with white to size x size.

    Squashing a character into a square would distort stroke proportions;
    padding keeps the shape and puts features at a consistent scale.
    Assumes ink-on-white (dark on light), as in paper scans/photos.
    """
    width, height = image.size
    scale = size / max(width, height)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = image.resize(new_size, Image.Resampling.LANCZOS)
    canvas = Image.new("L", (size, size), color=255)
    offset = ((size - new_size[0]) // 2, (size - new_size[1]) // 2)
    canvas.paste(resized, offset)
    return canvas


def load_image_tensor(image_path, image_size: int = 64, augment: bool = False) -> torch.Tensor:
    """Load one grayscale image as a (1, image_size, image_size) float tensor.

    Pixel values are mapped from [0, 255] to [-1, 1]. Augmentation (train
    split only) is a small rotation and shift — deliberately mild, since
    strong transforms can destroy Devanagari vowel signs and other marks.
    """
    with Image.open(image_path) as img:
        image = img.convert("L")
        if augment:
            angle = random.uniform(-10, 10)
            image = image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)
        image = resize_pad(image, image_size)
        if augment:
            max_shift = max(1, image_size // 16)
            dx = random.randint(-max_shift, max_shift)
            dy = random.randint(-max_shift, max_shift)
            image = image.transform(
                (image_size, image_size),
                Image.Transform.AFFINE,
                (1, 0, -dx, 0, 1, -dy),
                resample=Image.Resampling.BILINEAR,
                fillcolor=255,
            )
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    return torch.from_numpy(np.ascontiguousarray(array)).unsqueeze(0)


class CharDataset(Dataset):
    """One split of the manifest: (image tensor, label index) pairs."""

    def __init__(self, manifest_path, split: str, image_size: int = 64, augment: bool = False):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        samples, self.class_to_idx, _dir = load_manifest(manifest_path)
        self.samples = [s for s in samples if s.split == split]
        if not self.samples:
            raise ValueError(
                f"No samples with split={split!r} in {manifest_path}. "
                "Regenerate it with python -m akshar_cnn.make_manifest "
                "(check --val-ratio/--test-ratio), or merge val into train "
                "if you genuinely have no separate evaluation data."
            )
        self.split = split
        self.image_size = image_size
        # Augmentation only ever applies to training data.
        self.augment = augment and split == "train"

    @property
    def idx_to_class(self):
        return {i: label for label, i in self.class_to_idx.items()}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        image = load_image_tensor(sample.path, self.image_size, augment=self.augment)
        return image, self.class_to_idx[sample.label]
