"""Manifest building + dataset loading, on tiny synthetic images.

The shapes drawn here (ellipse/rectangle/triangle) are test fixtures only —
they verify the plumbing, they are not handwriting data.
"""

import csv

from PIL import Image, ImageDraw

from akshar_cnn.dataset import CharDataset, load_image_tensor
from akshar_cnn.make_manifest import build_manifest

LABELS = ["क", "ख", "ग"]


def write_images(root, per_label=9):
    for label in LABELS:
        folder = root / label
        folder.mkdir(parents=True)
        for i in range(per_label):
            image = Image.new("L", (40, 30), color=255)
            draw = ImageDraw.Draw(image)
            if label == "क":
                draw.ellipse([10 + i, 8, 30, 22], fill=0)
            elif label == "ख":
                draw.rectangle([10, 8 + i % 3, 30, 22], fill=0)
            else:
                draw.polygon([(20, 5), (10, 25), (30, 25)], fill=0)
            image.save(folder / f"{i:03d}.png")


def test_build_manifest_then_load_dataset(tmp_path):
    data_dir = tmp_path / "raw"
    write_images(data_dir)
    manifest = tmp_path / "manifest.csv"

    counts = build_manifest(data_dir, manifest, seed=42)
    assert counts["total"] == 27
    assert counts["train"] + counts["val"] + counts["test"] == 27
    assert counts["val"] >= 3 and counts["test"] >= 3

    with manifest.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {row["label"] for row in rows} == set(LABELS)
    # Paths in the manifest resolve relative to the manifest itself.
    assert all((tmp_path / row["path"]).is_file() for row in rows)

    dataset = CharDataset(manifest, "train", image_size=32)
    assert dataset.class_to_idx == {"क": 0, "ख": 1, "ग": 2}
    assert len(dataset) == counts["train"]

    image, label = dataset[0]
    assert image.shape == (1, 32, 32)
    assert -1.0 <= image.min().item() and image.max().item() <= 1.0
    assert 0 <= label < 3


def test_load_image_tensor_pads_to_square(tmp_path):
    wide = tmp_path / "wide.png"
    Image.new("L", (80, 20), color=255).save(wide)
    tensor = load_image_tensor(wide, image_size=32)
    assert tensor.shape == (1, 32, 32)
