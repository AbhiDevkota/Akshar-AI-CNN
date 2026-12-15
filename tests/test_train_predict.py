"""End-to-end smoke test: manifest -> 2 training epochs -> checkpoint -> predict.

Uses 18 tiny synthetic images at 32x32 so it runs in seconds on CPU.
This proves the pipeline works; it says nothing about real handwriting accuracy.
"""

import json

from test_dataset_and_manifest import LABELS, write_images

from akshar_cnn import predict, train
from akshar_cnn.make_manifest import build_manifest


def test_train_then_predict(tmp_path):
    data_dir = tmp_path / "raw"
    write_images(data_dir, per_label=6)
    manifest = tmp_path / "manifest.csv"
    build_manifest(data_dir, manifest, seed=42)
    output_dir = tmp_path / "exp1"

    returned = train.main(
        [
            "--manifest",
            str(manifest),
            "--output-dir",
            str(output_dir),
            "--image-size",
            "32",
            "--epochs",
            "2",
            "--batch-size",
            "4",
            "--no-augment",
            "--device",
            "cpu",
        ]
    )
    assert returned == output_dir
    assert (output_dir / "best.pt").is_file()
    assert (output_dir / "last.pt").is_file()

    with (output_dir / "metrics.json").open(encoding="utf-8") as f:
        results = json.load(f)
    assert len(results["history"]) == 2
    assert results["class_to_idx"] == {"क": 0, "ख": 1, "ग": 2}
    assert results["test"] is not None
    assert 0.0 <= results["test"]["accuracy"] <= 1.0
    assert len(results["test"]["confusion_matrix"]) == 3

    sample_image = next((data_dir / "क").glob("*.png"))
    predictions = predict.main(
        [
            "--checkpoint",
            str(output_dir / "best.pt"),
            "--image",
            str(sample_image),
            "--top-k",
            "2",
            "--device",
            "cpu",
        ]
    )
    assert len(predictions) == 2
    assert predictions[0][1] >= predictions[1][1]
    assert {label for label, _prob in predictions} <= set(LABELS)
