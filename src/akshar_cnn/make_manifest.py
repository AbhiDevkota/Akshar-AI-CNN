"""Build data/manifest.csv from a folder-per-character image tree.

Usage:
    python -m akshar_cnn.make_manifest [--data-dir data/raw] \
        [--out data/manifest.csv] [--seed 42] \
        [--val-ratio 0.15] [--test-ratio 0.15]

The split is stratified (done separately within each character class) and
deterministic for a given seed and file list. Note: this splits randomly
per image. Once the dataset records who wrote each sample, split by
writer instead — random splits can leak one writer's style into both
train and test and inflate the score (see docs/02-implementing-a-cnn.md).
"""

import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path

from .cli import ensure_utf8_stdout
from .dataset import IMAGE_EXTENSIONS


@dataclass(frozen=True)
class ManifestRow:
    path: str  # relative to the manifest directory, or absolute
    label: str
    split: str


def scan_data_dir(data_dir) -> dict:
    """{label: [image paths]} from data_dir/<label>/<image> subfolders."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Data directory not found: {data_dir}. "
            "Create data/raw/<character>/ and put one character image per file."
        )
    by_label = {}
    for subdir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        images = sorted(
            p for p in subdir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if images:
            by_label[subdir.name] = images
    if not by_label:
        raise ValueError(
            f"No images found under {data_dir}. Expected "
            "data/raw/<character>/<image> (see data/README.md)."
        )
    return by_label


def _split_counts(n: int, val_ratio: float, test_ratio: float):
    """(n_train, n_val, n_test) for one class, keeping >=1 train sample."""
    if n == 1:
        return 1, 0, 0
    n_test = max(1, round(n * test_ratio)) if test_ratio > 0 else 0
    n_val = max(1, round(n * val_ratio)) if val_ratio > 0 else 0
    while n_test + n_val >= n:  # always leave at least one training sample
        if n_test > n_val and n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1
        else:
            break
    return n - n_val - n_test, n_val, n_test


def stratified_split(
    by_label: dict, val_ratio: float = 0.15, test_ratio: float = 0.15, seed: int = 42
):
    rng = random.Random(seed)
    rows = []
    for label in sorted(by_label):
        paths = list(by_label[label])  # already sorted: deterministic
        rng.shuffle(paths)
        n_train, n_val, _n_test = _split_counts(len(paths), val_ratio, test_ratio)
        for i, path in enumerate(paths):
            if i < n_train:
                split = "train"
            elif i < n_train + n_val:
                split = "val"
            else:
                split = "test"
            rows.append((path, label, split))
    return rows


def build_manifest(
    data_dir, out_path, seed: int = 42, val_ratio: float = 0.15, test_ratio: float = 0.15
) -> dict:
    data_dir = Path(data_dir)
    out_path = Path(out_path)
    by_label = scan_data_dir(data_dir)
    assignments = stratified_split(by_label, val_ratio, test_ratio, seed)

    manifest_dir = out_path.parent.resolve()
    rows = []
    for path, label, split in assignments:
        absolute = path.resolve()
        try:
            stored = str(absolute.relative_to(manifest_dir))
        except ValueError:
            stored = str(absolute)
        rows.append(ManifestRow(path=stored, label=label, split=split))
    rows.sort(key=lambda r: (r.label, r.path))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "split"])
        for row in rows:
            writer.writerow([row.path, row.label, row.split])

    counts = {"total": len(rows), "train": 0, "val": 0, "test": 0}
    for row in rows:
        counts[row.split] += 1
    counts["per_label"] = {label: len(paths) for label, paths in sorted(by_label.items())}
    return counts


def main(argv=None):
    ensure_utf8_stdout()
    parser = argparse.ArgumentParser(
        description="Build a manifest CSV from data/raw/<label>/<image>."
    )
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--out", default="data/manifest.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    args = parser.parse_args(argv)
    if args.val_ratio < 0 or args.test_ratio < 0 or args.val_ratio + args.test_ratio >= 1:
        parser.error("--val-ratio and --test-ratio must be >= 0 and sum to < 1")

    counts = build_manifest(
        args.data_dir,
        args.out,
        seed=args.seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    print(
        f"Wrote {args.out}: {counts['total']} images "
        f"(train={counts['train']}, val={counts['val']}, test={counts['test']})"
    )
    for label, n in counts["per_label"].items():
        print(f"  {label}: {n}")
    return counts


if __name__ == "__main__":
    main()
