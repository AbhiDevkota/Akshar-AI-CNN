# Data

No dataset is bundled with this repo yet — this folder is where yours goes.
Images and the generated manifest are gitignored (see `.gitignore`).

## Layout expected by the code

One folder per character, named with the character itself:

```text
data/
├── manifest.csv          <- generated, do not edit by hand
└── raw/
    ├── क/
    │   ├── 001.png
    │   └── 002.png
    ├── ख/
    │   └── ...
    └── ग/
        └── ...
```

Each image should contain one cropped handwritten character. JPG/PNG/BMP/
WebP/TIFF are accepted; the loader converts to grayscale, preserves aspect
ratio, pads with white to a square, and maps pixels to [-1, 1] (dark ink on
light paper). Note these assumptions before training — a photo with shadows
or a dark background needs preprocessing first.

## Create the manifest

```sh
python -m akshar_cnn.make_manifest
# defaults: data/raw -> data/manifest.csv, 70/15/15 stratified split, seed 42
```

This shuffles per character class and writes `path,label,split` rows.
Paths are stored relative to `manifest.csv`, so the `data/` folder can be
moved as a unit.

## Known limitation

The split is random per image. If you later record which writer wrote each
sample, split by writer instead: random splits put the same person's style
in train and test and make the test score look better than it is on unseen
handwriting (doc 02, "Dataset and preprocessing").
