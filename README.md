# Akshar-AI-CNN

A learning project to build handwritten Nepali Devanagari OCR from scratch.

The end goal is simple to state: take a photo or scan of handwritten Nepali
notes and turn it into Unicode Nepali text. The study notes are in
[`docs/`](docs/); the Week 2 code — dataset, baseline CNN, training,
evaluation, and single-image prediction — is in `src/akshar_cnn/`.

## Status

- Done: CNN theory, implementation/training notes, and where CNNs fit in
  an OCR pipeline (the three docs below), plus the Week 2 classifier code
  scaffold with tests (`python -m pytest` passes on synthetic fixture
  images — that checks the plumbing, not handwriting accuracy).
- Not done yet: no real handwritten dataset is bundled, so nothing has
  been trained on actual Nepali handwriting yet. No line-level OCR, no demo.

## Quickstart

Needs Python 3.10+. From the repo root:

```sh
pip install -e ".[dev]"

# 1. Put one cropped character per image in data/raw/<character>/.
#    Exact layout and assumptions: data/README.md
# 2. Build the train/val/test manifest:
python -m akshar_cnn.make_manifest

# 3. Train the baseline classifier (writes runs/exp1/best.pt, last.pt,
#    metrics.json — including the test confusion matrix):
python -m akshar_cnn.train --epochs 20 --output-dir runs/exp1

# 4. Predict a single character:
python -m akshar_cnn.predict --checkpoint runs/exp1/best.pt --image path/to/character.png

# Tests / lint:
python -m pytest
python -m ruff check src tests
```

All training settings are CLI flags (`--help` lists them) and the resolved
config is saved in each checkpoint and in `metrics.json`, so a run can be
reproduced from its output folder alone. Dependencies live in
`pyproject.toml` only — there is no separate `requirements.txt` to drift.

## Why Devanagari, and why it is not just "classify one image"

A single-character classifier is only the first milestone. Real handwritten
Nepali has problems a plain classifier does not solve:

- The headline (शिरोरेखा) connects characters across a word, so characters
  do not always come as separate blobs.
- Matras and other marks sit above, below, before, or after the base
  consonant, and a visually single character can be several Unicode code
  points.
- Conjuncts (संयुक्त अक्षर) form complex shapes, and handwriting varies a
  lot between writers in slant, spacing, and stroke thickness.
- A line of notes is a variable-length sequence, not one label per image.

That is why the plan has two stages:

1. **Isolated character classifier (first)** — one cropped character in,
   one predicted character out. This tests the dataset, preprocessing,
   training, and evaluation pipeline before touching full lines.
2. **Line-level recognizer (later)** — a CNN turns a whole line image into
   a sequence of visual features, a BiLSTM adds left/right context, and
   CTC trains/decodes the transcription without needing the exact pixel
   column of every character. This CNN + BiLSTM + CTC setup (the CRNN
   idea) is a candidate baseline to test, not a finished architecture.

## Plan

Taken from [docs/03-cnns-in-ocr.md](docs/03-cnns-in-ocr.md):

| Week | Goal | State |
|---|---|---|
| 1 | CNNs, tensors, training fundamentals | Notes written — see `docs/` |
| 2 | Train a CNN on isolated handwritten characters | Code scaffold ready; needs a real dataset |
| 3 | Sequence recognition, BiLSTM, CTC, label encoding | Planned |
| 4 | First line-level CNN + BiLSTM + CTC recognizer | Planned |
| 5 | Error analysis and data/model improvements | Planned |
| 6 | Demo, documentation, portfolio release | Planned |

Planned framework for the first model is PyTorch. OpenCV may be used for
preprocessing/visualisation. The OpenCV + Tesseract tutorial in doc 03 is
a reference for the basic OCR workflow only — it is not this project's
model, and its English (`lang="eng"`) example says nothing about Nepali
handwriting. Same for PaddleOCR: a reference, not a borrowed recognizer.

## Docs in this repo

Read them in order:

1. [01 — Introduction to CNNs](docs/01-introduction-to-cnn.md) — what
   convolution, kernels, ReLU, and pooling do, and why aggressive pooling
   is risky when small Devanagari marks matter.
2. [02 — Implementing a CNN](docs/02-implementing-a-cnn.md) — dataset and
   preprocessing decisions (including writer-aware splits so the test
   score means something), the PyTorch training loop, and evaluating with
   accuracy/F1/confusion matrix instead of training accuracy alone.
3. [03 — CNNs in OCR](docs/03-cnns-in-ocr.md) — text detection vs.
   recognition, CRNN + BiLSTM + CTC, and the Devanagari-specific issues.

## Repo layout

```text
.
├── LICENSE
├── README.md
├── pyproject.toml            # dependencies, packaging, pytest/ruff config
├── data/
│   ├── README.md             # expected image layout (no data bundled yet)
│   └── raw/                  # <character>/<image> files go here (gitignored)
├── docs/                     # study notes, read in order 01 -> 03
│   ├── 01-introduction-to-cnn.md
│   ├── 02-implementing-a-cnn.md
│   └── 03-cnns-in-ocr.md
├── src/akshar_cnn/
│   ├── config.py             # default training configuration
│   ├── dataset.py            # manifest loading, image preprocessing
│   ├── make_manifest.py      # data/raw tree -> data/manifest.csv (splits)
│   ├── model.py              # baseline CNN (SimpleCNN)
│   ├── checkpoint.py         # save/load .pt with config + class mapping
│   ├── cli.py                # UTF-8 stdout for Devanagari on Windows consoles
│   ├── train.py              # training loop, evaluation, metrics.json
│   └── predict.py            # single-image prediction from a checkpoint
└── tests/                    # smoke tests on synthetic fixture images
```

Training outputs go to `runs/<name>/` (gitignored). There are deliberately
no placeholder folders for the later line-level OCR stages — those modules
get added when that work starts.

## Sources used in the docs

These are the same links cited at the end of each doc, kept here so they
can be checked without hunting through the notes:

**CNN basics**

- [GeeksforGeeks — Convolutional Neural Network (CNN) in Deep Learning](https://www.geeksforgeeks.org/deep-learning/convolutional-neural-network-cnn-in-machine-learning/) — main study source for doc 01.
- [Stanford CS231n — Convolutional Neural Networks](https://cs231n.github.io/convolutional-networks/) — convolution, pooling, feature maps, architecture choices.
- [NVIDIA — Convolutional Neural Network](https://developer.nvidia.com/discover/convolutional-neural-network) — short overview of convolution and learned filters.

**PyTorch implementation**

- [PyTorch — Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) — tensors, datasets, models, autograd, optimisation, saving/loading.
- [PyTorch — Build the Neural Network](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html)
- [PyTorch — Optimization / Training](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)
- [GeeksforGeeks — Implementation of a CNN based Image Classifier using PyTorch](https://www.geeksforgeeks.org/machine-learning/implementation-of-a-cnn-based-image-classifier-using-pytorch/) — practical PyTorch example (CIFAR-10, not Nepali data).
- [GeeksforGeeks — Introduction to Convolution Neural Network](https://www.geeksforgeeks.org/machine-learning/introduction-convolution-neural-network/) — study source supplied for doc 02.

**OCR and sequence recognition**

- [Shi, Bai & Yao (2016) — CRNN paper](https://arxiv.org/abs/1507.05717) — the CNN + recurrent model + CTC approach.
- [GeeksforGeeks — Text Detection and Extraction using OpenCV and OCR](https://www.geeksforgeeks.org/python/text-detection-and-extraction-using-opencv-and-ocr/) — OpenCV/Tesseract workflow reference for doc 03.
- [OpenCV — Image Processing](https://docs.opencv.org/4.x/d2/d96/tutorial_py_table_of_contents_imgproc.html)
- [PaddleOCR — Text Recognition Module](https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_recognition.html) — reference only, not adopted as the model.
- [PaddleOCR — General OCR Pipeline](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/pipeline_usage/OCR.en.md)

## License

GNU General Public License v3 — see [LICENSE](LICENSE).
Copyright (C) 2026 Abhi Devkota.
