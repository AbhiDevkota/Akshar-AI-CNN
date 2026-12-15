# 03 — CNNs in Optical Character Recognition (OCR)

> Learning notes for the Nepali handwritten Devanagari OCR project.
>
> **Purpose:** Understand where CNNs fit inside an OCR system, how text detection differs from text recognition, and why a full handwritten text recognizer often needs more than a CNN classifier.

## 1. What is OCR?

**Optical Character Recognition (OCR)** converts text contained in an image into machine-readable text. OCR is commonly used to digitize scanned documents, forms, signs, books, and other images containing text.

For this project, the target is more specific: **handwritten text recognition (HTR) for Nepali Devanagari**. The input may be a photograph or scan of handwritten class notes, and the output should be Unicode Nepali text.

![GeeksforGeeks sample input image containing text in different regions](https://media.geeksforgeeks.org/wp-content/uploads/20250505143102272326/Original-Image.png)

*Image: GeeksforGeeks OCR example showing text at different locations in an image.*

## 2. Text detection vs. text recognition

An OCR pipeline can contain two different tasks:

### Text detection / localization

Find **where** text appears in an image. A detector commonly returns bounding boxes or polygons around text regions.

### Text recognition

Read the text inside a detected region and produce a character sequence.

The GeeksforGeeks OpenCV + Tesseract example demonstrates an approachable pipeline: OpenCV loads and processes the image, while Tesseract performs recognition and can return text locations and confidence values.

![GeeksforGeeks example output with text bounding boxes](https://media.geeksforgeeks.org/wp-content/uploads/20250505143357135879/Output-image.png)

*Image: GeeksforGeeks example showing recognized text with bounding boxes.*

## 3. Important distinction: OpenCV + Tesseract is not the same as building a CNN OCR model

The supplied GeeksforGeeks article is useful for understanding image loading, preprocessing, text extraction, and bounding boxes. However, its example uses **OpenCV for image processing and Tesseract for OCR**. It does not implement the custom CNN + sequence-recognition model planned for this project.

That distinction matters:

| Component | Role |
|---|---|
| OpenCV | Image loading and image-processing operations such as grayscale conversion and thresholding. |
| Tesseract | An existing OCR engine that performs text recognition. |
| CNN | A neural-network feature extractor that learns visual patterns from training data. |
| Sequence recognizer | Uses ordered visual features to predict a variable-length text sequence. |
| CTC | A training objective and decoding approach often used when image positions are not explicitly aligned to individual labels. |

We can use OpenCV for preprocessing and visualization without using Tesseract as the recognizer in our final custom model.

## 4. Where does the CNN fit in a handwriting OCR model?

A CNN can process an entire text-line image and turn it into a sequence of visual feature vectors. Instead of immediately classifying the whole image as one character, it extracts features across the width of the line.

A classic architecture for this is **CRNN**: Convolutional Recurrent Neural Network. It combines:

1. **CNN feature extraction:** Learns visual patterns from the image.
2. **Sequence modeling:** A recurrent network such as BiLSTM processes the ordered features and uses context from both directions.
3. **CTC transcription:** Connectionist Temporal Classification trains the model to produce a target sequence without requiring a manually specified alignment between every image column and every output character.

Conceptually:

```text
Handwritten text-line image
          ↓
Image normalization / preprocessing
          ↓
CNN feature extractor
          ↓
Sequence of visual feature vectors
          ↓
BiLSTM (forward + backward context)
          ↓
Character probabilities at each time step
          ↓
CTC loss during training / CTC decoding at inference
          ↓
Recognized text sequence
```

This is a **candidate baseline architecture** for our project, not a final architecture decision. We will need to test image dimensions, feature-map downsampling, sequence length, label representation, and the handling of Devanagari Unicode sequences.

## 5. Why use a BiLSTM after the CNN?

A CNN is strong at learning local visual patterns. A text line is also an ordered sequence, and the identity of an unclear visual region can depend on nearby regions.

A **Bidirectional LSTM (BiLSTM)** processes the feature sequence in two directions:

- Forward: left to right.
- Backward: right to left.

The two directions provide contextual information from both sides of a position. This can help when handwriting is ambiguous, although it does not guarantee better results in every dataset or architecture.

## 6. What is CTC?

**Connectionist Temporal Classification (CTC)** is a loss function and decoding approach used for sequence tasks where the exact alignment between input time steps and target labels is unknown.

For handwriting OCR, the CNN + sequence model may produce many time-step predictions for a line, while the target transcription contains fewer characters. CTC handles this mismatch by considering possible alignments and using a special blank symbol. During decoding, repeated labels and blanks are collapsed into the output sequence according to CTC rules.

CTC is useful because we do not need to annotate the exact horizontal pixel position of every character. We still need accurate line-level images and their correct transcriptions.

## 7. Devanagari-specific considerations

Nepali Devanagari handwriting introduces challenges that should influence the data pipeline and model design:

- **Headline continuity:** The शिरोरेखा can connect characters across a word.
- **Matras and modifiers:** Vowel signs and other marks may appear above, below, before, or after the base consonant visually.
- **Conjuncts:** संयुक्त अक्षर can create complex shapes and ligatures.
- **Variable handwriting:** Slant, spacing, stroke thickness, size, and writing style vary between writers.
- **Unicode representation:** A visually perceived character may be represented by multiple Unicode code points. Label normalization and the chosen character/token inventory must be designed carefully.
- **Line segmentation:** Notes may contain skewed lines, margins, ruled paper, diagrams, or overlapping marks.

For this reason, a character-by-character classifier is a useful first milestone, but full line-level recognition is the more meaningful OCR goal.

## 8. What the GeeksforGeeks OCR tutorial teaches us

The supplied tutorial is still useful for learning the basic image-processing workflow:

1. Load an image with OpenCV.
2. Convert colour formats when needed.
3. Optionally convert to grayscale and apply thresholding.
4. Run an OCR engine on the processed image.
5. Retrieve recognized text and bounding-box information.
6. Visualize or save the annotated output.

Its sample code uses the English language option (`lang="eng"`). That is a tutorial configuration, not evidence that the same setup recognizes Nepali handwriting. Language availability depends on the OCR engine and installed language data.

For our own model, OpenCV can remain a preprocessing utility, while the CNN + BiLSTM + CTC network performs the learned recognition.

## 9. How this connects to the project plan

| Project stage | OCR-related goal |
|---|---|
| Week 1 | Understand CNNs, tensors, neural networks, and training fundamentals. |
| Week 2 | Train a CNN to classify isolated handwritten Nepali characters. |
| Week 3 | Study sequence recognition, BiLSTM, CTC, and text-label encoding. |
| Week 4 | Build a first line-level CNN + BiLSTM + CTC recognizer. |
| Week 5 | Evaluate errors and improve data/model choices. |
| Week 6 | Prepare a demo, technical documentation, and portfolio release. |

## 10. Sources and further reading

### Original study source supplied for this topic

- [GeeksforGeeks — Text Detection and Extraction using OpenCV and OCR](https://www.geeksforgeeks.org/python/text-detection-and-extraction-using-opencv-and-ocr/)

### Additional references

- [Shi, Bai & Yao (2016) — An End-to-End Trainable Neural Network for Image-based Sequence Recognition and Its Application to Scene Text Recognition (CRNN)](https://arxiv.org/abs/1507.05717) — foundational paper describing a CNN + recurrent sequence model + CTC approach.
- [PaddleOCR — Text Recognition Module](https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_recognition.html) — documentation describing text recognition as a component that receives text regions and converts them to editable text. PaddleOCR is an existing toolkit; we are using it as a reference, not adopting its pretrained recognizer as our custom model.
- [PaddleOCR — General OCR Pipeline](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/pipeline_usage/OCR.en.md) — overview of a modern OCR pipeline and its separate modules.
- [OpenCV — Image Processing](https://docs.opencv.org/4.x/d2/d96/tutorial_py_table_of_contents_imgproc.html) — official reference for image-processing operations.

---

[Previous: 01 — Introduction to CNN](01-introduction-to-cnn.md) · [Previous: 02 — Implementing a CNN](02-implementing-a-cnn.md)
