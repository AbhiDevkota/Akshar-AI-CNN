# 01 — Introduction to Convolutional Neural Networks (CNNs)

> Learning notes for the Nepali handwritten Devanagari OCR project.
>
> **Purpose:** Understand what a CNN is, why it is useful for images, and what its main building blocks do. This document is a study note, not a claim that the project model has already been implemented.

## 1. What is a CNN?

A **Convolutional Neural Network (CNN)** is a type of neural network designed to learn patterns from grid-like data. Images are a common example because they are represented as grids of pixel values.

A normal image contains far more than a list of unrelated numbers: nearby pixels form edges, strokes, curves, textures, and shapes. CNNs preserve and use this spatial structure while learning visual features from examples.

For handwritten Devanagari, a CNN can learn visual patterns such as:

- Horizontal, vertical, and curved strokes.
- The headline (शिरोरेखा) and how it connects across characters.
- Loops, corners, dots, and other small marks.
- Combinations of simpler strokes that help distinguish visually similar characters.

The network is not given a hand-written rule for every character. During training, it adjusts its filter weights to become useful for the recognition task.

## 2. The main parts of a CNN

A basic image-classification CNN often contains the following stages:

1. **Input:** Receives an image tensor, for example height × width × channels.
2. **Convolution:** Applies learnable filters (kernels) to local image regions and creates feature maps.
3. **Activation:** Adds non-linearity. ReLU is a common choice.
4. **Pooling / downsampling:** Reduces the spatial size of feature maps. Max pooling keeps the largest value in each local region.
5. **Classifier head:** Combines extracted features and produces class scores. A softmax is often applied when probabilities are needed.

> A classification CNN often uses flattening and fully connected layers near the end. An OCR recognizer that must preserve reading order may use a different head, such as a sequence model and CTC. See [03 — CNNs in OCR](03-cnns-in-ocr.md).

## 3. Convolution and filters

A **kernel** (or filter) is a small matrix of learnable numbers. It slides over an image or feature map. At each position, the network multiplies the filter values by the corresponding local image values and sums the results. Repeating this operation creates a **feature map**.

The following GeeksforGeeks illustration shows the basic local-patch × kernel operation.

![Convolution operation: input patch and kernel produce an output feature map](https://media.geeksforgeeks.org/wp-content/uploads/20260216171605872248/178.webp)

*Image: GeeksforGeeks, “Convolutional Neural Network (CNN) in Deep Learning.” See the source article below.*

During training, the filter values are updated by backpropagation and an optimizer. Early layers often learn simple visual patterns; deeper layers can combine them into more complex patterns.

### Useful convolution terms

- **Kernel size:** Width and height of the filter, such as 3 × 3.
- **Stride:** How many pixels the filter moves at each step.
- **Padding:** Extra border values added around an input, often to control output dimensions and preserve edge information.
- **Channels:** Separate feature maps. An RGB image has three input channels; later CNN layers can have many learned channels.

## 4. Activation functions

A convolution by itself is a linear operation. An activation function adds non-linearity so the network can learn more complex relationships.

A common activation is **ReLU**:

\[
\operatorname{ReLU}(x) = \max(0, x)
\]

It replaces negative values with zero and leaves positive values unchanged.

## 5. Pooling and downsampling

Pooling reduces the width and height of feature maps. With 2 × 2 max pooling and stride 2, each non-overlapping 2 × 2 region is replaced by its maximum value. This reduces computation, but it also discards some spatial detail.

![Working of a CNN with convolution and max-pooling stages](https://media.geeksforgeeks.org/wp-content/uploads/20250207123959732912/Working-of-CNN_.webp)

*Image: GeeksforGeeks CNN architecture illustration.*

**OCR-specific caution:** aggressive pooling can remove small marks or fine details. Devanagari vowel signs, dots, and other modifiers can be important, so a handwriting recognizer must preserve enough vertical and horizontal resolution. Pooling choices should be tested rather than copied blindly from an image-classification example.

## 6. Classification output

For isolated-character classification, the final layer can produce one score per class. For example, if the label set contains क, ख, ग, घ, and other classes, the model returns a score for each possible character. The highest-scoring class is the prediction.

This is appropriate when each input image contains one labelled character. It is not, by itself, a complete solution for recognizing a whole handwritten line. A line contains a sequence of characters with variable length; that requires sequence recognition, discussed in [03 — CNNs in OCR](03-cnns-in-ocr.md).

## 7. Why CNNs are relevant to this project

The first model milestone is an **isolated handwritten-character classifier**. A CNN is a useful starting point because it can learn visual features from labelled character images.

Later, the CNN can become the visual feature extractor in a larger handwriting-recognition model. Instead of immediately reducing an image to one class, the OCR model keeps a sequence of visual features and passes them to a sequence recognizer.

## 8. Strengths and limitations

**Strengths**

- Learns visual features directly from labelled examples.
- Uses local connectivity and shared filters, making it more suitable for images than a plain fully connected network in many vision tasks.
- Can learn increasingly complex visual patterns through stacked layers.

**Limitations**

- Needs representative, correctly labelled training data.
- Can overfit when the dataset is small or not diverse.
- Excessive downsampling can erase fine character details.
- A simple CNN classifier does not automatically solve text-line segmentation, character ordering, or variable-length transcription.

## 9. Key terms to remember

| Term | Meaning |
|---|---|
| Tensor | A multi-dimensional array of numbers used to represent inputs and model values. |
| Kernel / filter | Learnable weights that scan local regions. |
| Feature map | Output produced by applying a filter. |
| ReLU | A common non-linear activation function. |
| Pooling | A downsampling operation over feature maps. |
| Epoch | One complete pass through the training dataset. |
| Batch | A subset of examples processed together. |
| Loss | A number measuring how far predictions are from their targets. |
| Backpropagation | The process used to calculate gradients for model parameters. |

## 10. Sources and further reading

### Original study source

- [GeeksforGeeks — Convolutional Neural Network (CNN) in Deep Learning](https://www.geeksforgeeks.org/deep-learning/convolutional-neural-network-cnn-in-machine-learning/)

### Additional references

- [Stanford CS231n — Convolutional Neural Networks](https://cs231n.github.io/convolutional-networks/) — a deeper explanation of convolution, pooling, feature maps, and architecture choices.
- [NVIDIA — Convolutional Neural Network](https://developer.nvidia.com/discover/convolutional-neural-network) — concise overview of convolution and learned filters.
- [PyTorch — Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) — framework concepts that will be useful when implementing the model.

---

[Next: 02 — Implementing a CNN](02-implementing-a-cnn.md) · [Next: 03 — CNNs in OCR](03-cnns-in-ocr.md)
