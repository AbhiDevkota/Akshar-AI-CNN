# 02 — Implementing a Convolutional Neural Network

> Learning notes for the Nepali handwritten Devanagari OCR project.
>
> **Purpose:** Understand the practical workflow for building, training, and evaluating a CNN. The example concepts here are for learning; the final Nepali model architecture and hyperparameters will be selected through experiments.

## 1. From CNN theory to an implementation

A CNN implementation is more than writing convolution layers. A complete experiment needs:

1. A labelled dataset.
2. A repeatable preprocessing pipeline.
3. A model architecture.
4. A loss function and optimizer.
5. A training loop.
6. Validation and test evaluation.
7. Saved weights, configuration, and experiment notes.

The overall workflow is:

```text
Images + labels
      ↓
Dataset and preprocessing
      ↓
DataLoader / batches
      ↓
CNN forward pass
      ↓
Loss calculation
      ↓
Backpropagation
      ↓
Optimizer updates weights
      ↓
Validation and evaluation
      ↓
Save the trained model
```

## 2. Framework choice: PyTorch

This project plans to use **PyTorch** for the first custom model. PyTorch provides tensors, automatic differentiation, neural-network building blocks, optimizers, and GPU support. We can define the architecture ourselves while using the framework for the underlying tensor operations and gradient calculations.

- [PyTorch — Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)
- [PyTorch — Build the Neural Network](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html)
- [PyTorch — Optimization / Training](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)

## 3. Dataset and preprocessing

For an isolated-character classifier, each training sample should contain an image and its correct character label.

Before training, inspect the data and decide on consistent rules for:

- Image format and colour mode (grayscale may be sufficient for ink-on-paper samples).
- Image dimensions and aspect-ratio handling.
- Foreground/background polarity.
- Normalization of pixel values.
- Deskewing, cropping, and border handling, if justified by the data.
- Train, validation, and test splits.

Do not put near-duplicate images from the same writer or source page into both training and test sets if that would make the test score misleading. Where possible, split by writer or notebook/page source to measure generalization to unseen handwriting.

### Data augmentation

Small, realistic changes can help the model handle natural handwriting variation. Possible experiments include slight rotation, translation, scale changes, and brightness/contrast variation. Augmentation must preserve the identity of the character. Strong transformations can change or destroy important Devanagari marks, so visually inspect augmented samples.

## 4. A simple CNN architecture

A starter classifier might follow this pattern:

```text
Input image
    ↓
Convolution → ReLU → Pooling
    ↓
Convolution → ReLU → Pooling
    ↓
Convolution → ReLU
    ↓
Flatten / feature aggregation
    ↓
Fully connected layer
    ↓
Output scores (one per character class)
```

This is only a conceptual baseline. The input dimensions, channel counts, number of layers, and classifier head should be selected based on the dataset and measured performance.

![GeeksforGeeks CNN implementation sample data](https://media.geeksforgeeks.org/wp-content/uploads/20250725112112941289/original.webp)

*Image: sample CIFAR-10 data used in the GeeksforGeeks PyTorch CNN implementation article. It illustrates the kind of image batch used in a classification tutorial; it is not a Nepali handwriting dataset.*

## 5. Training loop concepts

For each batch, a typical supervised training step is:

1. Move images and labels to the selected device (CPU or GPU).
2. Run the model to obtain predictions (forward pass).
3. Calculate the loss between predictions and correct labels.
4. Clear old gradients.
5. Backpropagate the loss to calculate gradients.
6. Ask the optimizer to update model parameters.

In PyTorch, the core operations commonly look like this:

```python
optimizer.zero_grad()
logits = model(images)
loss = criterion(logits, labels)
loss.backward()
optimizer.step()
```

This is a conceptual training-step snippet, not a complete runnable training script. It assumes `model`, `images`, `labels`, `criterion`, and `optimizer` have already been defined.

### Important training terms

- **Logits:** Raw class scores produced by the model before a probability transformation.
- **Cross-entropy loss:** A common loss for single-label, multi-class classification.
- **Optimizer:** Updates model parameters using gradients. Adam and SGD are common choices.
- **Learning rate:** Controls the size of optimizer updates.
- **Batch size:** Number of samples processed in one training step.
- **Epoch:** One pass through the full training dataset.

![GeeksforGeeks CNN training output showing loss over epochs](https://media.geeksforgeeks.org/wp-content/uploads/20250725112112763913/training.webp)

*Image: training output from the GeeksforGeeks PyTorch CNN tutorial. A decreasing training loss can indicate learning, but validation results are also required to detect overfitting.*

## 6. Evaluation: do not rely only on training accuracy

After training, evaluate the model on data it did not train on.

For isolated-character classification, useful metrics include:

- **Accuracy:** Fraction of samples whose predicted class is correct.
- **Precision and recall:** Useful when some character classes are much more common than others.
- **F1 score:** Combines precision and recall.
- **Confusion matrix:** Shows which character classes the model confuses with one another.

Review errors visually. For this project, it will be especially useful to inspect confusions between visually similar handwritten characters and samples where vowel signs or other marks are faint or clipped.

![GeeksforGeeks example of CNN model predictions](https://media.geeksforgeeks.org/wp-content/uploads/20250725112112506051/final.webp)

*Image: predictions from the GeeksforGeeks CIFAR-10 example. The same kind of comparison can be made for our Nepali character classes.*

A low training loss with poor validation performance can indicate **overfitting**. A model that performs well on random samples from the same writer but poorly on unseen writers may have learned writer-specific patterns rather than general character features.

## 7. How this connects to the Nepali OCR milestones

The first CNN milestone is deliberately limited:

**Input:** One cropped handwritten character image.  
**Output:** One predicted character class.

This gives us a way to test the dataset, preprocessing, model training, and evaluation pipeline before tackling full text recognition.

The later OCR model has a different output requirement: it must transcribe a sequence of characters from a line image. A classifier that predicts one class for one image is not sufficient for that task. The CNN feature extractor can be reused, but the recognition head and training objective need to change. See [03 — CNNs in OCR](03-cnns-in-ocr.md).

## 8. Practical checklist for the first experiment

- [ ] Confirm that every image has a correct label.
- [ ] Inspect class counts and identify rare classes.
- [ ] Create writer-aware or source-aware train/validation/test splits where possible.
- [ ] Display a batch after preprocessing to catch mistakes.
- [ ] Build a small baseline CNN.
- [ ] Train while recording training and validation loss.
- [ ] Calculate test accuracy and a confusion matrix.
- [ ] Save the model weights and class-to-index mapping.
- [ ] Record the experiment settings so it can be reproduced.

## 9. Sources and further reading

### Original study source supplied for this topic

- [GeeksforGeeks — Introduction to Convolution Neural Network](https://www.geeksforgeeks.org/machine-learning/introduction-convolution-neural-network/)

### Additional practical reference

- [GeeksforGeeks — Implementation of a CNN based Image Classifier using PyTorch](https://www.geeksforgeeks.org/machine-learning/implementation-of-a-cnn-based-image-classifier-using-pytorch/) — a practical PyTorch example using CIFAR-10. This is a more directly relevant implementation reference for our planned framework than a framework-neutral introduction.
- [PyTorch — Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) — official end-to-end learning path covering tensors, datasets, models, autograd, optimization, and saving/loading.
- [Stanford CS231n — Convolutional Neural Networks](https://cs231n.github.io/convolutional-networks/) — deeper conceptual reference for architecture and operations.

---

[Previous: 01 — Introduction to CNN](01-introduction-to-cnn.md) · [Next: 03 — CNNs in OCR](03-cnns-in-ocr.md)
