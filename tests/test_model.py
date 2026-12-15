import torch
from torch import nn

from akshar_cnn.model import build_model


def test_forward_shape_and_backward():
    model = build_model(num_classes=3, dropout=0.0)
    train_images = torch.randn(2, 1, 32, 32)
    labels = torch.tensor([0, 2])

    logits = model(train_images)
    assert logits.shape == (2, 3)

    loss = nn.CrossEntropyLoss()(logits, labels)
    loss.backward()
    first_conv = model.features[0][0]
    assert first_conv.weight.grad is not None
