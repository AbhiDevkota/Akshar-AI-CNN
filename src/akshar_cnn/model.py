"""Baseline CNN for isolated handwritten-character classification.

Matches the conceptual baseline in docs/02-implementing-a-cnn.md:
convolution -> activation -> pooling blocks, then a classifier head with
one score per character class.

Two deliberate choices:
  * BatchNorm after each convolution (standard, stabilises training).
  * Adaptive average pooling to 4x4 before the fully connected head, so
    the head size does not depend on the input image size. Changing
    --image-size for an experiment then cannot break the classifier.
"""

from torch import nn


class SimpleCNN(nn.Module):
    def __init__(
        self, num_classes: int, in_channels: int = 1, dropout: float = 0.3, channels=(32, 64, 128)
    ):
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes must be >= 1")
        if len(channels) != 3:
            raise ValueError("channels must have exactly 3 entries")

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=3, padding=1),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        c1, c2, c3 = channels
        self.features = nn.Sequential(
            block(in_channels, c1),
            nn.MaxPool2d(2),  # /2 spatial size
            block(c1, c2),
            nn.MaxPool2d(2),  # /2 spatial size
            block(c2, c3),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_model(num_classes: int, dropout: float = 0.3) -> SimpleCNN:
    return SimpleCNN(num_classes=num_classes, dropout=dropout)
