"""Exercise 4: CNN with configurable width (kernels per layer) and depth (number of conv blocks)."""
from torch import nn


class ConfigurableCNN(nn.Module):
    """One conv block (Conv3x3 -> ReLU -> MaxPool2d) per entry in `channels`, then a linear classifier.

    ConfigurableCNN((64, 128)) is the same architecture as the Exercise 2 baseline CNN.
    """

    def __init__(self, channels=(64, 128), num_classes=10, image_size=32):
        super().__init__()
        layers, in_channels = [], 3
        for out_channels in channels:
            layers += [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
            in_channels = out_channels
        self.features = nn.Sequential(*layers)

        spatial = image_size // (2 ** len(channels))        # each pool halves the size
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels * spatial * spatial, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))