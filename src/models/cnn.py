"""Exercise 2: CNN with three trainable layers (baseline for Exercise 3)."""
from torch import nn


class CNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),    # trainable layer 1
            nn.ReLU(),
            nn.MaxPool2d(2),                               # 32x32 -> 16x16
            nn.Conv2d(64, 128, kernel_size=3, padding=1),  # trainable layer 2
            nn.ReLU(),
            nn.MaxPool2d(2),                               # 16x16 -> 8x8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, num_classes),           # trainable layer 3
        )

    def forward(self, x):
        return self.classifier(self.features(x))