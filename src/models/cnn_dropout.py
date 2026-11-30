"""Exercise 3: baseline CNN with dropout before the classifier."""
from torch import nn

from src.models.cnn import CNN


class CNNDropout(CNN):
    def __init__(self, num_classes=10, p=0.5):
        super().__init__(num_classes)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p),                       # randomly zero 50% of features during training
            nn.Linear(128 * 8 * 8, num_classes),
        )