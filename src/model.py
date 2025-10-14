from typing import Tuple

import torch
import torch.nn as nn


class HAR1DCNN(nn.Module):
    def __init__(self, num_channels: int = 9, num_classes: int = 6):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(num_channels, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # expects x shape (batch, time, channels)
        x = x.transpose(1, 2)  # to (batch, channels, time)
        x = self.feature_extractor(x)
        x = self.classifier(x)
        return x
