import torch
from torch import nn


def reference(frames, weights):
    return (frames * weights.unsqueeze(2)).sum(1)


class Denoiser(nn.Module):
    def __init__(self, fusion):
        super().__init__()
        self.fusion = fusion
        self.features = nn.Sequential(nn.Conv2d(9, 24, 3, padding=1), nn.ReLU(),
                                      nn.Conv2d(24, 24, 3, padding=1), nn.ReLU())
        self.weights = nn.Conv2d(24, 3, 1)
        self.detail = nn.Conv2d(24, 3, 3, padding=1)
        nn.init.zeros_(self.detail.bias)
        nn.init.normal_(self.detail.weight, std=0.001)

    def forward(self, frames):
        features = self.features(frames.flatten(1, 2))
        weights = torch.softmax(self.weights(features).float(), dim=1)
        return self.fusion(frames.float(), weights) + self.detail(features).float()
