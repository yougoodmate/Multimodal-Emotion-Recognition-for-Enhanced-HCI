# mmemo/models/vision_cnn.py
from __future__ import annotations
import torch
import torch.nn as nn

class TinyResNet(nn.Module):
    """A small ResNet-like encoder for facial frames (single frame).
    Input: (B, 3, H, W) → Output: (B, out_dim)
    """
    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._block(32, 64, stride=2)
        self.layer2 = self._block(64, 128, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(128, out_dim)

    def _block(self, c_in: int, c_out: int, stride: int) -> nn.Sequential:
        down = nn.Sequential()
        if stride != 1 or c_in != c_out:
            down = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride), nn.BatchNorm2d(c_out))
        return nn.Sequential(
            Residual(
                nn.Sequential(
                    nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1),
                    nn.BatchNorm2d(c_out),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(c_out, c_out, 3, padding=1),
                    nn.BatchNorm2d(c_out),
                ),
                downsample=down if len(down) else None
            ),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.pool(x).flatten(1)
        x = self.fc(x)
        return x

class Residual(nn.Module):
    def __init__(self, fn: nn.Module, downsample: nn.Module | None = None):
        super().__init__()
        self.fn = fn
        self.downsample = downsample
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.fn(x)
        if self.downsample:
            identity = self.downsample(x)
        return out + identity
