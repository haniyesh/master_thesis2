"""PyTorch translation of the authors' MGI-CNN core (official MGICNN model.py).

Inputs follow the reference preprocessing: three ordered views [B,6,20,20]
(bottom/zoom-in, middle, top/zoom-out). This is not the earlier 24/32/40 3D CNN.
"""
from __future__ import annotations
import torch
from torch import nn


def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True)
    nn.init.normal_(conv.weight, mean=0.0, std=0.001)
    nn.init.zeros_(conv.bias)
    # TF layers.batch_normalization(momentum=.9, epsilon=1e-5): PyTorch update momentum=.1
    return nn.Sequential(conv, nn.BatchNorm2d(out_ch, eps=1e-5, momentum=0.1), nn.LeakyReLU(0.2, inplace=True))


def pool_same(x: torch.Tensor) -> torch.Tensor:
    # TF SAME max-pool 3x3, stride 2; input here is even (20 then 10).
    return nn.functional.max_pool2d(x, kernel_size=3, stride=2, padding=1)


class GradualFeatureExtraction(nn.Module):
    """One direction of the paper's gradual integration path."""
    def __init__(self):
        super().__init__()
        self.b1 = nn.ModuleList([conv_block(6, 64), conv_block(64, 64)])
        self.b2 = nn.ModuleList([conv_block(64 + 6, 128), conv_block(128, 128)])
        self.b3 = nn.ModuleList([conv_block(128 + 6, 192), conv_block(192, 192)])
        self.b4 = nn.ModuleList([conv_block(192, 256), conv_block(256, 256)])

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor) -> torch.Tensor:
        x = x1
        for layer in self.b1: x = layer(x)
        x = torch.cat((x2, x), dim=1)
        for layer in self.b2: x = layer(x)
        x = torch.cat((x3, x), dim=1)
        for layer in self.b3: x = layer(x)
        x = pool_same(x)
        for layer in self.b4: x = layer(x)
        return x


class MGI_CNN(nn.Module):
    """MGI-CNN proposed mode: zoom-in/zoom-out GFE streams, sum fusion, classifier."""
    def __init__(self, dropout: float = 0.5):
        super().__init__()
        # The reference calls _GFE twice; TF creates independent layer variables.
        self.zoom_in = GradualFeatureExtraction()
        self.zoom_out = GradualFeatureExtraction()
        self.fuse_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.out_conv1 = conv_block(256, 512)
        self.out_conv2 = conv_block(512, 512)
        self.dropout1 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(5 * 5 * 512, 1024)
        self.bn1 = nn.BatchNorm1d(1024, eps=1e-5, momentum=0.1)
        self.dropout2 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(1024, 1024)
        self.bn2 = nn.BatchNorm1d(1024, eps=1e-5, momentum=0.1)
        self.fc_out = nn.Linear(1024, 1)
        self.bn_out = nn.BatchNorm1d(1, eps=1e-5, momentum=0.1)
        for layer in (self.fc1, self.fc2, self.fc_out):
            nn.init.normal_(layer.weight, mean=0.0, std=0.001)
            nn.init.zeros_(layer.bias)

    @staticmethod
    def _check(x: torch.Tensor, name: str) -> None:
        if x.ndim != 4 or tuple(x.shape[1:]) != (6, 20, 20):
            raise ValueError(f"{name} must have shape [B,6,20,20], got {tuple(x.shape)}")

    def forward(self, bottom: torch.Tensor, middle: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
        for x, n in ((bottom, 'bottom'), (middle, 'middle'), (top, 'top')):
            self._check(x, n)
        # MGI paper: two independently parameterized GFE paths, opposite scale order.
        zi = self.zoom_in(bottom, middle, top)
        zo = self.zoom_out(top, middle, bottom)
        x = self.fuse_pool(zi + zo)  # proposed element-wise integration mode
        x = self.out_conv1(x)
        x = self.out_conv2(x)
        x = torch.flatten(x, start_dim=1)
        x = self.dropout1(x)
        x = nn.functional.leaky_relu(self.bn1(self.fc1(x)), 0.2)
        x = self.dropout2(x)
        x = nn.functional.leaky_relu(self.bn2(self.fc2(x)), 0.2)
        # Reference applies BN to the single logit before sigmoid cross-entropy.
        return self.bn_out(self.fc_out(x))

    @torch.no_grad()
    def predict_probability(self, bottom, middle, top):
        return torch.sigmoid(self(bottom, middle, top))
