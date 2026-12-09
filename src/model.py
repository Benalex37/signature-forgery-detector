"""Siamese CNN: one shared encoder, |embedding difference|, small FC head.

Two encoder choices:
  * "small"    - 4 conv blocks trained from scratch (the original design);
  * "resnet18" - transfer learning: the first 3 stages of a ResNet-18 that was
                 pre-trained on ImageNet photos, adapted to grey images.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Conv -> BatchNorm -> ReLU -> MaxPool (halves the image size)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class Encoder(nn.Module):
    """4 conv blocks (128 -> 8x8 feature map) then a 128-d embedding.

    `pool_size` < 8 first averages the 8x8 map down (e.g. to 4x4): the final
    layer then has far fewer weights, so it can memorise writers less.
    """

    def __init__(self, embedding_dim: int = 128, dropout: float = 0.3, pool_size: int = 8) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 16), conv_block(16, 32), conv_block(32, 64), conv_block(64, 64)
        )
        self.pool = nn.AdaptiveAvgPool2d(pool_size)  # 8 = keep the full 8x8 map
        self.dropout = nn.Dropout(dropout)  # fights over-fitting to the few training writers
        self.fc = nn.Linear(64 * pool_size * pool_size, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.dropout(self.pool(self.features(x)).flatten(1)))


class PretrainedEncoder(nn.Module):
    """ResNet-18 (ImageNet) cut after stage 3, 1-channel input, then a 128-d embedding.

    The network already recognises generic strokes, curves and shapes, so it
    needs far fewer writers to learn signatures than a CNN trained from scratch.
    """

    def __init__(self, embedding_dim: int = 128, dropout: float = 0.3, pretrained: bool = True) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        conv1.weight.data = net.conv1.weight.data.sum(dim=1, keepdim=True)  # RGB filters -> grey
        self.features = nn.Sequential(conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)
        # Freeze the first layers (generic edge detectors): faster on a CPU and less over-fitting.
        for layer in (conv1, net.bn1, net.layer1):
            for p in layer.parameters():
                p.requires_grad = False
        self.pool = nn.AdaptiveAvgPool2d((2, 2))  # keep a coarse left/right, top/bottom layout
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256 * 2 * 2, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - 0.449) / 0.226  # the input statistics ImageNet networks expect
        return self.fc(self.dropout(self.pool(self.features(x)).flatten(1)))


class SiameseNet(nn.Module):
    """Takes two images (B,1,128,128); returns a logit (B,) for "same-writer genuine".

    Apply `torch.sigmoid` (or use `predict_proba`) to get a probability.
    """

    def __init__(self, embedding_dim: int = 128, dropout: float = 0.3, encoder: str = "small",
                 pool_size: int = 8, pretrained: bool = True) -> None:
        super().__init__()
        # remembered so a saved model can be rebuilt exactly (see save_siamese/load_siamese)
        self.config = dict(embedding_dim=embedding_dim, dropout=dropout, encoder=encoder, pool_size=pool_size)
        # shared encoder: the SAME weights embed both images
        if encoder == "resnet18":
            self.encoder = PretrainedEncoder(embedding_dim, dropout, pretrained)
        else:
            self.encoder = Encoder(embedding_dim, dropout, pool_size)
        self.head = nn.Sequential(
            nn.Linear(embedding_dim, 64), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(64, 1)
        )
        # Platt calibration (p = sigmoid(a * logit + b)), fitted on validation data
        # after training so the probabilities are more honest. Default = identity.
        self.register_buffer("calib", torch.tensor([1.0, 0.0]))

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        diff = torch.abs(self.encoder(a) - self.encoder(b))
        return self.head(diff).squeeze(1)

    @torch.no_grad()
    def predict_proba(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Calibrated probability (B,) that the pair is genuine/same-writer."""
        self.eval()
        return torch.sigmoid(self.calib[0] * self(a, b) + self.calib[1])


def save_siamese(model: SiameseNet, path: Path, **info) -> None:
    """Save the weights together with the architecture settings, so loading needs no guessing."""
    torch.save({"state_dict": model.state_dict(), "config": model.config, **info}, path)


def load_siamese(path: Path) -> SiameseNet:
    """Load a saved Siamese network (no ImageNet download needed: all weights are in the file)."""
    ckpt = torch.load(path, map_location="cpu")
    model = SiameseNet(**ckpt.get("config", {}), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()
