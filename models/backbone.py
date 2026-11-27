"""Multi-scale convolutional backbone for manufacturing surface feature extraction."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2


class MultiScaleSurfaceBackbone(nn.Module):
    """Extracts aligned mid-level (layer2) and high-level (layer3) spatial feature maps.

    Mid-level features preserve fine hairline cracks and micro-pitting boundaries,
    while high-level features capture semantic defect context (e.g., solder bridges).
    """

    def __init__(self, pretrained: bool = True, freeze_stages: int = 2, proj_dim: int = 256):
        super().__init__()
        weights = Wide_ResNet50_2_Weights.DEFAULT if pretrained else None
        backbone = wide_resnet50_2(weights=weights)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2  # 512 channels @ H/8
        self.layer3 = backbone.layer3  # 1024 channels @ H/16

        if freeze_stages >= 1:
            for p in self.stem.parameters():
                p.requires_grad = False
            for p in self.layer1.parameters():
                p.requires_grad = False
        if freeze_stages >= 2:
            for p in self.layer2.parameters():
                p.requires_grad = False

        # 1x1 learnable projection + residual local adapter for domain adaptation
        self.adapter = nn.Sequential(
            nn.Conv2d(512 + 1024, proj_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(proj_dim),
            nn.GELU(),
            nn.Conv2d(proj_dim, proj_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(proj_dim),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        h = self.layer1(h)
        f2 = self.layer2(h)   # [B, 512, H/8, W/8]
        f3 = self.layer3(f2)  # [B, 1024, H/16, W/16]

        f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        fused = torch.cat([f2, f3_up], dim=1)  # [B, 1536, H/8, W/8]
        spatial_emb = self.adapter(fused)      # [B, proj_dim, H/8, W/8]
        spatial_emb = F.normalize(spatial_emb, p=2, dim=1)
        return spatial_emb, f3
